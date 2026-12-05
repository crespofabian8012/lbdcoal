#!/usr/bin/env python3
"""
compare_tree_heights.py
=======================
Compare the coalescent times that the Snyder filter extracts from CellPhy ML
trees (rooted on the healthy cell, made ultrametric by mean child depth, exactly
as snyder_lbd.newick_coalescent_times does) with the true coalescent times of
the simulated trees.

If CellPhy only rescales the tree, the ratio CellPhy / true is the same for all
nodes and equals the calibration factor theta. If the ratio changes with node
depth (e.g. deep nodes inflated more than recent ones), the tree SHAPE is
distorted, and no single theta can make both the coalescent shape and T right.

Usage
-----
  python -m lbdcoal.analysis.compare_tree_heights \\
      --tree-dir  Results_1pop_fixed/cellphy_trees_snv_lewis \\
      --true-dir  Results_1pop_fixed/trees_dir \\
      [--out tree_heights]

Datasets are matched on the _NNNN_NNNN_NNNN index in the file names.
Outputs: <out>.csv (per dataset), <out>_nodes.csv (per node), <out>.pdf
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

from lbdcoal.inference.snyder_core import newick_coalescent_times, _parse_newick, _set_heights, \
    _collect_internal_heights

IDX = re.compile(r"(\d{4}_\d{4}_\d{4})")


def true_coal_times(path):
    root = _parse_newick(Path(path).read_text().strip())
    _set_heights(root)                 # exact for an ultrametric true tree
    h = []
    _collect_internal_heights(root, h)
    return np.sort(np.array(h))


def total_length(times, n):
    """Tree length of an ultrametric tree from its sorted coalescent times."""
    return float(np.sum(np.diff(np.concatenate([[0.0], times])) * np.arange(n, 1, -1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree-dir", required=True, help="CellPhy *.raxml.bestTree files")
    ap.add_argument("--true-dir", required=True, help="true simulated trees (*.tre)")
    ap.add_argument("--outgroup", default="healthycell")
    ap.add_argument("--out", default="tree_heights")
    a = ap.parse_args()

    ml = {IDX.search(f.name).group(1): f for f in Path(a.tree_dir).glob("*.raxml.bestTree")
          if IDX.search(f.name)}
    tr = {IDX.search(f.name).group(1): f for f in Path(a.true_dir).glob("*.tre")
          if IDX.search(f.name)}
    keys = sorted(set(ml) & set(tr))
    if not keys:
        sys.exit("no matching datasets (index _NNNN_NNNN_NNNN)")

    rows, node_rows = [], []
    for k in keys:
        t_ml = newick_coalescent_times(str(ml[k]), outgroup=a.outgroup)
        t_tr = true_coal_times(tr[k])
        if len(t_ml) != len(t_tr):
            print(f"[skip] {k}: {len(t_ml)} vs {len(t_tr)} internal nodes")
            continue
        n = len(t_tr) + 1
        r = t_ml / np.maximum(t_tr, 1e-12)
        half = len(r) // 2
        m = re.search(r"Delta=([0-9.]+)_T=([0-9.]+)", ml[k].name)
        row = dict(idx=k, Delta=float(m.group(1)) if m else None,
                   T=float(m.group(2)) if m else None, n=n,
                   root_ratio=r[-1], median_ratio=float(np.median(r)),
                   recent_half_ratio=float(np.median(r[:half])),
                   deep_half_ratio=float(np.median(r[half:])),
                   length_ratio=total_length(t_ml, n) / total_length(t_tr, n),
                   spearman=float(np.corrcoef(np.argsort(np.argsort(t_ml)),
                                              np.argsort(np.argsort(t_tr)))[0, 1]))
        rows.append(row)
        for i, (x, y) in enumerate(zip(t_tr, t_ml)):
            node_rows.append(dict(idx=k, rank=i + 1, rel_depth=x / t_tr[-1],
                                  true=x, cellphy=y, ratio=y / max(x, 1e-12)))

    with open(f"{a.out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(f"{a.out}_nodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(node_rows[0])); w.writeheader(); w.writerows(node_rows)

    print(f"\n{'idx':<15}{'Delta':>7}{'T':>7}{'root':>7}{'median':>8}{'recent':>8}{'deep':>7}{'length':>8}")
    for r in rows:
        print(f"{r['idx']:<15}{r['Delta'] or 0:>7.1f}{r['T'] or 0:>7.3f}{r['root_ratio']:>7.2f}"
              f"{r['median_ratio']:>8.2f}{r['recent_half_ratio']:>8.2f}"
              f"{r['deep_half_ratio']:>7.2f}{r['length_ratio']:>8.2f}")
    agg = lambda key: np.median([r[key] for r in rows])
    print(f"\nMedian over datasets: root {agg('root_ratio'):.2f}  all nodes {agg('median_ratio'):.2f}  "
          f"recent half {agg('recent_half_ratio'):.2f}  deep half {agg('deep_half_ratio'):.2f}  "
          f"tree length {agg('length_ratio'):.2f}")
    print("A single scale factor (shape preserved) gives equal values in all five columns.")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for k in keys:
        d = [x for x in node_rows if x["idx"] == k]
        if not d:
            continue
        ax[0].loglog([x["true"] for x in d], [x["cellphy"] for x in d], ".-", alpha=.6)
        ax[1].semilogy([x["rel_depth"] for x in d], [x["ratio"] for x in d], ".-", alpha=.6)
    lim = [min(x["true"] for x in node_rows), max(x["true"] for x in node_rows)]
    for s, ls in ((1, "k--"), (2, "k:")):
        ax[0].plot(lim, [s * v for v in lim], ls, lw=1, label=f"slope {s}")
    ax[0].set_xlabel("true coalescent time (model time)"); ax[0].set_ylabel("CellPhy ultrametric height")
    ax[0].legend(); ax[0].set_title("Node heights, all datasets")
    ax[1].set_xlabel("true node depth / true TMRCA"); ax[1].set_ylabel("CellPhy / true")
    ax[1].set_title("Constant ratio = pure rescaling")
    fig.tight_layout(); fig.savefig(f"{a.out}.pdf")
    print(f"\nWrote {a.out}.csv, {a.out}_nodes.csv, {a.out}.pdf")


if __name__ == "__main__":
    main()
