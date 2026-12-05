#!/usr/bin/env python3
"""
filter_snyder_common.py

Keep only the datasets of a Snyder batch summary (e.g. the 100-dataset run in
output_snyder_true_haplotypes_lewis_jcfe/) that the other methods were also run
on, so compare_all_methods.py compares the same ten datasets.

Datasets are matched by their true parameters parsed from the file names
(Delta, T, n, nS, nInv), which are identical whatever suffix each method
appends (.phy, _smc2.csv, ...). The dataset index
(_0001_0001_0001) is NOT used, because the 100-dataset run numbers its datasets
independently of the ten-dataset benchmark.

Usage
-----
  python -m lbdcoal.analysis.filter_snyder_common \
      --snyder-csv output_snyder_true_haplotypes_lewis_jcfe/snyder_batch_summary.csv \
      --reference-csv output_smc2/smc2_batch_analysis.csv \
      --out output_snyder_true_haplotypes_lewis_jcfe/snyder_batch_summary_common10.csv

  --reference-csv can be given several times (e.g. SMC2, BEAST2, Stan, VIPR);
  by default a dataset is kept if it appears in ANY reference CSV; with
  --require-all it must appear in all of them.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

KEYS = ('Delta', 'T', 'n', 'nS', 'nInv')


def key_from_name(name: str):
    """(Delta, T, n, nS, nInv) from a simulator file name; None if absent."""
    vals = []
    for k in KEYS:
        m = re.search(rf'(?<![A-Za-z]){k}=([0-9]+(?:\.[0-9]+)?)', name)
        if m is None:
            if k in ('Delta', 'T'):
                return None
            vals.append(None)
        else:
            vals.append(round(float(m.group(1)), 3))
    return tuple(vals)


def file_column(header):
    for c in ('file', 'phy', 'filename', 'dataset'):
        if c in header:
            return c
    return header[0]


def read_keys(path: str):
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        fc = file_column(r.fieldnames)
        out = {}
        for row in r:
            k = key_from_name(row.get(fc, ''))
            if k is not None:
                out[k] = row.get(fc, '')
        return out


def same(k1, k2):
    """Match on Delta and T, plus n / nS / nInv when both names have them."""
    if k1[0] != k2[0] or k1[1] != k2[1]:
        return False
    return all(a is None or b is None or a == b for a, b in zip(k1[2:], k2[2:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--snyder-csv', required=True)
    ap.add_argument('--reference-csv', required=True, action='append',
                    help='CSV of another method on the benchmark datasets (repeatable)')
    ap.add_argument('--out', default=None,
                    help='output CSV (default: <snyder-csv stem>_common.csv)')
    ap.add_argument('--require-all', action='store_true',
                    help='keep a dataset only if it is in every reference CSV')
    a = ap.parse_args()

    refs = [read_keys(p) for p in a.reference_csv]
    for p, r in zip(a.reference_csv, refs):
        print(f'reference {Path(p).name}: {len(r)} datasets')
    if a.require_all:
        ref_keys = [k for k in refs[0] if all(any(same(k, k2) for k2 in r) for r in refs[1:])]
    else:
        ref_keys = []
        for r in refs:
            for k in r:
                if not any(same(k, k2) for k2 in ref_keys):
                    ref_keys.append(k)
    print(f'datasets to keep: {len(ref_keys)}')

    with open(a.snyder_csv, newline='') as f:
        r = csv.DictReader(f)
        header = r.fieldnames
        fc = file_column(header)
        rows = list(r)
    print(f'Snyder summary {Path(a.snyder_csv).name}: {len(rows)} rows (file column: {fc!r})')

    kept, found = [], set()
    for row in rows:
        k = key_from_name(row.get(fc, ''))
        if k is None:
            continue
        hit = [rk for rk in ref_keys if same(k, rk)]
        if hit:
            if hit[0] in found:
                print(f'  WARNING: duplicate Snyder row for Delta={k[0]} T={k[1]}: {row[fc]}')
                continue
            found.add(hit[0])
            kept.append(row)

    missing = [k for k in ref_keys if k not in found]
    for k in missing:
        print(f'  NOT FOUND in Snyder summary: Delta={k[0]} T={k[1]} n={k[2]} nS={k[3]} nInv={k[4]}')

    kept.sort(key=lambda row: key_from_name(row[fc])[0])
    out = Path(a.out) if a.out else Path(a.snyder_csv).with_name(Path(a.snyder_csv).stem + '_common.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader(); w.writerows(kept)
    print(f'\nkept {len(kept)}/{len(ref_keys)} datasets -> {out}')
    for row in kept:
        print('  ', row[fc])
    if missing:
        sys.exit(1)


if __name__ == '__main__':
    main()
