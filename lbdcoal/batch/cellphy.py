#!/usr/bin/env python3
"""
run_cellphy_batch.py  (v2: ascertainment-bias correction)
=========================================================
Run CellPhy (the RAxML-NG build bundled with CellPhy) on all .phy files in a
directory, with ascertainment-bias (ASC) correction for variable-only
alignments.

Why: RAxML-NG has no --asc-corr flag (that was RAxML 8). In RAxML-NG the
correction is a MODEL MODIFIER appended to the model string:
    +ASC_LEWIS                Lewis (2001) conditioning on variable sites
    +ASC_FELS{w}              Felsenstein, w = total number of invariant sites
    +ASC_STAM{w1/.../wn}      Stamatakis, wi = invariant sites in state i
and the alignment must contain NO invariant columns.
Without ASC, branch lengths fitted to variable-only alignments are inflated
and nearly independent of the true mutation intensity.

Lewis and the +E error model: with +ASC_LEWIS the genotyping-error model is
removed automatically (GT16+FO+E -> GT16+FO). Lewis conditions on sites being
variable, and +E can explain every variable site as a genotyping error on a
tree of length zero, so GT16+FO+E+ASC_LEWIS degenerates (zero-length trees,
inflated lnL, pll_optimize/treeinfo assertion failures). Use
--keep-E-with-lewis to override.

Default (--asc auto):
  * variable-only alignment  -> +ASC_STAM{n_inv/0/.../0}  (all invariant sites
    are AA in the simulator, so they are all counted in state AA; this matches
    the augmented likelihood used in the paper)
  * alignment with invariant columns (true_full_dir, full_genotypes_dir)
    -> no ASC (the invariant sites are in the data)

n_inv is read from the file name: nInvobs= (simulator v3, with-error files),
otherwise nInv=, otherwise --n-sites minus the number of alignment columns.

Usage
-----
  python -m lbdcoal.batch.cellphy \\
      --phy-dir  /path/to/true_haplotypes_dir/ \\
      --out-dir  /path/to/cellphy_trees_asc/ \\
      [--cellphy-dir /path/to/cellphy-master/bin/]   # if not auto-detected
      [--model-base GT16+FO+E] [--asc auto|STAM|LEWIS|FELS|NONE]
      [--on-asc-fail stop|retry-without-E|retry-no-asc] [--keep-E-with-lewis]
      [--threads 2] [--seed 1] [--skip-existing]

Equivalent command for one variable-only file with n_inv = 405:
  raxml-ng-cellphy --search --msa file.phy \\
      --model "GT16+FO+E+ASC_STAM{405/0/0/0/0/0/0/0/0/0/0/0/0/0/0/0}" \\
      --msa-format auto --prefix out/stem --tree pars{1} \\
      --blopt nr_safe --force perf_threads --seed 1 --redo \\
      --outgroup healthycell

Output: one RAxML-NG result set per file plus cellphy_summary.csv with the
model string used, n_inv, final log-likelihood, total tree length (all
branches and without the outgroup terminal branch), runtime and status.
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

GT16_NSTATES = 16
GT10_NSTATES = 10


# -----------------------------------------------------------------------------
# Locating the binary
# -----------------------------------------------------------------------------
def find_cellphy(cellphy_dir=None):
    """Return (binary, gt16_map or None).

    Search order: --cellphy-dir, $CELLPHY_BIN, $CELLPHY_DIR, PATH. If the
    project's own cellphy.py provides find_cellphy(), it is tried first so
    existing local configuration keeps working.
    """
    try:
        from lbdcoal.inference.cellphy import find_cellphy as local_find
        b, m = local_find(cellphy_dir)
        if b:
            return b, m
    except Exception:
        pass

    names = ["raxml-ng-cellphy", "raxml-ng-cellphy-mac", "raxml-ng-cellphy-linux",
             "raxml-ng"]
    dirs = []
    if cellphy_dir:
        dirs.append(Path(cellphy_dir).expanduser())
    if os.environ.get("CELLPHY_BIN"):
        p = Path(os.environ["CELLPHY_BIN"]).expanduser()
        if p.is_file():
            return str(p), _find_map(p.parent)
    if os.environ.get("CELLPHY_DIR"):
        dirs.append(Path(os.environ["CELLPHY_DIR"]).expanduser())
    for d in dirs:
        for n in names:
            p = d / n
            if p.is_file() and os.access(p, os.X_OK):
                return str(p), _find_map(d)
    for n in names:
        w = shutil.which(n)
        if w:
            return w, _find_map(Path(w).parent)
    return None, None


def _find_map(d):
    for cand in ("GT16.map", "gt16.map"):
        p = Path(d) / cand
        if p.is_file():
            return str(p)
    return None


# -----------------------------------------------------------------------------
# Alignment and model helpers
# -----------------------------------------------------------------------------
def read_phylip(path):
    """Return (names, sequences) from a relaxed sequential PHYLIP file."""
    with open(path) as fh:
        lines = [l.rstrip("\n") for l in fh if l.strip()]
    n_taxa, n_sites = map(int, lines[0].split()[:2])
    names, seqs = [], []
    for l in lines[1:1 + n_taxa]:
        parts = l.split()
        names.append(parts[0])
        seqs.append("".join(parts[1:]))
    if any(len(s) != n_sites for s in seqs):
        raise ValueError(f"{path}: sequence lengths differ from header ({n_sites})")
    return names, seqs


def count_invariant_columns(seqs):
    """Number of alignment columns in which every taxon has the same character."""
    return sum(1 for col in zip(*seqs) if len(set(col)) == 1)


def n_inv_from_name(fname, n_cols, n_sites):
    m = re.search(r"nInvobs=(\d+)", fname)
    if m:
        return int(m.group(1)), "nInvobs"
    m = re.search(r"nInv=(\d+)", fname)
    if m:
        return int(m.group(1)), "nInv"
    if n_sites is not None:
        return max(n_sites - n_cols, 0), "n_sites-n_cols"
    return None, "unknown"


def aa_state_index(model_base, gt16_map):
    """Position of the homozygous AA state in the model's state order.

    Default encodings (RAxML-NG wiki): GT16 'A C G T 1 2 ...' and GT10
    'A C G T M R W S Y K' both start with AA. With a custom +M{map} file the
    order is given by line 3 of the map file.
    """
    if gt16_map and "+M" in model_base:
        try:
            with open(gt16_map) as fh:
                lines = [l.strip() for l in fh if l.strip()]
            states = lines[2].split()
            for i, s in enumerate(states):
                if s.upper() in ("AA", "A|A", "A/A", "A"):
                    return i
            print(f"    [WARN] AA state not found in {gt16_map}; assuming index 0")
        except Exception as e:
            print(f"    [WARN] could not parse map file ({e}); assuming AA index 0")
    return 0


def strip_error_model(model):
    """Remove the CellPhy genotyping-error modifier (+E or +E{...}) from a
    RAxML-NG model string, leaving all other modifiers (e.g. +FO, +M{...})."""
    parts = model.split("+")
    kept = [parts[0]] + [t for t in parts[1:]
                         if not (t == "E" or t.startswith("E{"))]
    return "+".join(kept)


def has_error_model(model):
    return strip_error_model(model) != model


def n_model_states(model_base):
    head = model_base.split("+")[0].upper()
    return GT16_NSTATES if head.startswith("GT16") else GT10_NSTATES


def asc_suffix(mode, n_inv, n_states, aa_idx):
    if mode == "NONE":
        return ""
    if mode == "LEWIS":
        return "+ASC_LEWIS"
    if mode == "FELS":
        return f"+ASC_FELS{{{n_inv}}}"
    if mode == "STAM":
        w = [0] * n_states
        w[aa_idx] = n_inv
        return "+ASC_STAM{" + "/".join(map(str, w)) + "}"
    raise ValueError(mode)


# -----------------------------------------------------------------------------
# Running RAxML-NG and parsing results
# -----------------------------------------------------------------------------
def run_raxml(binary, phy, prefix, model_str, outgroup, threads, seed):
    cmd = [binary, "--search", "--msa", str(phy), "--model", model_str,
           "--msa-format", "auto", "--prefix", str(prefix),
           "--tree", "pars{1}", "--blopt", "nr_safe",
           "--force", "perf_threads", "--threads", str(threads),
           "--seed", str(seed), "--redo"]
    if outgroup:
        cmd += ["--outgroup", outgroup]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)
    elapsed = time.time() - t0
    best = Path(f"{prefix}.raxml.bestTree")
    ok = proc.returncode == 0 and best.exists()
    return ok, elapsed, proc.stdout


def final_loglik(log_text):
    m = re.findall(r"Final LogLikelihood:\s*([-\d.eE+]+)", log_text)
    return float(m[-1]) if m else None


def tree_lengths(tree_file, outgroup):
    txt = Path(tree_file).read_text()
    lens = [float(x) for x in re.findall(r":([0-9.eE+-]+)", txt)]
    total = sum(lens)
    og = None
    if outgroup:
        m = re.search(re.escape(outgroup) + r":([0-9.eE+-]+)", txt)
        if m:
            og = float(m.group(1))
    return total, (total - og if og is not None else None)


def asc_mentioned(log_text):
    return bool(re.search(r"ascertainment|ASC", log_text, re.IGNORECASE))


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Batch CellPhy run with ASC correction")
    ap.add_argument("--phy-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cellphy-dir", default=None,
                    help="CellPhy bin/ directory (else $CELLPHY_BIN, $CELLPHY_DIR, PATH)")
    ap.add_argument("--model-base", default="GT16JC+FE",
                    help="Model without ASC (default GT16JC+FE; add +E for data with errors). Use the map file "
                         "with --use-map.")
    ap.add_argument("--use-map", action="store_true",
                    help="Append +M{GT16.map} found next to the binary")
    ap.add_argument("--asc", default="auto",
                    choices=["auto", "STAM", "LEWIS", "FELS", "NONE"])
    ap.add_argument("--on-asc-fail", default="stop",
                    choices=["stop", "retry-without-E", "retry-no-asc"],
                    help="What to do if RAxML-NG rejects the ASC model "
                         "(e.g. ASC combined with the +E error model)")
    ap.add_argument("--keep-E-with-lewis", action="store_true",
                    help="Do NOT remove +E when the Lewis correction is used "
                         "(not recommended: the likelihood degenerates)")
    ap.add_argument("--n-sites", type=int, default=1000,
                    help="Total simulated sites, used only if n_inv is not in the "
                         "file name (default 1000)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outgroup", default="healthycell")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--pattern", default="*.phy")
    args = ap.parse_args()

    phy_dir = Path(args.phy_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    binary, gt16_map = find_cellphy(args.cellphy_dir)
    if binary is None:
        print("\nCellPhy binary not found. Try one of:")
        print("  export CELLPHY_BIN=/path/to/raxml-ng-cellphy")
        print("  export CELLPHY_DIR=/path/to/cellphy-master/bin")
        print("  python -m lbdcoal.batch.cellphy --cellphy-dir /path/to/cellphy-master/bin ...")
        sys.exit(1)

    model_base = args.model_base
    if args.use_map:
        if not gt16_map:
            sys.exit("--use-map given but no GT16.map found next to the binary")
        model_base = f"{model_base}+M{{{gt16_map}}}"
    n_states = n_model_states(model_base)
    aa_idx = aa_state_index(model_base, gt16_map if args.use_map else None)

    print(f"CellPhy binary : {binary}")
    print(f"Model (base)   : {model_base}   [{n_states} states, AA index {aa_idx}]")
    print(f"ASC mode       : {args.asc}   (on failure: {args.on_asc_fail})")
    if args.asc in ("LEWIS", "auto") and has_error_model(model_base) and not args.keep_E_with_lewis:
        print(f"Lewis runs use : {strip_error_model(model_base)}   (+E removed; auto uses Lewis only if n_inv is unknown)")
    print(f"phy_dir        : {phy_dir}")
    print(f"out_dir        : {out_dir}\n")

    phy_files = sorted(phy_dir.glob(args.pattern))
    if not phy_files:
        sys.exit(f'No files matching "{args.pattern}" in {phy_dir}')
    print(f"Found {len(phy_files)} .phy files\n")

    summary_path = out_dir / "cellphy_summary.csv"
    fields = ["file", "status", "model", "asc_mode", "n_inv", "n_inv_source",
              "n_cols", "n_invariant_cols", "final_lnL", "tree_length_total",
              "tree_length_minus_outgroup", "asc_in_log", "seconds"]
    new_file = not summary_path.exists() or not args.skip_existing
    fh = open(summary_path, "w" if new_file else "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=fields)
    if new_file:
        writer.writeheader()

    ok = skip = fail = 0
    for k, phy in enumerate(phy_files, 1):
        stem = phy.stem
        prefix = out_dir / stem
        best = Path(f"{prefix}.raxml.bestTree")
        if args.skip_existing and best.exists():
            print(f"  SKIP (exists): {stem[-60:]}")
            skip += 1
            continue
        print(f"  [{k}/{len(phy_files)}] {stem[-70:]}")

        try:
            names, seqs = read_phylip(phy)
        except Exception as e:
            print(f"    [FAIL] cannot read alignment: {e}")
            fail += 1
            continue
        n_cols = len(seqs[0])
        n_invcols = count_invariant_columns(seqs)
        n_inv, src = n_inv_from_name(phy.name, n_cols, args.n_sites)

        mode = args.asc
        if mode == "auto":
            mode = "NONE" if n_invcols > 0 else "STAM"
        if mode != "NONE" and n_invcols > 0:
            print(f"    [FAIL] {n_invcols} invariant columns present; ASC models "
                  f"require variable-only alignments (use --asc NONE for full "
                  f"alignments)")
            fail += 1
            continue
        if mode in ("STAM", "FELS") and (n_inv is None or n_inv <= 0):
            print(f"    [WARN] n_inv unavailable ({src}); using ASC_LEWIS")
            mode = "LEWIS"

        base_used = model_base
        if mode == "LEWIS" and has_error_model(model_base) and not args.keep_E_with_lewis:
            base_used = strip_error_model(model_base)
        model_str = base_used + asc_suffix(mode, n_inv, n_states, aa_idx)
        print(f"    model: {model_str}"
              + ("   [+E removed for Lewis]" if base_used != model_base else ""))
        success, secs, log = run_raxml(binary, phy, prefix, model_str,
                                       args.outgroup, args.threads, args.seed)

        if not success and mode != "NONE" and args.on_asc_fail != "stop":
            if args.on_asc_fail == "retry-without-E" and has_error_model(base_used):
                model_str = strip_error_model(base_used) + \
                    asc_suffix(mode, n_inv, n_states, aa_idx)
                note = "retry without +E"
            else:
                model_str, mode = model_base, "NONE"
                note = "retry without ASC (branch lengths will be inflated)"
            print(f"    [WARN] ASC run failed; {note}: {model_str}")
            success, secs, log = run_raxml(binary, phy, prefix, model_str,
                                           args.outgroup, args.threads, args.seed)

        row = dict(file=phy.name, model=model_str, asc_mode=mode, n_inv=n_inv,
                   n_inv_source=src, n_cols=n_cols, n_invariant_cols=n_invcols,
                   seconds=round(secs, 1))
        if success:
            total, minus_og = tree_lengths(best, args.outgroup)
            row.update(status="ok", final_lnL=final_loglik(log),
                       tree_length_total=round(total, 6),
                       tree_length_minus_outgroup=(round(minus_og, 6)
                                                   if minus_og is not None else ""),
                       asc_in_log=asc_mentioned(log) if mode != "NONE" else "")
            ok += 1
            print(f"    OK  lnL={row['final_lnL']}  tree length={total:.4f}  ({secs:.1f}s)")
        else:
            row.update(status="failed")
            fail += 1
            tail = "\n".join(log.strip().splitlines()[-5:])
            print(f"    [FAIL] no bestTree produced. Last log lines:\n{tail}")
        writer.writerow(row)
        fh.flush()

    fh.close()
    print(f"\nDone: {ok} OK, {skip} skipped, {fail} failed")
    print(f"Trees in: {out_dir}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
