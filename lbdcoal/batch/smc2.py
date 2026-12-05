
"""
run_smc2_batch.py — Run SMC² sequentially on all .phy files in a directory
===========================================================================

Extracts nInv from filenames like:
  true_hap_Delta=20.000_T=0.098_theta=1.000_nMU=0.714_n=18_nS=595_nInv=405_...phy

Saves output as:
  <input_file>_smc2.csv   — posterior samples (delta, T columns)
  smc2_batch_summary.csv  — summary of all runs (Δ, T, CI, wall time)

Usage:
  python -m lbdcoal.batch.smc2 --dir /path/to/phy_files --N 300 --M 200 --verbose
  python -m lbdcoal.batch.smc2 --dir /path/to/phy_files --N 300 --M 200 --n-beta 20
"""

import os, re, csv, argparse, time, sys
from pathlib import Path
import numpy as np

from lbdcoal.inference.smc2 import run_smc2
from lbdcoal.io.phylip import read_phylip

def extract_param(filename: str, key: str, default=None):
    """Extract a numeric parameter from a filename like 'key=VALUE'."""
    m = re.search(rf'{key}=([0-9.]+)', filename)
    return float(m.group(1)) if m else default

def run_batch(phy_dir: str,
              N: int = 300,
              M: int = 200,
              n_beta: int = 20,
              n_mcmc: int = 3,
              sigma_delta: float = 0.3,
              sigma_T: float = 0.3,
              delta_rate: float = 0.05,
              min_delta: float = 0.5,
              theta_fixed: float = 1.0,
              ess_threshold: float = 0.5,
              kernel: str = 'priorpost',
              n_workers: int = 4,
              base_seed: int = 42,
              use_jax: bool = False,
              verbose: bool = True,
              output_dir: str = None,
              force: bool = False,
              pattern: str = '*.phy',
              summary_name: str = 'smc2_batch_summary.csv',
              compress: bool = True) -> list:
    """
    Run SMC² on every .phy file in phy_dir sequentially.

    Returns list of result dicts with per-file summaries.
    """
    # FIX: --pattern was parsed but never used (every *.phy was run).
    phy_files = sorted(Path(phy_dir).glob(pattern))
    if not phy_files:
        print(f"No .phy files found in {phy_dir}")
        return []

    out_dir = Path(output_dir) if output_dir else Path(phy_dir)
    out_dir.mkdir(parents=True, exist_ok=True)   # auto-create if missing
    summary_path = out_dir / summary_name

    print(f"Found {len(phy_files)} .phy files in {phy_dir}")
    print(f"Settings: N={N}  M={M}  n_beta={n_beta}  n_mcmc={n_mcmc}  "
          f"kernel={kernel}")
    print(f"Outputs → {out_dir}")
    print(f"Summary → {summary_path}")
    print()

    summary_rows = []
    all_results  = []

    for file_idx, phy_path in enumerate(phy_files, 1):
        fname   = phy_path.stem          # filename without extension
        # v2: observed invariant count for with-error files (nInvobs=)
        n_inv   = int(extract_param(fname, 'nInvobs') or extract_param(fname, 'nInv') or 0)
        true_d  = extract_param(fname, 'Delta')
        true_T  = extract_param(fname, 'T')
        true_n  = int(extract_param(fname, 'n') or 0)
        true_nS = int(extract_param(fname, 'nS') or 0)

        out_csv = out_dir / f'{fname}_smc2.csv'

        print(f"[{file_idx}/{len(phy_files)}] {fname}")
        print(f"  True: Δ={true_d}  T={true_T}  n={true_n}  sites={true_nS}  nInv={n_inv}")

        # ── Skip if already successfully completed ───────────────────────────
        # A completed run has: file exists + header + at least min_rows data rows.
        # Empty / header-only / truncated files (from crashed runs) are deleted and rerun.
        # --force flag bypasses the skip and reruns all datasets.
        MIN_ROWS = 10   # require at least 10 posterior samples to count as done
        if force and out_csv.exists():
            out_csv.unlink()
            print(f"  → --force: deleted existing {out_csv.name}, rerunning.")
        if out_csv.exists():
            ds, Ts = [], []
            try:
                with open(out_csv) as f:
                    for row in csv.DictReader(f):
                        ds.append(float(row['delta']))
                        Ts.append(float(row['T']))
            except Exception:
                pass   # corrupted header → ds/Ts stay empty

            if len(ds) >= MIN_ROWS:
                # Valid completed run — load into summary and skip
                ds, Ts = np.array(ds), np.array(Ts)
                in_ci_d = (np.percentile(ds, 5) <= true_d <= np.percentile(ds, 95)) if true_d else 'n/a'
                in_ci_T = (np.percentile(Ts, 5) <= true_T <= np.percentile(Ts, 95)) if true_T else 'n/a'
                summary_rows.append({
                    'file': fname, 'true_delta': true_d, 'true_T': true_T,
                    'delta_mean':  round(float(ds.mean()), 3),
                    'delta_lo90':  round(float(np.percentile(ds, 5)), 3),
                    'delta_hi90':  round(float(np.percentile(ds, 95)), 3),
                    'T_mean':      round(float(Ts.mean()), 4),
                    'T_lo90':      round(float(np.percentile(Ts, 5)), 4),
                    'T_hi90':      round(float(np.percentile(Ts, 95)), 4),
                    'true_delta_in_ci': str(in_ci_d),
                    'true_T_in_ci':     str(in_ci_T),
                    'wall_min': 'cached', 'n_resample': 'cached', 'log_evidence': 'cached',
                })
                print(f"  → Already done ({len(ds)} samples), skipping.\n")
                continue
            else:
                # Incomplete file (crashed run) — delete and rerun
                rows_found = len(ds)
                out_csv.unlink()
                print(f"  → Incomplete file ({rows_found} rows < {MIN_ROWS}), rerunning.\n")

        # Load data
        names, seqs, n_taxa, n_sites = read_phylip(str(phy_path))
        hc = [i for i, n in enumerate(names) if n == 'healthycell']
        if hc:
            mask = [i for i in range(n_taxa) if i not in hc]
            seqs = seqs[mask]; n_taxa = seqs.shape[0]
        sw = np.ones(n_sites, dtype=np.float64)
        if compress:
            # Site-pattern compression (exact): identical alignment columns
            # have identical likelihoods, so each unique column is computed
            # once and weighted by its count. The inner-SMC cost is linear in
            # the number of columns.
            uniq, counts = np.unique(seqs, axis=1, return_counts=True)
            print(f"  site patterns: {uniq.shape[1]} unique of {seqs.shape[1]} columns "
                  f"(x{seqs.shape[1] / uniq.shape[1]:.2f} fewer likelihood columns)")
            seqs = np.ascontiguousarray(uniq)
            sw = counts.astype(np.float64)

        # Run SMC²
        t0 = time.time()
        try:
            r = run_smc2(
                seqs, sw,
                N             = N,
                M             = M,
                n_inv         = n_inv,
                n_beta        = n_beta,
                delta_rate    = delta_rate,
                min_delta     = min_delta,
                theta_fixed   = theta_fixed,
                K             = 0.8,
                sigma_delta   = sigma_delta,
                sigma_T       = sigma_T,
                n_mcmc        = n_mcmc,
                ess_threshold = ess_threshold,
                kernel_name   = kernel,
                n_workers     = n_workers,
                base_seed     = base_seed + file_idx * 100,
                use_jax       = use_jax,
                verbose       = verbose)
            wall_min = (time.time() - t0) / 60

            # Save posterior CSV
            with open(out_csv, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['delta', 'T'])
                for d, t in zip(r['chain_delta'], r['chain_T']):
                    w.writerow([round(d, 6), round(t, 6)])

            # Build summary row
            in_ci_d = r['delta_lo90'] <= true_d <= r['delta_hi90'] if true_d else 'n/a'
            in_ci_T = r['T_lo90']     <= true_T <= r['T_hi90']     if true_T else 'n/a'

            row = {
                'file':           fname,
                'true_delta':     true_d,
                'true_T':         true_T,
                'delta_mean':     round(r['delta_mean'], 3),
                'delta_lo90':     round(r['delta_lo90'], 3),
                'delta_hi90':     round(r['delta_hi90'], 3),
                'T_mean':         round(r['T_mean'],     4),
                'T_lo90':         round(r['T_lo90'],     4),
                'T_hi90':         round(r['T_hi90'],     4),
                'true_delta_in_ci': str(in_ci_d),
                'true_T_in_ci':     str(in_ci_T),
                'wall_min':       round(wall_min, 1),
                'n_resample':     r['n_resample'],
                'log_evidence':   round(r['log_evidence'], 1),
            }
            summary_rows.append(row)
            all_results.append({'file': fname, **r})

            print(f"  → Δ={r['delta_mean']:.2f} [{r['delta_lo90']:.1f},{r['delta_hi90']:.1f}]  "
                  f"T={r['T_mean']:.4f} [{r['T_lo90']:.4f},{r['T_hi90']:.4f}]  "
                  f"Δ_in_CI={in_ci_d}  T_in_CI={in_ci_T}  "
                  f"wall={wall_min:.1f}min")
            print(f"  Saved → {out_csv.name}\n")

        except Exception as e:
            print(f"  ERROR: {e}\n")
            summary_rows.append({'file': fname, 'true_delta': true_d,
                                  'true_T': true_T, 'error': str(e)})

        # Save running summary after each file
        _write_summary(summary_path, summary_rows)

    # Final summary
    print(f"\n{'='*65}")
    print(f"BATCH COMPLETE: {len(phy_files)} files")
    _print_summary(summary_rows)
    print(f"Full summary → {summary_path}")
    return all_results

def _write_summary(path, rows):
    """Write or overwrite the summary CSV."""
    if not rows: return
    fieldnames = ['file', 'true_delta', 'true_T',
                  'delta_mean', 'delta_lo90', 'delta_hi90',
                  'T_mean', 'T_lo90', 'T_hi90',
                  'true_delta_in_ci', 'true_T_in_ci',
                  'wall_min', 'n_resample', 'log_evidence']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

def _print_summary(rows):
    """Print coverage statistics to stdout."""
    valid = [r for r in rows if 'delta_mean' in r]
    if not valid: return
    n_ci_d = sum(1 for r in valid if r.get('true_delta_in_ci') == 'True')
    n_ci_T = sum(1 for r in valid if r.get('true_T_in_ci')     == 'True')
    n = len(valid)
    print(f"  Coverage Δ: {n_ci_d}/{n} ({100*n_ci_d/n:.0f}%)")
    print(f"  Coverage T: {n_ci_T}/{n} ({100*n_ci_T/n:.0f}%)")
    walls = [r['wall_min'] for r in valid if isinstance(r.get('wall_min'), float)]
    if walls:
        print(f"  Wall time:  mean={np.mean(walls):.1f}min  "
              f"total={sum(walls):.0f}min")

# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Run SMC² on all .phy files in a directory')
    ap.add_argument('--dir',         required=True,
                    help='Directory containing .phy files')
    ap.add_argument('--output-dir',  default=None,
                    help='Output directory (default: same as --dir)')
    ap.add_argument('--N',           type=int,   default=300)
    ap.add_argument('--M',           type=int,   default=200)
    ap.add_argument('--n-beta',      type=int,   default=20)
    ap.add_argument('--n-mcmc',      type=int,   default=3)
    ap.add_argument('--sigma-delta', type=float, default=0.3)
    ap.add_argument('--sigma-T',     type=float, default=0.3)
    ap.add_argument('--delta-rate',  type=float, default=0.05)
    ap.add_argument('--min-delta',   type=float, default=0.5)
    ap.add_argument('--theta-fixed', type=float, default=1.0)
    ap.add_argument('--ess-threshold', type=float, default=0.5)
    ap.add_argument('--kernel',      default='priorpost',
                    choices=['priorpost', 'batch-dedup'])
    ap.add_argument('--n-workers',   type=int,   default=4)
    ap.add_argument('--seed',        type=int,   default=42)
    ap.add_argument('--use-jax',     action='store_true',
                    help='Use JAX XLA (faster IF no jax-metal, slower WITH jax-metal)')
    ap.add_argument('--verbose',     action='store_true')
    ap.add_argument('--force',       action='store_true',
                    help='Rerun all datasets, ignoring existing output CSVs')
    ap.add_argument('--pattern',     default='*.phy',
                    help='Glob pattern to filter files (default: *.phy)')
    ap.add_argument('--summary-name', default='smc2_batch_summary.csv',
                    help='summary file name in --output-dir (use a different name per '
                         'parallel shard so the shards do not overwrite each other)')
    ap.add_argument('--no-compress', action='store_true',
                    help='disable site-pattern compression (results are identical; slower)')
    args = ap.parse_args()

    run_batch(
        phy_dir       = args.dir,
        N             = args.N,
        M             = args.M,
        n_beta        = args.n_beta,
        n_mcmc        = args.n_mcmc,
        sigma_delta   = args.sigma_delta,
        sigma_T       = args.sigma_T,
        delta_rate    = args.delta_rate,
        min_delta     = args.min_delta,
        theta_fixed   = args.theta_fixed,
        ess_threshold = args.ess_threshold,
        kernel        = args.kernel,
        n_workers     = args.n_workers,
        base_seed     = args.seed,
        verbose       = args.verbose,
        output_dir    = args.output_dir,
        use_jax       = args.use_jax,
        force         = args.force,
        pattern       = args.pattern,
        summary_name  = args.summary_name,
        compress      = not args.no_compress,
    )
