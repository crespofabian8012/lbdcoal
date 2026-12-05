
"""
run_snyder_batch.py — Batch Snyder 3D filter inference on all .phy files
=========================================================================

For each .phy file in a directory:
  1. Parses true parameters from filename (nInv=, Delta=, T=, nMU=)
  2. Optionally runs CellPhy to get ML tree (--run-cellphy or --cellphy-dir)
     OR uses pre-computed trees from --tree-dir
     OR falls back to UPGMA + JC correction
  3. Runs 3D Snyder filter on (Δ, T, theta) grid → exact posterior
  4. Saves: *_snyder_posterior.json + *_snyder_samples.csv

Also saves: snyder_batch_summary.csv

Runtime: ~0.7s per dataset (CPU) → all 10 datasets in ~7 seconds.

Usage
-----
  # With CellPhy auto-run (recommended — builds ML trees on the fly):
  python -m lbdcoal.batch.snyder \\
    --phy-dir /path/to/true_haplotypes_dir/ \\
    --output  output_snyder_3d/ \\
    --run-cellphy \\
    --m-delta 100 --m-T 100 --m-theta 60

  # With pre-computed CellPhy trees:
  python -m lbdcoal.batch.snyder \\
    --phy-dir  .../true_haplotypes_dir/ \\
    --tree-dir .../Cellphy_ML_Trees/ \\
    --output   output_snyder_3d/ \\
    --m-delta 100 --m-T 100 --m-theta 60

  # UPGMA fallback only (no CellPhy):
  python -m lbdcoal.batch.snyder --phy-dir ... --output ... --m-theta 60

  # Skip already-done files:
  python -m lbdcoal.batch.snyder ... --skip-existing
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from lbdcoal.inference.snyder_core import run_snyder
from lbdcoal.inference.cellphy import find_cellphy, run_cellphy

def parse_true_params(filename: str) -> dict:
    # v2: with-error files from simulator v3 carry the OBSERVED counts in
    # nSobs= / nInvobs=; those must be used for inference.
    p = {}
    for key in ('Delta', 'T', 'n', 'nS', 'nInv'):
        m = re.search(rf'(?<![A-Za-z]){key}=([0-9]+(?:\.[0-9]+)?)', filename)
        if m:
            p[key] = float(m.group(1))
    for key, obs in (('nS', 'nSobs'), ('nInv', 'nInvobs')):
        m = re.search(rf'{obs}=([0-9]+)', filename)
        if m:
            p[key] = float(m.group(1))
    return p

def main():
    ap = argparse.ArgumentParser(
        description='Batch Snyder filter LBD inference — exact Bayesian, sub-second per file')
    ap.add_argument('--phy-dir',      required=True,
                    help='Directory containing .phy files')
    ap.add_argument('--output',       default=None,
                    help='Output directory (default: phy-dir/output_snyder)')
    ap.add_argument('--m-delta',      type=int,   default=100,
                    help='Δ grid points (default 100)')
    ap.add_argument('--m-T',          type=int,   default=100,
                    help='T grid points (default 100)')
    ap.add_argument('--m-theta',      type=int,   default=0,
                    help='theta grid points — 0=2D mode, 60=3D joint (Δ,T,θ). '
                         'Use 3D when --tree-dir is provided (default 0)')
    ap.add_argument('--theta-min',    type=float, default=0.5)
    ap.add_argument('--theta-max',    type=float, default=50.0)
    ap.add_argument('--m-fADO',       type=int,   default=0,
                    help='fADO grid points for 5D filter (0=disable, 8=recommended '
                         'for error datasets). Requires --m-theta > 0.')
    ap.add_argument('--fADO-max',     type=float, default=0.15,
                    help='Max allelic dropout rate (default 0.15 = 15%%)')
    ap.add_argument('--m-mSeqE',      type=int,   default=0,
                    help='mSeqE grid points for 5D filter (0=disable, 8=recommended). '
                         'Requires --m-theta > 0 and --m-fADO > 0.')
    ap.add_argument('--mSeqE-max',    type=float, default=0.05,
                    help='Max sequencing error rate (default 0.05 = 5%%)')
    ap.add_argument('--delta-min',    type=float, default=0.5)
    ap.add_argument('--delta-max',    type=float, default=300.0)
    ap.add_argument('--delta-rate',   type=float, default=0.05,
                    help='Exp prior rate on Δ (default 0.05 → mean=20)')
    ap.add_argument('--T-min-factor', type=float, default=0.3,
                    help='T_min = factor × TMRCA (default 0.3)')
    ap.add_argument('--T-max-factor', type=float, default=8.0,
                    help='T_max = factor × TMRCA (default 8.0)')
    ap.add_argument('--tree-dir',      default=None,
                    help='Directory with pre-computed .raxml.bestTree files '
                         '(same stem as .phy files). Best option when CellPhy '
                         'already ran (e.g. from run_cellphy.R).')
    ap.add_argument('--run-cellphy',   action='store_true',
                    help='Auto-run CellPhy on each .phy file before Snyder. '
                         'Requires CellPhy binary on PATH or CELLPHY_DIR set.')
    ap.add_argument('--cellphy-dir',   default=None,
                    help='CellPhy installation directory (overrides CELLPHY_DIR env).')
    ap.add_argument('--cellphy-threads', type=int, default=2,
                    help='CPU threads for CellPhy (default 2)')
    ap.add_argument('--cellphy-model', default='GT16JC+FE+ASC_LEWIS',
                    help='CellPhy model for --run-cellphy (default GT16JC+FE+ASC_LEWIS)')
    ap.add_argument('--save-grid',    action='store_true',
                    help='Save full posterior .npz grids (large files)')
    ap.add_argument('--skip-existing',action='store_true',
                    help='Skip datasets whose _snyder_posterior.json already exists')
    ap.add_argument('--quiet',        action='store_true')
    args = ap.parse_args()

    phy_dir = Path(args.phy_dir)
    out_dir = Path(args.output) if args.output else phy_dir.parent / 'output_snyder'
    out_dir.mkdir(parents=True, exist_ok=True)

    phy_files = sorted(phy_dir.glob('*.phy'))
    if not phy_files:
        sys.exit(f'No .phy files found in {phy_dir}')

    verbose = not args.quiet

    # ── CellPhy setup ──────────────────────────────────────────────────────────
    cellphy_binary, cellphy_map = None, None
    cellphy_tree_dir = None

    if args.run_cellphy:
        cellphy_binary, cellphy_map = find_cellphy(args.cellphy_dir)
        if cellphy_binary:
            cellphy_tree_dir = out_dir / 'Cellphy_ML_Trees'
            cellphy_tree_dir.mkdir(exist_ok=True)
            print(f'  CellPhy  : {cellphy_binary}')
            print(f'  GT16 map : {cellphy_map or "(not found)"}')
            print(f'  Trees    → {cellphy_tree_dir}')
        else:
            print('  WARNING: CellPhy not found — falling back to UPGMA+JC.')
            print('    Set CELLPHY_DIR or CELLPHY_BIN, or use --cellphy-dir.')

    print(f'\nBatch Snyder 3D LBD Filter')
    print(f'  phy_dir  : {phy_dir}')
    print(f'  output   : {out_dir}')
    print(f'  datasets : {len(phy_files)}')
    mode_5d = args.m_theta > 0 and args.m_fADO > 0 and args.m_mSeqE > 0
    mode_3d = args.m_theta > 0 and not mode_5d
    if mode_5d:
        print(f'  grid     : {args.m_delta}×{args.m_T}×{args.m_theta}×{args.m_fADO}×{args.m_mSeqE} = '
              f'{args.m_delta*args.m_T*args.m_theta*args.m_fADO*args.m_mSeqE:,} points (5D: Δ,T,θ,fADO,mSeqE)')
    elif mode_3d:
        print(f'  grid     : {args.m_delta}×{args.m_T}×{args.m_theta} = '
              f'{args.m_delta*args.m_T*args.m_theta:,} points (3D: Δ,T,θ)')
    else:
        print(f'  grid     : {args.m_delta}×{args.m_T} = {args.m_delta*args.m_T:,} points (2D)')
    print(f'  Δ range  : [{args.delta_min}, {args.delta_max}]')
    print()

    summary_rows = []
    t_total = time.time()

    for i, phy_path in enumerate(phy_files, 1):
        stem    = phy_path.stem
        params  = parse_true_params(phy_path.name)
        true_d  = params.get('Delta')
        true_T  = params.get('T')
        n_inv   = int(params.get('nInv', 0))

        print(f'[{i}/{len(phy_files)}] {phy_path.name}')
        if true_d:
            print(f'  True: Δ={true_d}  T={true_T}  n={int(params.get("n",0))}  '
                  f'nS={int(params.get("nS",0))}  nInv={n_inv}')

        # Skip if already done
        json_done = out_dir / f'{stem}_snyder_posterior.json'
        if args.skip_existing and json_done.exists():
            print(f'  SKIP (already done)\n')
            with open(json_done) as f:
                r = json.load(f)
            summary_rows.append({**params,
                                  'file': phy_path.name,
                                  'delta_mean': r.get('delta_mean'),
                                  'T_mean':     r.get('T_mean'),
                                  'deltaT_mean':r.get('deltaT_mean'),
                                  'delta_lo95': r.get('delta_hpd95', [None,None])[0],
                                  'delta_hi95': r.get('delta_hpd95', [None,None])[1],
                                  'T_lo95':     r.get('T_hpd95', [None,None])[0],
                                  'T_hi95':     r.get('T_hpd95', [None,None])[1],
                                  'filter_s':   r.get('filter_time_s'),
                                  'wall_s':     r.get('wall_time_s')})
            continue

        # ── Get ML tree: CellPhy auto-run → pre-computed → none ──────────────
        tree_file = None

        # Step 1: Auto-run CellPhy if requested
        if args.run_cellphy and cellphy_binary:
            print(f'  Running CellPhy...')
            tree_file = run_cellphy(
                cellphy_binary, cellphy_map,
                str(phy_path), str(cellphy_tree_dir),
                outgroup='healthycell',
                threads=args.cellphy_threads,
                verbose=verbose,
                model=args.cellphy_model)

        # Step 2: Look in pre-computed tree directory
        if not tree_file and args.tree_dir:
            tree_dir_p = Path(args.tree_dir)
            for ext in ('.raxml.bestTree', '.raxml.support', '.nwk', '.newick', '.tree'):
                cand = tree_dir_p / (phy_path.stem + ext)
                if cand.exists():
                    tree_file = str(cand); break
            if tree_file:
                print(f'  ML tree: {Path(tree_file).name}')
            else:
                print(f'  NOTE: no ML tree found in {args.tree_dir} for {phy_path.stem}')

        # Step 3: Also check the auto-run output dir if it was created
        if not tree_file and cellphy_tree_dir:
            for ext in ('.raxml.bestTree',):
                cand = cellphy_tree_dir / (phy_path.stem + ext)
                if cand.exists():
                    tree_file = str(cand); break

        try:
            results = run_snyder(
                str(phy_path),
                n_inv        = n_inv,
                m_delta      = args.m_delta,
                m_T          = args.m_T,
                delta_rate   = args.delta_rate,
                delta_min    = args.delta_min,
                delta_max    = args.delta_max,
                T_min_factor = args.T_min_factor,
                T_max_factor = args.T_max_factor,
                output_dir   = str(out_dir),
                save_grid    = args.save_grid,
                verbose      = verbose,
                tree_path    = tree_file,
                m_theta      = args.m_theta,
                theta_min    = args.theta_min,
                theta_max    = args.theta_max,
                m_fADO       = args.m_fADO,
                fADO_max     = args.fADO_max,
                m_mSeqE      = args.m_mSeqE,
                mSeqE_max    = args.mSeqE_max,
            )
        except Exception as e:
            print(f'  ERROR: {e}')
            continue

        # Coverage
        dl, dh = results['delta_hpd95']
        Tl, Th = results['T_hpd95']
        d_in_ci = (true_d is not None) and (dl <= true_d <= dh)
        T_in_ci = (true_T is not None) and (Tl <= true_T <= Th)
        if true_d:
            d_err = (results['delta_mean'] - true_d) / true_d * 100
            T_err = (results['T_mean']     - true_T) / true_T * 100
            print(f'  Δ={true_d}: mean={results["delta_mean"]:.3g}  '
                  f'err={d_err:+.1f}%  HPD=[{dl:.3g},{dh:.3g}]  '
                  f'{"✓" if d_in_ci else "✗"}')
            print(f'  T={true_T}: mean={results["T_mean"]:.4g}  '
                  f'err={T_err:+.1f}%  HPD=[{Tl:.4g},{Th:.4g}]  '
                  f'{"✓" if T_in_ci else "✗"}')
            print(f'  Δ×T={results["deltaT_mean"]:.4g}  '
                  f'(true={true_d*true_T:.4g})  '
                  f'filter={results["filter_time_s"]:.2f}s')

        summary_rows.append({
            'file':         phy_path.name,
            'Delta':        true_d,
            'T':            true_T,
            'n':            params.get('n'),
            'nS':           params.get('nS'),
            'nInv':         n_inv,
            'delta_mean':   results['delta_mean'],
            'delta_lo95':   dl,
            'delta_hi95':   dh,
            'T_mean':       results['T_mean'],
            'T_lo95':       Tl,
            'T_hi95':       Th,
            'deltaT_mean':  results['deltaT_mean'],
            'delta_in_ci':  d_in_ci,
            'T_in_ci':      T_in_ci,
            'tmrca':        results.get('tmrca_input', results.get('tmrca_upgma')),
            'filter_s':     results['filter_time_s'],
            'wall_s':       results['wall_time_s'],
        })
        print()

    # ── Batch summary CSV ─────────────────────────────────────────────────────
    elapsed_total = time.time() - t_total
    summary_csv   = out_dir / 'snyder_batch_summary.csv'
    all_keys = ['file', 'Delta', 'T', 'n', 'nS', 'nInv',
                'delta_mean', 'delta_lo95', 'delta_hi95',
                'T_mean', 'T_lo95', 'T_hi95',
                'deltaT_mean', 'delta_in_ci', 'T_in_ci',
                'tmrca', 'filter_s', 'wall_s']
    if summary_rows:
        with open(summary_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=all_keys, extrasaction='ignore')
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f'\n{"═"*70}')
    print(f'Batch complete  ({elapsed_total:.1f}s total)')
    n   = len(summary_rows)
    n_d = sum(1 for r in summary_rows if r.get('delta_in_ci'))
    n_T = sum(1 for r in summary_rows if r.get('T_in_ci'))
    if n:
        print(f'Coverage (95% HPD): Δ={n_d}/{n} ({n_d/n*100:.0f}%)  '
              f'T={n_T}/{n} ({n_T/n*100:.0f}%)')

    print(f'\n  {"File":<46} {"TrueΔ":>7} {"Δ mean":>7} {"Δ✓":>3}  '
          f'{"TrueT":>7} {"T mean":>7} {"T✓":>3}  {"Δ×T":>6}  {"ms":>6}')
    print('  ' + '─' * 88)
    for r in summary_rows:
        fn    = Path(r['file']).stem[-44:]
        fv    = lambda k, f='.3g': format(r.get(k,''), f) if isinstance(r.get(k,''), float) else str(r.get(k,''))
        ms    = int((r.get('filter_s') or 0) * 1000)
        print(f'  {fn:<46} {fv("Delta"):>7} {fv("delta_mean"):>7} '
              f'{"✓" if r.get("delta_in_ci") else "✗":>3}  '
              f'{fv("T"):>7} {fv("T_mean"):>7} '
              f'{"✓" if r.get("T_in_ci") else "✗":>3}  '
              f'{fv("deltaT_mean"):>6}  {ms:>5}ms')

    if summary_rows:
        print(f'\n  Batch CSV: {summary_csv}')

if __name__ == '__main__':
    main()
