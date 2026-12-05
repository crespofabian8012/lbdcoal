"""
lbdcoal.batch.vipr — Batch VIPR-TF inference on all .phy files in a directory
=============================================================================

Reads *_vipr_posterior.json to skip already-completed datasets (--skip-existing).

Saves per file:
  <stem>_vipr_posterior.json    summary stats + ELBO
  <stem>_vipr_samples.csv       10,000 posterior samples (delta, T_origin, deltaT)
  <stem>_vipr_trace.csv         ELBO + delta/T mean per gradient step

Usage
-----
  python -m lbdcoal.batch.vipr \\
    --phy-dir /path/to/true_haplotypes_dir/ \\
    --output  /path/to/output_vipr/ \\
    --n-steps 600 --K 5 --lr 0.03

  # Resume (skip already done):
  python -m lbdcoal.batch.vipr --phy-dir ... --output ... --skip-existing

  # Quick smoke test (50 steps):
  python -m lbdcoal.batch.vipr --phy-dir ... --output ... --n-steps 50 --K 3
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

# ── Import vipr_tf from same directory ───────────────────────────────────────

try:
    from lbdcoal.inference.vipr_tf import train_vipr, read_phylip
except ImportError as e:
    sys.exit(f"Could not import vipr_tf: {e}\n"
             "Make sure felsenstein_tf.py and vipr_tf.py are in the same folder.")

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    print(f'TensorFlow {tf.__version__}  GPUs: {[g.name for g in gpus]}')
    if not gpus:
        print('WARNING: No Metal GPU found — running on CPU (will be slow).')
        print('         pip install tensorflow-metal  to enable GPU.')
except Exception:
    pass

def parse_n_inv(filename: str, default: int = 0) -> int:
    # v2: observed invariant count for with-error files (nInvobs=)
    m = re.search(r'nInvobs=(\d+)', filename) or re.search(r'nInv=(\d+)', filename)
    return int(m.group(1)) if m else default

def parse_true_params(filename: str) -> dict:
    p = {}
    for key in ('Delta', 'T', 'n', 'nS', 'nInv'):
        m = re.search(rf'(?<![A-Za-z]){key}=([0-9]+(?:\.[0-9]+)?)', filename)
        if m:
            p[key] = float(m.group(1))
    return p

def hpd(x, mass=0.95):
    """Shortest interval containing `mass` of the draws."""
    x = np.sort(np.asarray(x, float)); n = len(x)
    if n < 3:
        return (float('nan'), float('nan'))
    m = max(1, int(np.floor(mass * n)))
    w = x[m:] - x[:n - m]; i = int(np.argmin(w))
    return float(x[i]), float(x[i + m])


def drift_pct(trace, frac=0.2):
    """Relative change (%) of a parameter trace over the last `frac` of the
    steps. Large values mean the optimiser was still moving (not converged)."""
    t = np.asarray(trace, float)
    if len(t) < 10:
        return float('nan')
    k = max(2, int(len(t) * frac))
    a, b = np.mean(t[-k:-k // 2]), np.mean(t[-k // 2:])
    return float(100.0 * (b - a) / a) if a != 0 else float('nan')


def interval_fields(delta_s, T_s, delta_ci95=None, T_ci95=None):
    """Summary-CSV fields with 95% intervals (column names as expected by
    compare_all_methods.py)."""
    dlo, dhi = hpd(delta_s); tlo, thi = hpd(T_s)
    out = {'hpd95_lo': dlo, 'hpd95_hi': dhi, 'T_hpd95_lo': tlo, 'T_hpd95_hi': thi,
           'delta_median': float(np.median(delta_s)), 'T_median': float(np.median(T_s))}
    if delta_ci95 is not None:
        out['delta_lo95'], out['delta_hi95'] = float(delta_ci95[0]), float(delta_ci95[1])
    if T_ci95 is not None:
        out['T_lo95'], out['T_hi95'] = float(T_ci95[0]), float(T_ci95[1])
    return out


def run_one(phy_path: Path, out_dir: Path, n_steps: int, K: int, lr: float,
            delta_rate: float, delta_init: float, T_init: float, seed: int,
            log_every: int, verbose: bool) -> dict | None:
    """Run VIPR-TF on one .phy file. Returns summary dict."""
    stem    = phy_path.stem
    n_inv   = parse_n_inv(phy_path.name)
    params  = parse_true_params(phy_path.name)

    print(f'\n{"─"*70}')
    print(f'File  : {phy_path.name}')
    if params.get('Delta'):
        print(f'True  : Δ={params["Delta"]}  T={params["T"]}  '
              f'n={params.get("n","")}  nS={params.get("nS","")}  nInv={n_inv}')

    # Read sequences
    names, seqs, n_taxa, n_sites = read_phylip(str(phy_path))

    # Remove healthycell root if present
    hc = [i for i, nm in enumerate(names) if nm == 'healthycell']
    if hc:
        mask   = [i for i in range(len(names)) if i not in hc]
        names  = [names[i] for i in mask]
        seqs   = seqs[mask]
        n_taxa = len(names)
        print(f'  Removed healthycell → {n_taxa} taxa')

    print(f'  {n_taxa} taxa  {n_sites} sites  nInv={n_inv}')

    t0 = time.time()
    try:
        results = train_vipr(
            seqs, n_inv, n_taxa, n_sites,
            n_steps    = n_steps,
            K          = K,
            lr         = lr,
            seed       = seed,
            delta_rate = delta_rate,
            delta_init = delta_init,
            T_init     = T_init,
            verbose    = verbose,
            log_every  = log_every,
        )
    except Exception as e:
        print(f'  ERROR: {e}')
        return None

    elapsed = time.time() - t0
    print(f'  Done: Δ={results["delta_mean"]:.3f}  T={results["T_mean"]:.4f}  '
          f'ELBO={results["elbo_trace"][-1]:.1f}  ({elapsed/60:.1f} min)')

    # ── Save posterior JSON ───────────────────────────────────────────────────
    import json
    post_summary = {
        'phy':         phy_path.name,
        'n_inv':       n_inv,
        'n_steps':     n_steps,
        'K':           K,
        'lr':          lr,
        'delta_mean':  results['delta_mean'],
        'delta_ci95':  list(results['delta_ci95']),
        'T_mean':      results['T_mean'],
        'T_ci95':      list(results['T_ci95']),
        'deltaT_mean': results['deltaT_mean'],
        'final_elbo':  float(results['elbo_trace'][-1]),
        'wall_time_s': elapsed,
    }
    json_path = out_dir / f'{stem}_vipr_posterior.json'
    with open(json_path, 'w') as f:
        json.dump(post_summary, f, indent=2)

    # ── Save posterior samples CSV ────────────────────────────────────────────
    # train_vipr returns variational params (tf.Variable), not raw samples.
    # Regenerate 10,000 draws from q_ψ(Δ,T) = LogNormal(μ,σ) × LogNormal(μ,σ).
    import csv
    _rng    = np.random.default_rng(seed)
    _params = results['params']
    import tensorflow as _tf
    _mu_d   = float(_params['mu_delta'].numpy())
    _sig_d  = float(_tf.exp(_params['log_sig_delta']).numpy())
    _mu_T   = float(_params['mu_T'].numpy())
    _sig_T  = float(_tf.exp(_params['log_sig_T']).numpy())
    delta_s = np.exp(_rng.normal(_mu_d, _sig_d, 10_000))
    T_s     = np.exp(_rng.normal(_mu_T, _sig_T, 10_000))
    samp_path = out_dir / f'{stem}_vipr_samples.csv'
    with open(samp_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['delta', 'T_origin', 'deltaT'])
        for d, t in zip(delta_s, T_s):
            w.writerow([round(d, 6), round(t, 6), round(d*t, 6)])

    # ── Save ELBO trace CSV ───────────────────────────────────────────────────
    trace_path = out_dir / f'{stem}_vipr_trace.csv'
    with open(trace_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'elbo', 'delta_mean', 'T_mean'])
        for i, (e, d, t) in enumerate(zip(results['elbo_trace'],
                                          results['delta_trace'],
                                          results['T_trace']), 1):
            w.writerow([i, round(e, 2), round(d, 4), round(t, 6)])

    # FIX: intervals and a convergence check in the summary. The summary CSV had
    # point estimates only, so the comparison script could not compute coverage.
    # Adam moves each variational mean by about lr per step, so with
    # n_steps * lr = 300 * 0.002 = 0.6 the log-means could move at most
    # e^0.6 = 1.8-fold from the initial values: every dataset ended near
    # delta_init = 20 and T_init * 1.8 = 0.18. The drift columns flag this.
    d_drift = drift_pct(results['delta_trace'])
    t_drift = drift_pct(results['T_trace'])
    converged = bool(abs(d_drift) < 2.0 and abs(t_drift) < 2.0)
    if not converged:
        print(f'  WARNING: not converged (last-20% drift: delta {d_drift:+.1f}%, '
              f'T {t_drift:+.1f}%). Increase --n-steps or --lr.')
    print(f'  Saved: {json_path.name}')
    return {**params, 'file': phy_path.name, 'delta_mean': results['delta_mean'],
            'T_mean': results['T_mean'], 'elbo': float(results['elbo_trace'][-1]),
            'wall_min': round(elapsed/60, 1),
            **interval_fields(delta_s, T_s, results.get('delta_ci95'), results.get('T_ci95')),
            'delta_drift_pct': round(d_drift, 2), 'T_drift_pct': round(t_drift, 2),
            'converged': converged}

def main():
    ap = argparse.ArgumentParser(
        description='Batch VIPR-TF inference on all .phy files')
    ap.add_argument('--phy-dir',      required=True,
                    help='Directory containing .phy files')
    ap.add_argument('--output',       default=None,
                    help='Output directory (default: phy-dir/output_vipr)')
    ap.add_argument('--n-steps',      type=int,   default=600,
                    help='Gradient steps per dataset (default 300)')
    ap.add_argument('--K',            type=int,   default=5,
                    help='Multi-sample ELBO K (default 5)')
    ap.add_argument('--lr',           type=float, default=0.03,
                    help='Adam learning rate (default 0.002)')
    ap.add_argument('--delta-rate',   type=float, default=0.05)
    ap.add_argument('--delta-init',   type=float, default=5.0,
                    help='Initial Δ (default 20.0)')
    ap.add_argument('--T-init',       type=float, default=0.3,
                    help='Initial T (default 0.1)')
    ap.add_argument('--seed',         type=int,   default=42)
    ap.add_argument('--log-every',    type=int,   default=20,
                    help='Print progress every N steps (default 20)')
    ap.add_argument('--skip-existing',action='store_true',
                    help='Skip datasets whose _vipr_posterior.json already exists')
    ap.add_argument('--verbose',      action='store_true', default=True)
    ap.add_argument('--quiet',        action='store_true',
                    help='Suppress per-step output')
    args = ap.parse_args()

    phy_dir = Path(args.phy_dir)
    out_dir = Path(args.output) if args.output else phy_dir.parent / 'output_vipr'
    out_dir.mkdir(parents=True, exist_ok=True)

    phy_files = sorted(phy_dir.glob('*.phy'))
    if not phy_files:
        sys.exit(f'No .phy files found in {phy_dir}')

    verbose = not args.quiet

    print(f'\nBatch VIPR-TF run')
    print(f'  phy_dir  : {phy_dir}')
    print(f'  output   : {out_dir}')
    print(f'  datasets : {len(phy_files)}')
    print(f'  n_steps  : {args.n_steps}  K={args.K}  lr={args.lr}  '
          f'init delta={args.delta_init} T={args.T_init}')
    reach = args.n_steps * args.lr
    print(f'  max movement of each log-mean ~ n_steps*lr = {reach:.2f} '
          f'(x{np.exp(reach):.0f} from the initial value)')
    if reach < 3.0:
        print('  WARNING: n_steps*lr < 3: the variational means cannot move far from '
              'the initial values (need about |log(true/init)| + margin).')
    print()

    summary_rows = []
    t_total = time.time()

    for i, phy_path in enumerate(phy_files, 1):
        print(f'[{i}/{len(phy_files)}]', end=' ')

        # Skip if already done
        json_done = out_dir / f'{phy_path.stem}_vipr_posterior.json'
        if args.skip_existing and json_done.exists():
            print(f'SKIP (already done): {phy_path.name}')
            # Load existing result for summary
            import json
            with open(json_done) as f:
                r = json.load(f)
            p = parse_true_params(phy_path.name)
            row = {**p, 'file': phy_path.name,
                   'delta_mean': r.get('delta_mean'),
                   'T_mean': r.get('T_mean'),
                   'elbo': r.get('final_elbo'),
                   'wall_min': round(r.get('wall_time_s',0)/60,1)}
            samp = out_dir / f'{phy_path.stem}_vipr_samples.csv'
            if samp.exists():
                arr = np.genfromtxt(samp, delimiter=',', names=True)
                row.update(interval_fields(arr['delta'], arr['T_origin'],
                                           r.get('delta_ci95'), r.get('T_ci95')))
            tr = out_dir / f'{phy_path.stem}_vipr_trace.csv'
            if tr.exists():
                t_ = np.genfromtxt(tr, delimiter=',', names=True)
                dd, td = drift_pct(t_['delta_mean']), drift_pct(t_['T_mean'])
                row.update({'delta_drift_pct': round(dd, 2), 'T_drift_pct': round(td, 2),
                            'converged': bool(abs(dd) < 2.0 and abs(td) < 2.0)})
            summary_rows.append(row)
            continue

        row = run_one(
            phy_path, out_dir,
            n_steps    = args.n_steps,
            K          = args.K,
            lr         = args.lr,
            delta_rate = args.delta_rate,
            delta_init = args.delta_init,
            T_init     = args.T_init,
            seed       = args.seed,
            log_every  = args.log_every,
            verbose    = verbose,
        )
        if row:
            summary_rows.append(row)

    # ── Batch summary ─────────────────────────────────────────────────────────
    import csv as _csv
    total_elapsed = time.time() - t_total
    summary_csv = out_dir / 'vipr_batch_summary.csv'
    if summary_rows:
        keys = ['file', 'Delta', 'T', 'n', 'nS', 'nInv',
                'delta_mean', 'delta_median', 'hpd95_lo', 'hpd95_hi', 'delta_lo95', 'delta_hi95',
                'T_mean', 'T_median', 'T_hpd95_lo', 'T_hpd95_hi', 'T_lo95', 'T_hi95',
                'elbo', 'delta_drift_pct', 'T_drift_pct', 'converged', 'wall_min']
        with open(summary_csv, 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)

    print(f'\n{"═"*70}')
    print(f'Batch complete  ({total_elapsed/60:.1f} min total)')
    print(f'  Results : {out_dir}')
    if summary_rows:
        print(f'  Summary : {summary_csv}')
    print(f'\n  {"File":<48} {"Δ mean":>8} {"T mean":>8} {"ELBO":>10} {"min":>6}')
    print(f'  {"─"*80}')
    for r in summary_rows:
        fn = Path(r['file']).stem[-46:]
        print(f'  {fn:<48} {r.get("delta_mean", "?"):>8.3g} '
              f'{r.get("T_mean","?"):>8.4g} '
              f'{r.get("elbo","?"):>10.1f} '
              f'{r.get("wall_min","?"):>6.1f}')

if __name__ == '__main__':
    main()
