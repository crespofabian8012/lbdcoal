"""
lbdcoal.inference.smc2 — SMC² (Sequential Monte Carlo Squared)
for LBD Coalescent Inference
=====================================================

Reference:
  Chopin, Jacob & Papaspiliopoulos (2013). "SMC²: an efficient algorithm for
  sequential analysis of state space models." JRSS-B 75(3):397-426.

  Moral, Doucet & Jasra (2006). "Sequential Monte Carlo samplers."
  JRSS-B 68(3):411-436.  [basis for the tempering schedule]

Architecture
-----------
  Outer SMC: N θ-particles representing P(Δ, T | data)
  Inner SMC: M x-particles (coalescent trees) per θ-particle

  ELIMINATES the PMCMC sticky-chain problem:
  - No MH acceptance/rejection
  - Posterior approximated by a WEIGHTED PARTICLE CLOUD
  - Sequential tempering: β: 0 → 1 in L steps → avoids weight degeneracy
  - MCMC rejuvenation at each temperature maintains particle diversity

Key advantage vs PMCMC
-----------------------
  PMCMC logZ variance σ≈8 nats → sticky chain → 0% acceptance in PT.
  SMC²:  each θ-particle has its OWN independent logZ estimate.
         Weight update: Δw = exp((β_new - β_old) × logZ(θ)).
         At small temperature increments Δβ × logZ ≈ small → no degeneracy.

Algorithm (annealed / tempered SMC²)
--------------------------------------
  1. Sample N θ-particles from prior: θ^(i) ~ p(Δ, T)
  2. For each i: run M-particle inner SMC → logZ^(i)
  3. For β = β_0, β_1, ..., β_L = 1  (temperature ladder):
     a. Incremental weight: w^(i) ← w^(i) × exp(Δβ × logZ^(i))
     b. Normalize; compute ESS
     c. If ESS < N/2:
        - Systematic resample
        - Rejuvenate: R MCMC (PMMH) steps on each θ-particle
     d. Report current posterior approximation
  4. Output: weighted sample from P(Δ, T | data)

Usage
-----
  python -m lbdcoal.inference.smc2 --phy data.phy --N 300 --M 50 --n-beta 20 \\
      --n-inv 405 --verbose --output-csv posterior_smc2.csv

  OR import:
    from lbdcoal.inference.smc2 import run_smc2
    result = run_smc2(sequences, site_weights, N=300, M=50, n_inv=405)
"""

import sys, argparse, time
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from lbdcoal.io.phylip import read_phylip
from lbdcoal.coalescent.priors import (log_prior_delta, log_prior_T,
                                       gelman_rubin as _gelman_rubin)
from lbdcoal.coalescent.lbd import sample_T_origin

# ── Inner SMC dispatcher (same as pmcmc_pt.py) ───────────────────────────────

def _run_inner_smc(sequences, site_weights, delta, T_origin,
                   theta, K, M, n_inv, beta, kernel_name, rng,
                   use_jax: bool = False) -> float:
    """Run M-particle inner SMC at temperature β; return β × logZ.

    use_jax=False (default): NumPy vectorised path — predictable ~6s/call,
      no JIT compilation overhead per (Δ,T) pair, safe in ThreadPoolExecutor.
    use_jax=True: JAX XLA path — faster IF compiled graph is cached, but
      triggers recompilation when jax-metal is installed (causes 7-8× slowdown).
    """
    if use_jax:
        raise NotImplementedError('the JAX inner SMC is not part of lbdcoal')

    # NumPy vectorised path (default — stable performance, no Metal issues)
    from lbdcoal.likelihood.smc_fast import run_inner_smc_fast
    # For temperature == 1.0 use direct path; for β<1 scale the logZ
    if beta == 1.0:
        return float(run_inner_smc_fast(sequences, site_weights, delta, T_origin,
                                         theta, K, M, n_inv, rng=rng))
    return float(run_inner_smc_fast(sequences, site_weights, delta, T_origin,
                                     theta, K, M, n_inv, rng=rng) * beta)

# ── SMC² core ────────────────────────────────────────────────────────────────
#
# FIXES (v2)
#  1. Marginal-likelihood (evidence) estimate: at each tempering step
#        log Z += log sum_i W_{prev}^i exp(dbeta * logZ_i),
#     with W_prev the NORMALISED weights before the update. Previously the
#     unnormalised weights were averaged, which is only correct right after a
#     resampling step.
#  2. Posterior summaries come from the final (beta = 1) weighted particles only,
#     resampled and rejuvenated at beta = 1. Previously particles from all steps
#     with beta >= 0.5 were pooled, mixing tempered distributions into the
#     credible intervals (too wide, inconsistent with the reported mean).
#  3. MCMC rejuvenation uses a log-normal random walk on (Delta, T) with the
#     correct Hastings term  log(Delta'/Delta) + log(T'/T);  proposals with
#     Delta' < min_delta are rejected (truncated prior) instead of clamped,
#     which broke reversibility.
#  4. Initial particles are drawn from the same truncated prior,
#     Delta = min_delta + Exp(rate) (exact by memorylessness), instead of
#     max(min_delta, Exp(rate)), which put a point mass at min_delta.
#  5. The inner SMC (smc_fast / smc_emc) now uses the exact GTJC16 matrix and
#     forest likelihood-ratio weights (see those files).

def _logsumexp(x):
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x)
    if not np.isfinite(m):
        return m
    return float(m + np.log(np.sum(np.exp(x - m))))


def _systematic_resample(W, rng):
    N = len(W)
    idx = np.searchsorted(np.cumsum(W), (rng.uniform() + np.arange(N)) / N)
    return np.clip(idx, 0, N - 1)


def _hpd(x, prob=0.95):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    k = max(1, int(np.floor(prob * n)))
    if n <= k:
        return float(x[0]), float(x[-1])
    widths = x[k:] - x[:n - k]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k])


def run_smc2(sequences: np.ndarray,
             site_weights: np.ndarray,
             N: int = 300,
             M: int = 50,
             n_inv: int = 0,
             n_beta: int = 20,
             delta_rate: float = 0.05,
             min_delta: float = 0.5,
             theta_fixed: float = 1.0,
             K: float = 0.8,
             sigma_delta: float = 0.3,
             sigma_T: float = 0.3,
             n_mcmc: int = 3,
             n_final_mcmc: int = 3,
             ess_threshold: float = 0.5,
             kernel_name: str = 'priorpost',
             n_workers: int = 4,
             base_seed: int = 42,
             use_jax: bool = False,
             verbose: bool = False) -> dict:
    """
    Tempered SMC² for the joint posterior P(Delta, T | data).

    Target at temperature beta: p(Delta, T) * Zhat(Delta, T)^beta, where Zhat
    is the inner-SMC estimate of p(data | Delta, T). Each theta-particle keeps
    its own logZhat; at beta = 1 the procedure is an exact-approximate
    (pseudo-marginal) sampler of the posterior.

    Returns
    -------
    dict with posterior summaries (from the beta = 1 particles), the log
    evidence estimate, the equally weighted final sample and diagnostics.
    """
    rng_master = np.random.default_rng(base_seed)
    theta_val  = theta_fixed if theta_fixed > 0 else 1.0

    def log_prior(d, T):
        if d < min_delta or T <= 0:
            return -np.inf
        return log_prior_delta(d, delta_rate) + log_prior_T(T, d)

    # ── 1. Initial theta-particles from the (truncated) prior ───────────────
    deltas = min_delta + rng_master.exponential(1.0 / delta_rate, size=N)
    Ts     = np.array([float(sample_T_origin(d, rng_master)) for d in deltas])
    rngs   = [np.random.default_rng(base_seed + i) for i in range(N)]
    log_w  = np.zeros(N)

    if verbose:
        print(f"  SMC²: N={N} θ-particles × M={M} inner particles  |  "
              f"{n_beta} β-steps  |  {n_mcmc} MCMC moves per resampling")
        print(f"  Initialising logZ for all {N} θ-particles...")
    t_init = time.time()

    def _logZ(d, T, rng):
        return _run_inner_smc(sequences, site_weights, d, T, theta_val, K,
                              M, n_inv, 1.0, kernel_name, rng, use_jax=use_jax)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        logZ_all = np.array(list(pool.map(lambda i: _logZ(deltas[i], Ts[i], rngs[i]),
                                          range(N))))
    if verbose:
        print(f"  Init done in {time.time()-t_init:.1f}s  "
              f"logZ: mean={logZ_all.mean():.1f}  std={logZ_all.std():.1f}")

    def _rejuvenate(beta, n_moves, step_tag):
        """Pseudo-marginal MH moves targeting p(θ) Zhat(θ)^beta."""
        def one(i):
            rng_i = np.random.default_rng(base_seed + 7919 * i + step_tag)
            d_c, T_c, lz_c = deltas[i], Ts[i], logZ_all[i]
            lp_c = log_prior(d_c, T_c)
            acc = 0
            for _ in range(n_moves):
                d_n = d_c * np.exp(rng_i.normal(0.0, sigma_delta))
                T_n = T_c * np.exp(rng_i.normal(0.0, sigma_T))
                lp_n = log_prior(d_n, T_n)
                if not np.isfinite(lp_n):
                    continue                       # outside prior support: reject
                lz_n = _logZ(d_n, T_n, rng_i)
                log_alpha = (beta * (lz_n - lz_c) + (lp_n - lp_c)
                             + np.log(d_n / d_c) + np.log(T_n / T_c))  # log-normal RW
                if np.log(rng_i.uniform()) < log_alpha:
                    d_c, T_c, lz_c, lp_c = d_n, T_n, lz_n, lp_n
                    acc += 1
            return d_c, T_c, lz_c, acc
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            res = list(pool.map(one, range(N)))
        n_acc = 0
        for i, (d, T, lz, a) in enumerate(res):
            deltas[i], Ts[i], logZ_all[i] = d, T, lz
            n_acc += a
        return n_acc / max(N * n_moves, 1)

    # ── 2. Tempering β: 0 → 1 ────────────────────────────────────────────────
    beta_schedule  = np.linspace(0.0, 1.0, n_beta + 1)[1:]
    beta_prev      = 0.0
    log_Z_evidence = 0.0
    resample_count = 0
    acc_rates      = []
    t_start = time.time()

    for step_idx, beta in enumerate(beta_schedule):
        dbeta = beta - beta_prev

        # Evidence increment with the normalised previous weights
        log_W_prev = log_w - _logsumexp(log_w)
        log_Z_evidence += _logsumexp(log_W_prev + dbeta * logZ_all)

        # Weight update
        log_w = log_w + dbeta * logZ_all
        W = np.exp(log_w - _logsumexp(log_w))
        ess = 1.0 / np.sum(W ** 2)

        if verbose:
            elapsed = time.time() - t_start
            eta = elapsed / (step_idx + 1) * (n_beta - step_idx - 1)
            print(f"  β={beta:.3f}: ESS={ess:.0f}/{N}  logZ_evid={log_Z_evidence:.1f}  "
                  f"Δ_wmean={np.dot(W, deltas):.2f}  T_wmean={np.dot(W, Ts):.4f}  "
                  f"ETA {eta/60:.1f}min")

        # Resample + rejuvenate when ESS drops (always at the final step, so the
        # returned sample is equally weighted and diversified at β = 1)
        last = step_idx == n_beta - 1
        if ess < N * ess_threshold or last:
            resample_count += 1
            idx = _systematic_resample(W, np.random.default_rng(base_seed + 10000 + step_idx))
            deltas, Ts, logZ_all = deltas[idx].copy(), Ts[idx].copy(), logZ_all[idx].copy()
            log_w = np.zeros(N)
            n_moves = n_final_mcmc if last else n_mcmc
            if n_moves > 0:
                if verbose:
                    print(f"    → Resampled (#{resample_count}); {n_moves} MCMC moves at β={beta:.3f}")
                acc_rates.append(_rejuvenate(beta, n_moves, step_idx))

        beta_prev = beta

    # ── 3. Posterior summaries from the β = 1 particles ─────────────────────
    d_lo, d_hi = _hpd(deltas, 0.95)
    T_lo, T_hi = _hpd(Ts, 0.95)
    return {
        'delta_mean':    float(np.mean(deltas)),
        'delta_median':  float(np.median(deltas)),
        'delta_lo90':    float(np.percentile(deltas, 5)),
        'delta_hi90':    float(np.percentile(deltas, 95)),
        'delta_hpd95':   (d_lo, d_hi),
        'T_mean':        float(np.mean(Ts)),
        'T_median':      float(np.median(Ts)),
        'T_lo90':        float(np.percentile(Ts, 5)),
        'T_hi90':        float(np.percentile(Ts, 95)),
        'T_hpd95':       (T_lo, T_hi),
        'log_evidence':  float(log_Z_evidence),
        'n_resample':    resample_count,
        'mh_acceptance': float(np.mean(acc_rates)) if acc_rates else float('nan'),
        'n_unique':      int(len(np.unique(np.round(deltas, 10)))),
        'chain_delta':   deltas.copy(),     # equally weighted β = 1 sample
        'chain_T':       Ts.copy(),
        'final_deltas':  deltas,
        'final_Ts':      Ts,
        'final_weights': np.full(N, 1.0 / N),
        'ess_final':     float(N),
    }

# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='SMC² for LBD coalescent inference')
    ap.add_argument('--phy',           required=True)
    ap.add_argument('--N',             type=int, default=300,
                    help='Outer θ-particles (default: 300)')
    ap.add_argument('--M',             type=int, default=50,
                    help='Inner x-particles per θ (default: 50)')
    ap.add_argument('--n-beta',        type=int, default=20,
                    help='Temperature steps β: 0→1 (default: 20)')
    ap.add_argument('--n-mcmc',        type=int, default=3,
                    help='MCMC rejuvenation steps per resample (default: 3)')
    ap.add_argument('--n-final-mcmc',  type=int, default=3,
                    help='MCMC moves at β=1 after the final resampling (default: 3)')
    ap.add_argument('--n-inv',         type=int, default=0)
    ap.add_argument('--n-workers',     type=int, default=4)
    ap.add_argument('--delta-rate',    type=float, default=0.05)
    ap.add_argument('--min-delta',     type=float, default=0.5)
    ap.add_argument('--theta-fixed',   type=float, default=1.0)
    ap.add_argument('--sigma-delta',   type=float, default=0.3)
    ap.add_argument('--sigma-T',       type=float, default=0.3)
    ap.add_argument('--ess-threshold', type=float, default=0.5)
    ap.add_argument('--kernel',        default='priorpost',
                    choices=['priorpost', 'batch-dedup'],
                    help='Inner SMC kernel')
    ap.add_argument('--seed',          type=int, default=42)
    ap.add_argument('--output-csv',    default=None)
    ap.add_argument('--verbose',       action='store_true')
    args = ap.parse_args()

    import re
    if args.n_inv == 0:
        m = (re.search(r'nInvobs=([0-9]+)', args.phy)
             or re.search(r'nInv=([0-9]+)', args.phy))
        if m: args.n_inv = int(m.group(1))

    names, seqs, n_taxa, n_sites = read_phylip(args.phy)
    hc = [i for i, n in enumerate(names) if n == 'healthycell']
    if hc:
        mask = [i for i in range(n_taxa) if i not in hc]
        seqs = seqs[mask]; n_taxa = seqs.shape[0]
    sw = np.ones(n_sites, dtype=np.float64)

    print(f"SMC²: n={n_taxa}, {n_sites} sites, nInv={args.n_inv}")
    print(f"  θ-particles N={args.N}  inner M={args.M}  "
          f"β-steps={args.n_beta}  MCMC={args.n_mcmc}")
    print()

    t0 = time.time()
    r  = run_smc2(
        seqs, sw,
        N            = args.N,
        M            = args.M,
        n_inv        = args.n_inv,
        n_beta       = args.n_beta,
        delta_rate   = args.delta_rate,
        min_delta    = args.min_delta,
        theta_fixed  = args.theta_fixed,
        K            = 0.8,
        sigma_delta  = args.sigma_delta,
        sigma_T      = args.sigma_T,
        n_mcmc       = args.n_mcmc,
        n_final_mcmc = args.n_final_mcmc,
        ess_threshold= args.ess_threshold,
        kernel_name  = args.kernel,
        n_workers    = args.n_workers,
        base_seed    = args.seed,
        verbose      = args.verbose)
    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"SMC² POSTERIOR  (log evidence = {r['log_evidence']:.1f})")
    print(f"  Δ: {r['delta_mean']:.2f}  95% HPD [{r['delta_hpd95'][0]:.1f}, {r['delta_hpd95'][1]:.1f}]"
          f"  (90% CI [{r['delta_lo90']:.1f}, {r['delta_hi90']:.1f}])")
    print(f"  T: {r['T_mean']:.4f}  95% HPD [{r['T_hpd95'][0]:.4f}, {r['T_hpd95'][1]:.4f}]"
          f"  (90% CI [{r['T_lo90']:.4f}, {r['T_hi90']:.4f}])")
    print(f"  MH acceptance: {r['mh_acceptance']:.2f}  |  unique particles: {r['n_unique']}/{args.N}")
    print(f"  Final ESS: {r['ess_final']:.0f}/{args.N}  |  "
          f"Resamples: {r['n_resample']}  |  Wall: {elapsed/60:.1f} min")
    print(f"{'='*60}")

    if args.output_csv:
        import csv
        with open(args.output_csv, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['delta', 'T'])
            for d, t in zip(r['chain_delta'], r['chain_T']):
                w.writerow([d, t])
        print(f"  Saved → {args.output_csv}")
