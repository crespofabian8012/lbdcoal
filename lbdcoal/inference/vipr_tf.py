"""
lbdcoal.inference.vipr_tf — VIPR LBD Coalescent Inference with TensorFlow Metal GPU
=====================================================================

Implements VIPR (Variational Inference with Products over Bipartitions)
for the LBD ultrametric coalescent using TensorFlow for GPU acceleration.

References:
  Sidrow, Bouchard-Côté & Elliott (ICML 2025): VIPR
  Burda, Grosse & Salakhutdinov (ICLR 2016): IWAE (multi-sample bound)

Architecture
------------
  q_φ(τ, t | T): N(N-1)/2 independent pairwise logistic-normal times on
                  (0, T_origin) → single-linkage clustering → ultrametric tree
  q_ψ(Δ, T):     LogNormal(μ_Δ, σ_Δ) × LogNormal(μ_T, σ_T)

Multi-sample ELBO:
  L_K = E[ log(1/K Σ_k exp(f_k)) ]
  f_k = log p(Y|τ_k,t_k) + log p(τ_k,t_k|Δ_k,T_k) + log p(Δ_k) + log p(T_k|Δ_k)
        − log q_φ(τ_k,t_k|T_k) − log q_ψ(Δ_k) − log q_ψ(T_k)

FIXES (v2, tree density and objective)
---------------------------------------
 1. Tree density q_φ(τ, t | T).  Every pair (u,v) belongs to exactly ONE
    product set A_j × B_j: the merge j at which u and v first share a cluster.
    The SLC tree equals (τ, t) iff, for every merge j, the minimum of the
    pairwise times over A_j × B_j equals t_j.  Hence
        q(τ, t) = Π_j  Σ_{w ∈ A_j×B_j} q_w(t_j) Π_{w' ∈ A_j×B_j, w' ≠ w} S_{w'}(t_j)
                = Π_j  [Π_{w ∈ A_j×B_j} S_w(t_j)] · Σ_w q_w(t_j)/S_w(t_j).
    The previous version used only the winning pair's density (no sum over
    A_j × B_j) and multiplied by the survival functions of ALL pairs still in
    different clusters, including pairs that merge later; those later pairs
    were counted again at every earlier merge, so log q was not a density and
    the objective was not an ELBO.
 2. Gradient.  The previous version averaged ∇f_k with equal weights, which is
    the gradient of the single-sample ELBO (K = 1), although L_K was reported.
    The reparameterisation gradient of L_K is Σ_k w̃_k ∇f_k with normalised
    importance weights w̃_k ∝ exp(f_k) (IWAE).  Set --grad equal to reproduce
    the old behaviour.
 3. The LBD prior term is now the density of the ranked labelled genealogy
    (no C(k,2) factors), which is what q_φ(τ, t) is a density of; the old term
    added the constant Σ log C(k,2) to every f_k (no effect on gradients, but
    L_K was not a bound on log p(Y)).
 4. log survival of the standard normal computed with erfc (accurate in the
    upper tail), needed by the hazard terms q_w/S_w.
 5. Diagnostics store the sampled Δ (previously exp(μ_Δ) was stored).

Usage:
  python -m lbdcoal.inference.vipr_tf --phy data.phy --n-inv 405 --n-steps 600 --K 5 --lr 0.03
"""

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

try:
    import tensorflow as tf
except ImportError:
    sys.exit("TensorFlow not found.\n"
             "  Mac M-series: pip install tensorflow tensorflow-metal\n"
             "  CPU only:     pip install tensorflow")

from lbdcoal.likelihood.felsenstein_tf import (
    gtjc16_pmat_tf, felsenstein_log_lik_tf, lbd_coal_log_density_tf,
    lbd_Lambda_tf, build_tip_clvs_tf, build_const_clv_tf,
    _log_norm_pdf_tf, _log_norm_cdf_tf, _log_norm_sf_tf,
    _FT, _F64,
)

_SQRT2 = math.sqrt(2.0)


def _log_sf_stable(z):
    """log(1 - Φ(z)) = log(0.5 erfc(z/√2)); accurate for large positive z."""
    z = tf.cast(z, _FT)
    return tf.math.log(tf.maximum(_F64(0.5) * tf.math.erfc(z / _F64(_SQRT2)),
                                  _F64(1e-300)))


# ── Device detection ──────────────────────────────────────────────────────────

def _check_tf_device():
    gpus = tf.config.list_physical_devices('GPU')
    has_gpu = len(gpus) > 0
    print(f'  TensorFlow {tf.__version__}  GPUs: {[g.name for g in gpus]}', flush=True)
    if has_gpu:
        print('  Backend: Metal GPU — full acceleration active', flush=True)
    else:
        print('  Backend: CPU (no GPU found; install tensorflow-metal)', flush=True)
    return has_gpu

# ── Data reading ──────────────────────────────────────────────────────────────

IUPAC_MAP = {'A':1,'C':2,'G':3,'T':4,'M':5,'R':6,'W':7,'S':8,'Y':9,'K':10,
             'N':0,'-':0,'?':0}

def read_phylip(path):
    lines = [l.strip() for l in open(path) if l.strip()]
    n_taxa, n_sites = map(int, lines[0].split()[:2])
    names, seqs = [], []
    for l in lines[1:n_taxa + 1]:
        p = l.split(None, 1)
        names.append(p[0])
        seqs.append(p[1].replace(' ', ''))
    seqs_int = np.array([[IUPAC_MAP.get(c, 0) for c in s] for s in seqs],
                        dtype=np.int32)
    return names, seqs_int, n_taxa, n_sites

# ── Single-linkage clustering ─────────────────────────────────────────────────

def build_pair_idx(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]

def single_linkage_clustering(t_flat_np, n_taxa, pair_idx, pair_map):
    """
    Returns
      merges          : list of (left_cluster, right_cluster, winning_pair_k)
      cross_per_step  : list of sorted lists of pair indices in A_j × B_j
                        (the pairs whose clusters merge at step j; includes
                        the winning pair).  Every pair appears exactly once.
    """
    clusters         = {i: {i} for i in range(n_taxa)}
    taxon_to_cl      = {i: i   for i in range(n_taxa)}
    active_cl        = list(range(n_taxa))
    next_id          = n_taxa
    active_taxon_pks = set(range(len(pair_idx)))
    merges           = []
    cross_per_step   = []

    while len(active_cl) > 1:
        min_t, min_k = np.inf, -1
        for k in active_taxon_pks:
            if t_flat_np[k] < min_t:
                min_t, min_k = t_flat_np[k], k

        u, v = pair_idx[min_k]
        cl_u = taxon_to_cl[u]
        cl_v = taxon_to_cl[v]

        cross = sorted(pair_map[(min(a, b), max(a, b))]
                       for a in clusters[cl_u] for b in clusters[cl_v])
        merges.append((cl_u, cl_v, min_k))
        cross_per_step.append(cross)
        active_taxon_pks -= set(cross)

        clusters[next_id] = clusters[cl_u] | clusters[cl_v]
        for t in clusters[next_id]:
            taxon_to_cl[t] = next_id
        active_cl = [nd for nd in active_cl if nd not in (cl_u, cl_v)]
        active_cl.append(next_id)
        next_id += 1

    return merges, cross_per_step

# ── VIPR log q density (TF) ───────────────────────────────────────────────────

def vipr_log_q_tree_tf(merges, cross_per_step, t_pairs_tf,
                        mu_pairs_tf, sig_pairs_tf, T_origin_tf):
    """
    log q_φ(τ, t | T) for single-linkage clustering of independent
    logistic-normal pairwise times on (0, T):

      log q = Σ_j [ Σ_{w∈C_j} log S_w(t_j)
                    + logsumexp_{w∈C_j} ( log q_w(t_j) − log S_w(t_j) ) ],
      C_j = A_j × B_j,
      log q_w(t) = log φ(z_w) − log σ_w + log T − log t − log(T − t),
      log S_w(t) = log Φ(−z_w),   z_w = (logit(t/T) − μ_w)/σ_w.
    """
    log_q = _F64(0.0)
    eps   = _F64(1e-300)
    log_T = tf.math.log(tf.maximum(T_origin_tf, eps))

    for step, (_, _, win_k) in enumerate(merges):
        t_n   = t_pairs_tf[win_k]
        T_mt  = tf.maximum(T_origin_tf - t_n, eps)
        log_t = tf.math.log(tf.maximum(t_n, eps))
        phi_n = log_t - tf.math.log(T_mt)                     # logit(t_n / T)

        idx   = tf.constant(cross_per_step[step], dtype=tf.int32)
        mu_c  = tf.gather(mu_pairs_tf, idx)
        sig_c = tf.maximum(tf.gather(sig_pairs_tf, idx), _F64(1e-10))
        z_c   = (phi_n - mu_c) / sig_c

        log_S = _log_sf_stable(z_c)                                  # (|C_j|,)
        log_f = (_log_norm_pdf_tf(z_c) - tf.math.log(sig_c)
                 + log_T - log_t - tf.math.log(T_mt))                # (|C_j|,)

        log_q = log_q + tf.reduce_sum(log_S) + tf.reduce_logsumexp(log_f - log_S)

    return log_q

# ── Priors ────────────────────────────────────────────────────────────────────

def log_prior_delta_tf(delta, rate=0.05, delta_max=200.0):
    """Exponential(rate) prior on Δ with a soft quadratic wall above delta_max
    (unnormalised; affects only Δ > delta_max)."""
    log_exp = tf.math.log(_F64(rate)) - _F64(rate) * delta
    excess  = tf.maximum(delta - _F64(delta_max), _F64(0.0))
    return log_exp - _F64(0.05) * excess ** 2

def log_prior_T_tf(T_origin, delta):
    e  = tf.exp(-delta * T_origin)
    om = tf.maximum(_F64(1.0) - e, _F64(1e-15))
    return (_F64(2.0) * tf.math.log(delta) - delta * T_origin
            - _F64(2.0) * tf.math.log(om)
            - delta * e / om)

def _log_lognormal_tf(x, mu, sig):
    lx = tf.math.log(tf.maximum(x, _F64(1e-300)))
    return _log_norm_pdf_tf((lx - mu) / sig) - tf.math.log(sig) - lx

def _log_binom2_sum(n_taxa):
    """Σ_{k=2}^{n} log C(k,2): converts the event-time density returned by
    lbd_coal_log_density_tf into the ranked-labelled-genealogy density."""
    return float(sum(math.log(k * (k - 1) / 2.0) for k in range(2, n_taxa + 1)))

# ── Single-sample ELBO term ───────────────────────────────────────────────────

def elbo_one_sample_tf(mu_pairs, log_sig_pairs, mu_delta, log_sig_delta,
                        mu_T, log_sig_T,
                        eps_pairs, eps_delta, eps_T,
                        merges, cross_per_step,
                        tip_clvs_tf, const_clv_tf, n_inv,
                        theta=1.0, K_lbd=0.8, delta_rate=0.05,
                        log_binom_const=0.0):
    """f_k = log_joint_k − log_q_k for one reparameterised sample
    (SLC topology held fixed within the step)."""
    sig_pairs = tf.exp(log_sig_pairs)
    sig_delta = tf.exp(log_sig_delta)
    sig_T     = tf.exp(log_sig_T)

    log_delta = mu_delta + sig_delta * _F64(eps_delta)
    log_T     = mu_T     + sig_T     * _F64(eps_T)
    delta     = tf.exp(log_delta)
    T_origin  = tf.exp(log_T)

    phi_pairs = mu_pairs + sig_pairs * tf.cast(eps_pairs, _FT)
    t_pairs   = T_origin * tf.sigmoid(phi_pairs)

    log_lik   = felsenstein_log_lik_tf(t_pairs, tip_clvs_tf, const_clv_tf,
                                        merges, theta, n_inv)
    log_coal  = (lbd_coal_log_density_tf(merges, t_pairs, delta, T_origin, K_lbd)
                 - _F64(log_binom_const))
    log_p_delta = log_prior_delta_tf(delta, delta_rate)
    log_p_T     = log_prior_T_tf(T_origin, delta)

    log_q_tree  = vipr_log_q_tree_tf(merges, cross_per_step,
                                     t_pairs, mu_pairs, sig_pairs, T_origin)
    log_q_delta = _log_lognormal_tf(delta,    mu_delta, sig_delta)
    log_q_T     = _log_lognormal_tf(T_origin, mu_T,     sig_T)

    f = (log_lik + log_coal + log_p_delta + log_p_T
         - log_q_tree - log_q_delta - log_q_T)
    return f, delta

# ── Multi-sample ELBO + gradient ──────────────────────────────────────────────

def multi_sample_elbo_and_grad(params, rng, K, n_taxa, pair_idx, pair_map,
                                seqs_int, n_inv,
                                tip_clvs_tf=None, const_clv_tf=None,
                                theta=1.0, K_lbd=0.8, delta_rate=0.05,
                                grad_mode='iwae'):
    """
    Draw K samples; return L_K = log mean exp(f_k) and its gradient.

    grad_mode='iwae'  : Σ_k w̃_k ∇f_k, w̃_k = exp(f_k)/Σ exp(f_j)  (gradient of L_K)
    grad_mode='equal' : (1/K) Σ_k ∇f_k  (gradient of the single-sample ELBO;
                        the behaviour of the previous version)
    """
    mu_pairs, log_sig_pairs = params['mu_pairs'], params['log_sig_pairs']
    mu_delta, log_sig_delta = params['mu_delta'], params['log_sig_delta']
    mu_T,     log_sig_T     = params['mu_T'],     params['log_sig_T']
    keys       = list(params.keys())
    param_list = list(params.values())
    n_pairs    = len(pair_idx)
    log_binom_const = _log_binom2_sum(n_taxa)

    eps_pairs_all = rng.standard_normal((K, n_pairs)).astype(np.float64)
    eps_delta_all = rng.standard_normal(K).astype(np.float64)
    eps_T_all     = rng.standard_normal(K).astype(np.float64)

    f_vals, grads_all, d_samps, T_samps = [], [], [], []
    sig_p_np = np.exp(log_sig_pairs.numpy())

    for k in range(K):
        phi_np    = mu_pairs.numpy() + sig_p_np * eps_pairs_all[k]
        T_k_np    = float(np.exp(mu_T.numpy() +
                          float(np.exp(log_sig_T.numpy())) * eps_T_all[k]))
        t_flat_np = T_k_np / (1.0 + np.exp(-phi_np))
        merges_k, cross_k = single_linkage_clustering(
            t_flat_np, n_taxa, pair_idx, pair_map)

        with tf.GradientTape() as tape:
            f_k, delta_k = elbo_one_sample_tf(
                mu_pairs, log_sig_pairs, mu_delta, log_sig_delta, mu_T, log_sig_T,
                eps_pairs_all[k], eps_delta_all[k], eps_T_all[k],
                merges_k, cross_k,
                tip_clvs_tf, const_clv_tf, n_inv,
                theta, K_lbd, delta_rate, log_binom_const)

        f_k_val = float(f_k.numpy())
        if np.isfinite(f_k_val):
            g = tape.gradient(f_k, param_list)
            grads_all.append([tf.zeros_like(p) if gi is None else gi
                              for gi, p in zip(g, param_list)])
            f_vals.append(f_k_val)
            d_samps.append(float(delta_k.numpy()))
            T_samps.append(T_k_np)

    if not f_vals:
        raise FloatingPointError('all K samples gave non-finite f_k')

    f_arr = np.array(f_vals)
    f_max = f_arr.max()
    w     = np.exp(f_arr - f_max)
    L_K   = float(f_max + np.log(w.sum() / K))      # non-finite samples count as exp(f)=0
    w_tilde = w / w.sum()
    coef = w_tilde if grad_mode == 'iwae' else np.full(len(f_arr), 1.0 / len(f_arr))

    grad_params = {}
    for i, key in enumerate(keys):
        acc = tf.zeros_like(param_list[i])
        for c, g in zip(coef, grads_all):
            acc = acc + _F64(c) * g[i]
        grad_params[key] = tf.cast(acc, _FT)

    diag = {'f_vals': f_arr, 'weights': w_tilde,
            'ess': float(1.0 / np.sum(w_tilde ** 2)),
            'delta_samples': np.array(d_samps), 'T_samples': np.array(T_samps)}
    return L_K, grad_params, diag

# ── Posterior summary ─────────────────────────────────────────────────────────

def _hpd(x, prob=0.95):
    x = np.sort(np.asarray(x))
    n = len(x)
    m = int(np.floor(prob * n))
    widths = x[m:] - x[:n - m]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + m])

def posterior_summary(params, n_samples=10000, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    mu_d  = float(params['mu_delta'].numpy())
    sig_d = float(np.exp(params['log_sig_delta'].numpy()))
    mu_T  = float(params['mu_T'].numpy())
    sig_T = float(np.exp(params['log_sig_T'].numpy()))
    ds = np.exp(rng.normal(mu_d, sig_d, n_samples))
    Ts = np.exp(rng.normal(mu_T, sig_T, n_samples))
    ci = lambda a, lo, hi: (float(np.percentile(a, lo)), float(np.percentile(a, hi)))
    return {
        'delta_mean': float(np.mean(ds)), 'delta_ci95': ci(ds, 2.5, 97.5),
        'delta_hpd95': _hpd(ds),
        'T_mean':     float(np.mean(Ts)), 'T_ci95':     ci(Ts, 2.5, 97.5),
        'T_hpd95':    _hpd(Ts),
        'deltaT_mean': float(np.mean(ds * Ts)),
    }

# ── Main training loop ────────────────────────────────────────────────────────

def train_vipr(seqs_int, n_inv, n_taxa, n_sites,
               n_steps=2000, K=10, lr=0.01, seed=42,
               delta_rate=0.05, theta=1.0, verbose=True,
               delta_init=20.0, T_init=0.1, log_every=10, grad_mode='iwae'):
    rng      = np.random.default_rng(seed)
    pairs    = build_pair_idx(n_taxa)
    pair_map = {p: k for k, p in enumerate(pairs)}
    n_pairs  = len(pairs)

    tip_clvs_tf  = build_tip_clvs_tf(seqs_int)
    const_clv_tf = build_const_clv_tf(n_taxa)

    # Variables on CPU: Metal does not support ResourceGather on float64.
    with tf.device('/CPU:0'):
        params = {
            'mu_pairs':      tf.Variable(tf.zeros(n_pairs, dtype=_FT), name='mu_pairs'),
            'log_sig_pairs': tf.Variable(tf.fill([n_pairs], tf.constant(math.log(0.5), _FT)),
                                         name='log_sig_pairs'),
            'mu_delta':      tf.Variable(tf.constant(math.log(delta_init), _FT), name='mu_delta'),
            'log_sig_delta': tf.Variable(tf.constant(math.log(0.5), _FT), name='log_sig_delta'),
            'mu_T':          tf.Variable(tf.constant(math.log(T_init), _FT), name='mu_T'),
            'log_sig_T':     tf.Variable(tf.constant(math.log(0.5), _FT), name='log_sig_T'),
        }
    optimizer   = tf.keras.optimizers.Adam(learning_rate=lr)
    elbo_trace, delta_trace, T_trace, ess_trace = [], [], [], []
    t0 = time.time()

    if verbose:
        print(f'\nVIPR-TF training: n_taxa={n_taxa}, n_sites={n_sites}, n_inv={n_inv}')
        _check_tf_device()
        print(f'  K={K} samples/step, {n_steps} steps, lr={lr}, gradient={grad_mode}')
        print(f'  {"Step":>6}  {"ELBO_K":>11}  {"Δ mean":>8}  {"T mean":>8}  '
              f'{"Δ std":>7}  {"T std":>7}  {"ESS":>5}  {"sec":>6}')
        print('  ' + '-' * 74)

    for step in range(1, n_steps + 1):
        L_K, grad_params, diag = multi_sample_elbo_and_grad(
            params, rng, K, n_taxa, pairs, pair_map, seqs_int, n_inv,
            tip_clvs_tf=tip_clvs_tf, const_clv_tf=const_clv_tf,
            theta=theta, K_lbd=0.8, delta_rate=delta_rate, grad_mode=grad_mode)

        # Adam minimises: pass −∇L_K.
        optimizer.apply_gradients(zip([-grad_params[k] for k in params],
                                      list(params.values())))

        mu_d  = float(params['mu_delta'].numpy())
        sig_d = float(np.exp(params['log_sig_delta'].numpy()))
        mu_T  = float(params['mu_T'].numpy())
        sig_T = float(np.exp(params['log_sig_T'].numpy()))
        d_mean = float(np.exp(mu_d + 0.5 * sig_d**2))
        T_mean = float(np.exp(mu_T + 0.5 * sig_T**2))
        d_std  = float(np.sqrt((np.exp(sig_d**2) - 1) * np.exp(2*mu_d + sig_d**2)))
        T_std  = float(np.sqrt((np.exp(sig_T**2) - 1) * np.exp(2*mu_T + sig_T**2)))

        elbo_trace.append(L_K); delta_trace.append(d_mean)
        T_trace.append(T_mean); ess_trace.append(diag['ess'])

        if verbose and (step % log_every == 0 or step == 1):
            elapsed = time.time() - t0
            eta_min = elapsed / step * (n_steps - step) / 60.0
            print(f'  {step:6d}  {L_K:11.2f}  {d_mean:8.3f}  {T_mean:8.4f}  '
                  f'{d_std:7.3f}  {T_std:7.4f}  {diag["ess"]:5.2f}  {elapsed:6.0f}s  '
                  f'ETA {eta_min:.0f}m', flush=True)

    post = posterior_summary(params)
    elapsed = time.time() - t0

    if verbose:
        print('\n' + '=' * 60 + '\nVIPR-TF POSTERIOR\n' + '=' * 60)
        print(f"  Delta    : mean={post['delta_mean']:.4f}  "
              f"95%HPD=[{post['delta_hpd95'][0]:.4f}, {post['delta_hpd95'][1]:.4f}]")
        print(f"  T_origin : mean={post['T_mean']:.4f}  "
              f"95%HPD=[{post['T_hpd95'][0]:.4f}, {post['T_hpd95'][1]:.4f}]")
        print(f"  Delta×T  : mean={post['deltaT_mean']:.4f}")
        print(f"  Final ELBO_K: {elbo_trace[-1]:.2f}")
        print(f"  Wall time : {elapsed:.1f}s  ({elapsed/60:.1f} min)\n" + '=' * 60)

    return {**post,
            'elbo_trace':  np.array(elbo_trace),
            'delta_trace': np.array(delta_trace),
            'T_trace':     np.array(T_trace),
            'ess_trace':   np.array(ess_trace),
            'params':      params,
            'elapsed':     elapsed}

# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='VIPR-TF: LBD Coalescent Inference with TensorFlow Metal GPU')
    ap.add_argument('--phy',        required=True)
    ap.add_argument('--n-inv',      type=int,   default=0,
                    help='invariant sites (default: nInvobs= or nInv= from the file name)')
    ap.add_argument('--n-steps',    type=int,   default=600)
    ap.add_argument('--K',          type=int,   default=5)
    ap.add_argument('--lr',         type=float, default=0.03)
    ap.add_argument('--delta-rate', type=float, default=0.05)
    ap.add_argument('--delta-init', type=float, default=5.0)
    ap.add_argument('--T-init',     type=float, default=0.3)
    ap.add_argument('--grad',       choices=['iwae', 'equal'], default='iwae',
                    help="iwae: gradient of L_K (default); equal: old behaviour")
    ap.add_argument('--seed',       type=int,   default=42)
    ap.add_argument('--output',     default=None)
    ap.add_argument('--log-every',  type=int,   default=10)
    ap.add_argument('--quiet',      action='store_true')
    args = ap.parse_args()

    if args.n_inv == 0:
        m = re.search(r'nInvobs=(\d+)', args.phy) or re.search(r'nInv=(\d+)', args.phy)
        if m:
            args.n_inv = int(m.group(1))

    names, seqs_int, n_taxa, n_sites = read_phylip(args.phy)
    hc = [i for i, n in enumerate(names) if n == 'healthycell']
    if hc:
        keep = [i for i in range(len(names)) if i not in hc]
        names, seqs_int, n_taxa = [names[i] for i in keep], seqs_int[keep], len(keep)
        print(f'  Removed healthycell → {n_taxa} taxa')

    print(f'\nLoaded: {args.phy}\n  {n_taxa} taxa, {n_sites} variable sites, nInv={args.n_inv}')

    results = train_vipr(
        seqs_int, args.n_inv, n_taxa, n_sites,
        n_steps=args.n_steps, K=args.K, lr=args.lr, seed=args.seed,
        delta_rate=args.delta_rate, delta_init=args.delta_init, T_init=args.T_init,
        verbose=not args.quiet, log_every=args.log_every, grad_mode=args.grad)

    import csv, json
    stem = args.output.replace('.csv', '') if args.output else Path(args.phy).stem

    with open(f'{stem}_vipr_trace.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'elbo', 'delta_mean', 'T_mean', 'ess'])
        for i, row in enumerate(zip(results['elbo_trace'], results['delta_trace'],
                                    results['T_trace'], results['ess_trace']), 1):
            w.writerow([i, *row])

    summary = {k: (list(v) if isinstance(v, tuple) else v) for k, v in results.items()
               if k in ('delta_mean', 'delta_ci95', 'delta_hpd95', 'T_mean', 'T_ci95',
                        'T_hpd95', 'deltaT_mean')}
    summary.update({'phy': args.phy, 'n_inv': args.n_inv, 'n_steps': args.n_steps,
                    'K': args.K, 'lr': args.lr, 'grad': args.grad,
                    'final_elbo': float(results['elbo_trace'][-1]),
                    'wall_time_s': results['elapsed']})
    with open(f'{stem}_vipr_posterior.json', 'w') as f:
        json.dump(summary, f, indent=2)

    rng_out = np.random.default_rng(0)
    p = results['params']
    delta_s = np.exp(rng_out.normal(float(p['mu_delta'].numpy()),
                                    float(np.exp(p['log_sig_delta'].numpy())), 10_000))
    T_s     = np.exp(rng_out.normal(float(p['mu_T'].numpy()),
                                    float(np.exp(p['log_sig_T'].numpy())), 10_000))
    with open(f'{stem}_vipr_samples.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['delta', 'T_origin', 'deltaT'])
        for d_, T_ in zip(delta_s, T_s):
            w.writerow([d_, T_, d_ * T_])
    print(f'Saved: {stem}_vipr_trace.csv, {stem}_vipr_posterior.json, {stem}_vipr_samples.csv')


if __name__ == '__main__':
    main()
