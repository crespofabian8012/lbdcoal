"""
smc_fast.py — Vectorized inner SMC for LBD coalescent
======================================================

Key speedups over a per-pair Python implementation:

1. **One P-matrix per lineage** (not per pair):
   n_active=18 → 18 P-matrices instead of C(18,2)×2 = 306.

2. **Vectorized propagation**: np.matmul((n_active, 16, 16), (n_active, 16, n_sites))
   → (n_active, 16, n_sites) in one BLAS call.

3. **Vectorized pair products**: propagated[ii] × propagated[jj]
   where ii, jj = np.triu_indices(n_active, k=1) gives all C(n,2) pairs
   with numpy broadcasting — zero Python pair-loop.


Expected wall-clock per inner SMC call:
  Pure Python (old):  ~30-60 s  (300 particles, 595 sites)
  NumPy vectorized:   ~0.5-2 s  (this file)
"""

# -----------------------------------------------------------------------------
# FIXES (v2)
#  1. gtjc16_pmatrix_batch: exact GTJC16 matrix (shared with felsenstein_pll);
#     the previous closed form was not a stochastic matrix.
#  2. fels_all_pairs_vectorized: PriorPost weight of each candidate pair is the
#     forest likelihood RATIO  log L(merged) - log L(i) - log L(j)  (variable
#     sites and the n_inv constant-AA sites). Previously the full subtree
#     likelihood was used, re-counting every earlier merge and biasing both the
#     pair choice and logZ.
#  3. Heights are in model time: theta is applied once, inside the P-matrix.
#     (Previously h = t*theta and P(h, theta) applied theta twice.)
#  4. run_inner_smc_fast: the marginal-likelihood estimate uses the normalised
#     particle weights carried since the last resampling,
#       log Z += log sum_i W_{t-1}^i w_t^i ,
#     and includes the tip likelihoods, so it estimates log p(data | Delta, T).
# -----------------------------------------------------------------------------
import numpy as np
import copy as _copy
from lbdcoal.coalescent.lbd import sample_next_coal_time, Fmodel
from lbdcoal.likelihood.gt16 import gtjc16_entries, _C_MASK as _PLL_C_MASK


# ─── C-entry table (same as felsenstein_pll.py) ───────────────────────────────
_C_ENTRIES = [
    [4,5,6,10,11,12],  # AA
    [4,7,8,10,13,14],  # CC
    [5,7,9,11,13,15],  # GG
    [6,8,9,12,14,15],  # TT
    [0,1,5,6,13,14],   # AC
    [0,2,4,6,7,15],    # AG
    [0,3,4,5,8,9],     # AT
    [1,2,5,8,10,15],   # CG
    [1,3,6,7,9,10],    # CT
    [2,3,6,8,11,13],   # GT
    [0,1,7,8,11,12],   # CA
    [0,2,9,10,12,13],  # GA
    [0,3,10,11,14,15], # TA
    [1,2,4,9,11,14],   # GC
    [1,3,4,12,13,15],  # TC
    [2,3,5,7,12,14],   # TG
]

# Pre-build the c-entry mask (16, 16) once at module load
_C_MASK = np.zeros((16, 16), dtype=bool)
for _i, _cols in enumerate(_C_ENTRIES):
    for _j in _cols:
        _C_MASK[_i, _j] = True

# Diagonal mask
_DIAG_IDX = np.arange(16)

def gtjc16_pmatrix_batch(blens: np.ndarray, theta: float) -> np.ndarray:
    """
    Exact GTJC16 P-matrices for a batch of branch lengths.

    Parameters
    ----------
    blens : (n,) array of non-negative branch lengths in MODEL time
    theta : genotype mutation rate per site per unit model time
            (convention set by felsenstein_pll.ALLELE_RATE_FRACTION)

    Returns
    -------
    P : (n, 16, 16) array; every row sums to one.
    """
    blens = np.atleast_1d(np.asarray(blens, dtype=np.float64))
    d, c, b = gtjc16_entries(blens * theta)               # each (n,)
    n = len(blens)
    P = np.broadcast_to(b[:, None, None], (n, 16, 16)).copy()
    P[:, _C_MASK] = c[:, None]
    P[:, _DIAG_IDX, _DIAG_IDX] = d[:, None]
    return P

def _log_root(clv):
    """log sum_s (1/16) clv[s, ...] for rescaled CLVs (no scales)."""
    return np.log(np.maximum(clv.mean(axis=0), 1e-300))


def fels_all_pairs_vectorized(
        clvs: list,          # list of n_active (16, n_sites) rescaled CLVs
        heights: list,       # list of n_active heights (model time)
        log_scales: list,    # list of n_active (n_sites,) arrays (cancel in ratios)
        const_clvs: list,    # list of n_active (16,) arrays
        const_scales: list,  # list of n_active floats (cancel in ratios)
        h_new: float,        # proposed merge height (model time)
        theta: float,
        n_inv: int,
        site_weights: np.ndarray,
):
    """
    PriorPost weights for ALL C(n,2) candidate pairs in one pass.

    For pair (i, j) merging at h_new the weight is the forest likelihood ratio
        log L(i+j) - log L(i) - log L(j)
          = sum_sites w_s [ log sum_x (1/16)(P_i c_i)(P_j c_j) - log sum_x c_i/16
                                                              - log sum_x c_j/16 ]
          + n_inv * (same quantity for one constant-AA site).
    The accumulated per-lineage log-scales cancel exactly.

    Returns
    -------
    log_w : (n_pairs,) log-likelihood ratios;  ii, jj : (n_pairs,) pair indices
    """
    na = len(clvs)

    # 1. One P-matrix per lineage
    blens = np.array([max(h_new - heights[k], 0.0) for k in range(na)])
    P_all = gtjc16_pmatrix_batch(blens, theta)            # (na, 16, 16)

    # 2. Propagate all CLVs at once
    clvs_stack = np.stack(clvs)                           # (na, 16, n_sites)
    propagated = np.matmul(P_all, clvs_stack)             # (na, 16, n_sites)
    root_old   = _log_root(np.moveaxis(clvs_stack, 1, 0)) # (na, n_sites)

    # 3. All pair products
    ii, jj = np.triu_indices(na, k=1)
    merged_all = propagated[ii] * propagated[jj]          # (n_pairs, 16, n_sites)
    root_new = np.log(np.maximum(merged_all.mean(axis=1), 1e-300))  # (n_pairs, n_sites)

    # 4. Ratio, weighted over sites
    ratio = root_new - root_old[ii] - root_old[jj]
    log_w = (ratio * site_weights).sum(axis=1)

    # 5. n_inv constant-AA sites (augmented / STAM-equivalent correction)
    if n_inv > 0:
        cc_stack   = np.stack(const_clvs)                 # (na, 16)
        const_prop = np.einsum('pij,pj->pi', P_all, cc_stack)
        const_new  = np.log(np.maximum((const_prop[ii] * const_prop[jj]).mean(axis=1), 1e-300))
        const_old  = np.log(np.maximum(cc_stack.mean(axis=1), 1e-300))
        log_w = log_w + n_inv * (const_new - const_old[ii] - const_old[jj])

    return log_w, ii, jj


def _logsumexp(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))

def run_inner_smc_fast(
        sequences: np.ndarray,
        site_weights: np.ndarray,
        delta: float,
        T_origin: float,
        theta: float = 1.0,
        K: float = 0.8,
        n_particles: int = 100,
        n_inv: int = 0,
        rng=None,
        ess_threshold: float = 0.5) -> float:
    """
    Vectorised PriorPost inner SMC for the LBD coalescent.

    Each step: draw the next coalescent time from the LBD prior, choose a pair
    with probability proportional to its likelihood ratio, and give the
    particle the incremental weight (1/C(n,2)) * sum_pairs ratio.

    Returns
    -------
    log_z : float, log of an unbiased estimate of p(data | Delta, T, theta),
            including the n_inv constant-AA sites when n_inv > 0.
    """
    if rng is None:
        rng = np.random.default_rng()

    from lbdcoal.likelihood.gt16 import IncrementalFelsenstein

    n_tips, _ = sequences.shape
    n_steps   = n_tips - 1

    particles = []
    for _ in range(n_particles):
        fels = IncrementalFelsenstein(sequences)
        fels.n_tips = n_tips
        particles.append({'fels': fels, 'current_t': 0.0})
    log_w = np.zeros(n_particles)          # log weights since last resampling

    # Likelihood of the initial forest (all tips separate): constant in the
    # parameters but needed for an absolute log p(data).
    f0 = particles[0]['fels']
    log_z = f0.log_forest_likelihood(site_weights)
    if n_inv > 0:
        log_z += n_inv * f0.log_const_forest_likelihood()

    for _ in range(n_steps):
        lw_step = np.empty(n_particles)

        for pi, p in enumerate(particles):
            fels = p['fels']
            na   = fels.n_active

            # Next coalescent time from the LBD prior (model time)
            t_new = sample_next_coal_time(p['current_t'], T_origin, delta, K, na, rng)

            log_w_pairs, ii, jj = fels_all_pairs_vectorized(
                fels.clvs, fels.heights, fels.log_scales,
                fels.const_clvs, fels.const_scales,
                t_new, theta, n_inv, site_weights)

            # PriorPost: incremental weight and pair choice
            lse = _logsumexp(log_w_pairs)
            lw_step[pi] = lse - np.log(len(log_w_pairs))
            probs = np.exp(log_w_pairs - lse)
            probs /= probs.sum()
            ch = rng.choice(len(probs), p=probs)

            fels.merge(int(ii[ch]), int(jj[ch]), t_new, theta)
            p['current_t'] = t_new

        # Marginal-likelihood increment with the normalised previous weights
        log_W_prev = log_w - _logsumexp(log_w)
        log_z += _logsumexp(log_W_prev + lw_step)
        log_w += lw_step

        # Resample when ESS < ess_threshold * N
        W = np.exp(log_w - _logsumexp(log_w))
        ess = 1.0 / np.sum(W ** 2)
        if ess < n_particles * ess_threshold:
            cumw = np.cumsum(W)
            idx  = np.searchsorted(cumw, (rng.uniform() + np.arange(n_particles)) / n_particles)
            idx  = np.clip(idx, 0, n_particles - 1)
            particles = [_copy.deepcopy(particles[i]) for i in idx]
            log_w = np.zeros(n_particles)

    return float(log_z)
