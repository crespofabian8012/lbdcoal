"""
felsenstein_tf.py — TensorFlow GT16 Felsenstein likelihood + LBD coalescent density
=====================================================================================

Metal GPU-accelerated building blocks for vipr_tf.py.
All heavy ops (matmul, exp, log) are TF ops → Metal XLA on Mac M-series.

GT16/GTJC16 state ordering (rows 0-15):
  0:AA  1:CC  2:GG  3:TT
  4:AC  5:AG  6:AT  7:CG  8:CT  9:GT
  10:CA 11:GA 12:TA 13:GC 14:TC 15:TG

IUPAC tip encodings:
  A→state0, C→state1, G→state2, T→state3
  M(AC/CA)→states4,10  R(AG/GA)→5,11  W(AT/TA)→6,12
  S(CG/GC)→7,13  Y(CT/TC)→8,14  K(GT/TG)→9,15  N→all16

Usage:
  from lbdcoal.likelihood.felsenstein_tf import gtjc16_pmat_tf, felsenstein_log_lik_tf
  from lbdcoal.likelihood.felsenstein_tf import lbd_Lambda_tf, lbd_lambda_rate_tf, lbd_coal_log_density_tf
"""

# -----------------------------------------------------------------------------
# FIX (v2): gtjc16_pmat_tf now returns the exact GTJC16 matrix (product of two
# independent Jukes-Cantor alleles, rows sum to one). The previous version used
# an invalid closed form with diagonal e^{-4t/3}(e^{-2t/3}+1)^2/16 (itself
# different from the SMC^2/Stan code) followed by row renormalisation.
# Rate convention: theta = genotype changes per site per unit model time; each
# allele mutates at rate ALLELE_RATE_FRACTION * theta (0.5 by default, as in
# felsenstein_pll.py and the simulator).
# -----------------------------------------------------------------------------
import math
import numpy as np

ALLELE_RATE_FRACTION = 0.5

os_import = None
try:
    import os as os_import
    os_import.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
except Exception:
    pass

try:
    import tensorflow as tf
except ImportError:
    raise ImportError(
        "TensorFlow not found.\n"
        "  Mac M-series: pip install tensorflow tensorflow-metal\n"
        "  CPU only:     pip install tensorflow"
    )

# Use float64 throughout for numerical precision
_FT = tf.float64
_F64 = lambda x: tf.cast(x, _FT)

# ── GTJC16 static constants ──────────────────────────────────────────────────

# c-entry column lists per row (which off-diagonal cols get value 'c')
_C_COLS = [
    [4, 5, 6,10,11,12],  # row  0: AA
    [4, 7, 8,10,13,14],  # row  1: CC
    [5, 7, 9,11,13,15],  # row  2: GG
    [6, 8, 9,12,14,15],  # row  3: TT
    [0, 1, 5, 6,13,14],  # row  4: AC
    [0, 2, 4, 6, 7,15],  # row  5: AG
    [0, 3, 4, 5, 8, 9],  # row  6: AT
    [1, 2, 5, 8,10,15],  # row  7: CG
    [1, 3, 6, 7, 9,10],  # row  8: CT
    [2, 3, 6, 8,11,13],  # row  9: GT
    [0, 1, 7, 8,11,12],  # row 10: CA
    [0, 2, 9,10,12,13],  # row 11: GA
    [0, 3,10,11,14,15],  # row 12: TA
    [1, 2, 4, 9,11,14],  # row 13: GC
    [1, 3, 4,12,13,15],  # row 14: TC
    [2, 3, 5, 7,12,14],  # row 15: TG
]

# (96, 2) indices for all c-entries
_C_IDX_NP = np.array([[i, j] for i, cols in enumerate(_C_COLS) for j in cols],
                      dtype=np.int32)
_C_IDX = tf.constant(_C_IDX_NP, dtype=tf.int32)  # (96, 2)

# (16, 2) diagonal indices
_DIAG_IDX = tf.constant([[i, i] for i in range(16)], dtype=tf.int32)

# IUPAC int code → 16-state tip CLV  (11 entries: 0=N, 1=A, ..., 10=K)
_TIP_CLV_NP = np.zeros((11, 16), dtype=np.float64)
_TIP_CLV_NP[0]          = 1.0   # N / gap: all states
_TIP_CLV_NP[1,  0]      = 1.0   # A  → AA (0)
_TIP_CLV_NP[2,  1]      = 1.0   # C  → CC (1)
_TIP_CLV_NP[3,  2]      = 1.0   # G  → GG (2)
_TIP_CLV_NP[4,  3]      = 1.0   # T  → TT (3)
_TIP_CLV_NP[5,  [4,10]] = 1.0   # M  → AC(4), CA(10)
_TIP_CLV_NP[6,  [5,11]] = 1.0   # R  → AG(5), GA(11)
_TIP_CLV_NP[7,  [6,12]] = 1.0   # W  → AT(6), TA(12)
_TIP_CLV_NP[8,  [7,13]] = 1.0   # S  → CG(7), GC(13)
_TIP_CLV_NP[9,  [8,14]] = 1.0   # Y  → CT(8), TC(14)
_TIP_CLV_NP[10, [9,15]] = 1.0   # K  → GT(9), TG(15)
_TIP_CLV_TF = tf.constant(_TIP_CLV_NP, dtype=_FT)  # (11, 16)

# Constant-site CLV: all taxa have state 0 (AA) — single site, shape (16, 1)
_CONST_CLV_ROW = np.zeros((16, 1), dtype=np.float64)
_CONST_CLV_ROW[0, 0] = 1.0
_CONST_CLV_ROW_TF = tf.constant(_CONST_CLV_ROW, dtype=_FT)  # (16, 1)

# ── GTJC16 P-matrix ──────────────────────────────────────────────────────────

def gtjc16_pmat_tf(blen, theta=1.0):
    """
    Exact (16, 16) GTJC16 transition matrix for one branch (model time blen).

      eps = exp(-4/3 * ALLELE_RATE_FRACTION * theta * blen)
      d = (1 + 3 eps)^2 / 16       same genotype
      c = (1 + 3 eps)(1 - eps)/16  one allele changed (6 per row)
      b = (1 - eps)^2 / 16         both alleles changed (9 per row)
    d + 6c + 9b = 1, so no renormalisation is needed. Differentiable in blen.
    """
    t   = tf.maximum(_F64(blen) * _F64(theta), _F64(0.0))
    eps = tf.exp(_F64(-4.0 * ALLELE_RATE_FRACTION / 3.0) * t)
    one = _F64(1.0)
    d   = (one + _F64(3.0) * eps) ** 2 / _F64(16.0)
    c   = (one + _F64(3.0) * eps) * (one - eps) / _F64(16.0)
    b   = (one - eps) ** 2 / _F64(16.0)

    P = tf.fill([16, 16], b)
    P = tf.tensor_scatter_nd_update(P, _C_IDX, tf.fill([96], c))
    P = tf.tensor_scatter_nd_update(P, _DIAG_IDX, tf.fill([16], d))
    return P

# ── Felsenstein log-likelihood ────────────────────────────────────────────────

def felsenstein_log_lik_tf(t_pairs, tip_clvs_tf, const_clv_tf,
                            merges, theta=1.0, n_inv=0):
    """
    Felsenstein pruning log-likelihood for a fixed topology.

    Parameters
    ----------
    t_pairs       : (n_pairs,) float64 TF tensor — pairwise coalescent times
    tip_clvs_tf   : (n_taxa, 16, n_sites) float64 TF tensor
    const_clv_tf  : (n_taxa, 16, 1)       float64 TF tensor (constant AA site)
    merges        : list of (left_node, right_node, pair_k) — topology from SLC
    theta         : float, mutation rate scaling
    n_inv         : int, number of constant sites for ASC correction

    Returns
    -------
    log_lik : scalar float64 TF tensor  (differentiable w.r.t. t_pairs)
    """
    n_taxa  = tip_clvs_tf.shape[0]
    n_sites = tip_clvs_tf.shape[2]

    # Lists of (CLV, log_scale, height) per node — Python lists, TF tensors
    clvs       = [tip_clvs_tf[i] for i in range(n_taxa)]       # (16, n_sites)
    log_scales = [tf.zeros(n_sites, dtype=_FT) for _ in range(n_taxa)]
    heights    = [tf.zeros((), dtype=_FT)      for _ in range(n_taxa)]

    for left_nd, right_nd, pk in merges:
        t_m  = t_pairs[pk]
        b_l  = tf.maximum(t_m - heights[left_nd],  _F64(1e-15))
        b_r  = tf.maximum(t_m - heights[right_nd], _F64(1e-15))
        PL   = gtjc16_pmat_tf(b_l, theta)          # (16, 16)
        PR   = gtjc16_pmat_tf(b_r, theta)
        new_cv = tf.linalg.matmul(PL, clvs[left_nd]) * tf.linalg.matmul(PR, clvs[right_nd])
        mx   = tf.reduce_max(new_cv, axis=0)       # (n_sites,)
        ls   = (log_scales[left_nd] + log_scales[right_nd]
                + tf.math.log(tf.maximum(mx, _F64(1e-300))))
        clvs.append(new_cv / tf.maximum(mx[tf.newaxis, :], _F64(1e-300)))
        log_scales.append(ls)
        heights.append(t_m)

    root_clv  = clvs[-1]
    root_ls   = log_scales[-1]
    site_liks = tf.reduce_sum(root_clv, axis=0) / _F64(16.0)   # uniform freqs
    log_lik   = tf.reduce_sum(
        tf.math.log(tf.maximum(site_liks, _F64(1e-300))) + root_ls)

    # ASC correction (augmented / STAM-equivalent): ADD n_inv * log p(constant AA site | tree)
    if n_inv > 0:
        c_clvs  = [const_clv_tf[i] for i in range(n_taxa)]     # (16, 1)
        c_ls    = [tf.zeros(1, dtype=_FT) for _ in range(n_taxa)]
        c_hts   = [tf.zeros((), dtype=_FT) for _ in range(n_taxa)]
        for left_nd, right_nd, pk in merges:
            t_m  = t_pairs[pk]
            b_l  = tf.maximum(t_m - c_hts[left_nd],  _F64(1e-15))
            b_r  = tf.maximum(t_m - c_hts[right_nd], _F64(1e-15))
            PL   = gtjc16_pmat_tf(b_l, theta)
            PR   = gtjc16_pmat_tf(b_r, theta)
            ncv  = tf.linalg.matmul(PL, c_clvs[left_nd]) * tf.linalg.matmul(PR, c_clvs[right_nd])
            mx   = tf.reduce_max(ncv, axis=0)
            c_ls.append(c_ls[left_nd] + c_ls[right_nd]
                        + tf.math.log(tf.maximum(mx, _F64(1e-300))))
            c_clvs.append(ncv / tf.maximum(mx[tf.newaxis, :], _F64(1e-300)))
            c_hts.append(t_m)
        root_cv_c  = c_clvs[-1]                    # (16, 1)
        root_ls_c  = c_ls[-1]                       # (1,)
        log_p_const = (tf.math.log(tf.maximum(
                            tf.reduce_sum(root_cv_c) / _F64(16.0), _F64(1e-300)))
                       + root_ls_c[0])
        # ADD n_inv * log_p_const: include n_inv constant AA sites in total log-likelihood
        # (matches pmcmc_jax.py which gives T ≈ 0.091, close to true T=0.098).
        # Subtracting would penalise parameters that explain constant sites,
        # biasing toward large T.
        log_lik = log_lik + _F64(n_inv) * log_p_const

    return log_lik

def build_tip_clvs_tf(seqs_int):
    """
    (n_taxa, n_sites) int32 numpy array → (n_taxa, 16, n_sites) float64 TF tensor.
    seqs_int values are IUPAC integer codes 0-10.
    """
    # Metal GPU does not support float64 gather → index via numpy then convert
    # (no GPU transfer needed; on M-series the result will be visible to Metal)
    clvs_np = _TIP_CLV_NP[seqs_int]                  # (n_taxa, n_sites, 16)
    return tf.constant(np.transpose(clvs_np, [0, 2, 1]), dtype=_FT)  # (n_taxa, 16, n_sites)

def build_const_clv_tf(n_taxa):
    """(n_taxa, 16, 1) float64 TF tensor — constant AA site CLV for all taxa."""
    return tf.tile(_CONST_CLV_ROW_TF[tf.newaxis, :, :], [n_taxa, 1, 1])

# ── LBD coalescent functions ──────────────────────────────────────────────────

def lbd_Lambda_tf(t, T, delta, K=0.8):
    """
    Cumulative LBD coalescent intensity Λ(t).
    All arguments: scalar float64 tensors.
    """
    K_   = _F64(K)
    dT   = tf.minimum(delta * T, _F64(700.0))
    dt   = tf.minimum(delta * t, _F64(700.0))
    c_   = tf.exp(-dT)
    d_   = _F64(1.0) - c_
    a    = (K_ / delta) * d_ - c_
    b_   = _F64(1.0) - (K_ / delta) * d_
    num  = a * tf.exp(dt) + b_
    gap  = tf.minimum(delta * (T - t), _F64(700.0))
    den  = _F64(1.0) - tf.exp(-gap)
    return (_F64(2.0) / K_) * tf.math.log(
        tf.maximum(num, _F64(1e-300)) / tf.maximum(den, _F64(1e-300)))

def lbd_lambda_rate_tf(t, T, delta, K=0.8):
    """
    Instantaneous LBD coalescent rate λ(t) = dΛ/dt (analytic derivative).
    Avoids nested GradientTape — formula derived from lbd_Lambda_tf.
    """
    K_   = _F64(K)
    dT   = tf.minimum(delta * T, _F64(700.0))
    dt   = tf.minimum(delta * t, _F64(700.0))
    c_   = tf.exp(-dT)
    d_   = _F64(1.0) - c_
    a    = (K_ / delta) * d_ - c_
    b_   = _F64(1.0) - (K_ / delta) * d_
    num  = a * tf.exp(dt) + b_
    gap  = tf.minimum(delta * (T - t), _F64(700.0))
    den  = _F64(1.0) - tf.exp(-gap)
    exp_neg_gap = tf.exp(-gap)
    # lambda(t) = (2*delta/K) * [a*exp(dt)/num + exp(-gap)/den]
    return (_F64(2.0) * delta / K_) * (
        a * tf.exp(dt) / tf.maximum(num, _F64(1e-300))
        + exp_neg_gap / tf.maximum(den, _F64(1e-300)))

def lbd_coal_log_density_tf(merges, t_pairs, delta, T_origin, K_lbd=0.8):
    """
    Log density of coalescent history under LBD model.

    For N-1 events at merge times (ascending, most recent first):
      log p = Σ_n [ log C(k_n,2) + log λ(t_n) − C(k_n,2)*(Λ(t_n)−Λ(t_{n-1})) ]
    where k_n = N − n + 1 lineages just before coalescence at step n.

    Parameters
    ----------
    merges   : list of (left_node, right_node, pair_k) — topology from SLC
    t_pairs  : (n_pairs,) float64 TF tensor
    delta    : scalar float64 TF tensor
    T_origin : scalar float64 TF tensor
    """
    n_taxa  = len(merges) + 1
    log_p   = _F64(0.0)
    t_prev  = _F64(0.0)

    for step, (_, _, pk) in enumerate(merges):
        k    = n_taxa - step                          # lineages before this event
        rate = _F64(float(k * (k - 1) / 2))
        t_n  = t_pairs[pk]

        lam_n  = lbd_lambda_rate_tf(t_n, T_origin, delta, K_lbd)
        Lam_n  = lbd_Lambda_tf(t_n,    T_origin, delta, K_lbd)
        Lam_p  = lbd_Lambda_tf(t_prev, T_origin, delta, K_lbd)

        log_p  = (log_p
                  + tf.math.log(rate)
                  + tf.math.log(tf.maximum(lam_n, _F64(1e-300)))
                  - rate * tf.maximum(Lam_n - Lam_p, _F64(0.0)))
        t_prev = t_n

    return log_p

# ── Normal distribution helpers ───────────────────────────────────────────────

_SQ2   = tf.constant(math.sqrt(2.0), dtype=_FT)
_LOG2  = tf.constant(math.log(2.0),  dtype=_FT)
_LN2PI = tf.constant(math.log(2.0 * math.pi), dtype=_FT)

def _log_norm_pdf_tf(z):
    """log φ(z) — log PDF of standard normal at z."""
    z = tf.cast(z, _FT)
    return -_F64(0.5) * (z**2 + _LN2PI)

def _log_norm_cdf_tf(z):
    """log Φ(z) — log CDF of standard normal at z (numerically stable for |z|<8)."""
    z = tf.cast(z, _FT)
    return tf.math.log(
        tf.maximum(_F64(0.5) + _F64(0.5) * tf.math.erf(z / _SQ2), _F64(1e-300)))

def _log_norm_sf_tf(z):
    """log(1 − Φ(z)) = log Φ(−z) — log survival function of standard normal."""
    return _log_norm_cdf_tf(-z)
