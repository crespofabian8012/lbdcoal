"""
felsenstein_pll.py
==================
Exact GTJC16 transition matrix and incremental GT16 Felsenstein likelihood
(pure NumPy) used by the inner SMC of SMC^2.
"""

import numpy as np
from pathlib import Path

# -----------------------------------------------------------------------------
# FIXES (v2)
#  1. gtjc16_pmatrix: exact GTJC16 transition matrix (product of two
#     independent Jukes-Cantor alleles). The previous closed form
#     (d = e^{-4t/3}(e^{-2t/3}+3)^2/16, ...) did not define a stochastic matrix
#     (rows summed to 0.70 at t = 1 and 0.375 as t -> inf) and was "fixed" by
#     row renormalisation, giving a different, incorrect model.
#  2. Rate convention: theta = expected GENOTYPE changes per site per unit model
#     time (each allele mutates at rate theta/2), the convention of the
#     simulator and of RAxML-NG/CellPhy and BEAST2 branch lengths.
#     Set ALLELE_RATE_FRACTION = 1.0 for the alternative convention in which
#     each allele mutates at rate theta (genotype rate 2 theta).
#  3. log_lik_ratio_pair / const_lik_ratio_pair / merge now return the
#     incremental log-likelihood RATIO  log L(merged) - log L(left) - log L(right)
#     of the forest (uniform root distribution on every subtree), which is the
#     correct PriorPost weight. Previously they returned log L(merged subtree),
#     re-counting the likelihood of every earlier merge.
#  4. full_log_likelihood fixed (it unpacked merge() incorrectly).
#  5. SMCParticle: heights are kept in model time (theta is applied once, in the
#     P-matrix), and the PriorPost weight increment is
#     log( (1/C(n,2)) sum_pairs ratio ), not the ratio of the chosen pair.
# -----------------------------------------------------------------------------

ALLELE_RATE_FRACTION = 0.5   # per-allele rate = ALLELE_RATE_FRACTION * theta

# One-allele neighbours ("c-entries") of each of the 16 ordered genotypes
# AA CC GG TT AC AG AT CG CT GT CA GA TA GC TC TG
_C_ENTRIES = [
    [4, 5, 6, 10, 11, 12],  # AA
    [4, 7, 8, 10, 13, 14],  # CC
    [5, 7, 9, 11, 13, 15],  # GG
    [6, 8, 9, 12, 14, 15],  # TT
    [0, 1, 5, 6, 13, 14],   # AC
    [0, 2, 4, 6, 7, 15],    # AG
    [0, 3, 4, 5, 8, 9],     # AT
    [1, 2, 5, 8, 10, 15],   # CG
    [1, 3, 6, 7, 9, 10],    # CT
    [2, 3, 6, 8, 11, 13],   # GT
    [0, 1, 7, 8, 11, 12],   # CA
    [0, 2, 9, 10, 12, 13],  # GA
    [0, 3, 10, 11, 14, 15], # TA
    [1, 2, 4, 9, 11, 14],   # GC
    [1, 3, 4, 12, 13, 15],  # TC
    [2, 3, 5, 7, 12, 14],   # TG
]
_C_MASK = np.zeros((16, 16), dtype=bool)
for _i, _cols in enumerate(_C_ENTRIES):
    _C_MASK[_i, _cols] = True
_DIAG = np.eye(16, dtype=bool)


def gtjc16_entries(t_scaled):
    """Exact GTJC16 entries (d, c, b) for t_scaled = theta * model time.

    Each allele follows Jukes-Cantor with total rate ALLELE_RATE_FRACTION*theta:
      P_same = (1 + 3 eps)/4, P_diff = (1 - eps)/4, eps = exp(-4/3 * a * t)
    and the genotype matrix is their product:
      d = P_same^2 (same genotype), c = P_same*P_diff (one allele changed),
      b = P_diff^2 (both alleles changed);  d + 6c + 9b = 1 exactly.
    Works on scalars and numpy arrays.
    """
    t = np.maximum(np.asarray(t_scaled, dtype=np.float64), 0.0)
    eps = np.exp(-4.0 * ALLELE_RATE_FRACTION * t / 3.0)
    d = (1.0 + 3.0 * eps) ** 2 / 16.0
    c = (1.0 + 3.0 * eps) * (1.0 - eps) / 16.0
    b = (1.0 - eps) ** 2 / 16.0
    return d, c, b

# ── Incremental GT16 Felsenstein (pure NumPy, no libpll) ──────────────────────
# Used when libpll is unavailable or for prototyping.

def gtjc16_pmatrix(branch_length: float, theta: float) -> np.ndarray:
    """
    Exact GTJC16 transition probability matrix for a branch of model-time length
    branch_length and genotype mutation rate theta (see gtjc16_entries).

    States (0-indexed): AA=0, CC=1, GG=2, TT=3, AC=4, AG=5, AT=6,
                        CG=7, CT=8, GT=9, CA=10, GA=11, TA=12, GC=13, TC=14, TG=15
    Rows are the parent state, columns the child state; P is symmetric and
    every row sums to one, so no renormalisation is needed.
    """
    d, c, b = gtjc16_entries(branch_length * theta)
    P = np.full((16, 16), float(b), dtype=np.float64)
    P[_C_MASK] = float(c)
    P[_DIAG] = float(d)
    return P


def _log_root_per_site(clv: np.ndarray) -> np.ndarray:
    """log of sum_s (1/16) clv[s, :] for a rescaled CLV (scales excluded)."""
    return np.log(np.maximum(clv.mean(axis=0), 1e-300))

class IncrementalFelsenstein:
    """
    Incremental Felsenstein computation for SMC.

    Maintains partial conditional likelihood vectors (CLVs) for each
    active lineage. When two lineages merge, only the new internal node's
    CLV is computed — no full tree traversal needed.

    This mirrors the C++ PartialTreeNode CLV management in state.cpp.
    """

    def __init__(self, tip_sequences: np.ndarray, seq_error: float = 0.0,
                 ado_rate: float = 0.0):
        """
        Parameters
        ----------
        tip_sequences : int array (n_tips, n_sites), values 0-10 (IUPAC codes)
        seq_error     : sequencing error rate
        ado_rate      : allelic dropout rate
        """
        self.n_tips, self.n_sites = tip_sequences.shape
        self.n_states = 16
        self.seq_error = seq_error
        self.ado_rate  = ado_rate

        # Compute tip CLVs from IUPAC codes
        self.tip_clvs = self._compute_tip_clvs(tip_sequences)

        # Active CLVs: initially all tips (index 0..n_tips-1)
        self.clvs      = list(self.tip_clvs)                     # (n_states, n_sites) each
        self.heights   = [0.0] * self.n_tips                     # height of each active lineage
        # Per-lineage accumulated log-scale: one (n_sites,) vector per active lineage.
        # Tracks the cumulative log of rescaling factors applied to each lineage's CLV.
        # MUST be updated on every merge — this is the key to numerically stable SMC.
        self.log_scales = [np.zeros(self.n_sites) for _ in range(self.n_tips)]
        self.n_active  = self.n_tips

        # Constant-site CLV: tracks P(all_tips=AA | partial_tree) for ASC correction.
        # Initialized to AA state = [1, 0, ..., 0] for each tip.
        # Updated at every merge, same as variable-site CLVs.
        aa_clv = np.zeros(self.n_states, dtype=np.float64)
        aa_clv[0] = 1.0   # state AA = index 0 in GT16
        self.const_clvs   = [aa_clv.copy() for _ in range(self.n_tips)]  # (n_states,) each
        self.const_scales = [0.0] * self.n_tips  # per-lineage scalar log-scale

    def _compute_tip_clvs(self, sequences: np.ndarray) -> list:
        """Compute tip CLVs from IUPAC genotype codes (0-10)."""
        # IUPAC → GT16 partial likelihood mapping
        # 0=missing, 1=A, 2=C, 3=G, 4=T, 5=M(AC), 6=R(AG), 7=W(AT),
        # 8=S(CG), 9=Y(CT), 10=K(GT)
        # GT16 states: 1=AA,2=CC,3=GG,4=TT,5=AC,6=AG,7=AT,8=CG,9=CT,
        #              10=GT,11=CA,12=GA,13=TA,14=GC,15=TC,16=TG
        iupac_to_gt16 = {
            0:  np.ones(16),          # missing: all equal
            1:  [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],  # A → AA
            2:  [0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],  # C → CC
            3:  [0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0],  # G → GG
            4:  [0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0],  # T → TT
            5:  [0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0],  # M=AC → AC+CA
            6:  [0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0],  # R=AG → AG+GA
            7:  [0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0],  # W=AT → AT+TA
            8:  [0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0],  # S=CG → CG+GC
            9:  [0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0],  # Y=CT → CT+TC
            10: [0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1],  # K=GT → GT+TG
        }
        clvs = []
        for tip_seq in sequences:
            clv = np.zeros((self.n_states, self.n_sites), dtype=np.float64)
            for s, code in enumerate(tip_seq):
                partial = np.array(iupac_to_gt16.get(int(code), np.ones(16)))
                partial = partial * (1 - self.seq_error) + self.seq_error/16
                clv[:, s] = partial
            clvs.append(clv)  # shape (16, n_sites)
        return clvs

    def merge(self, idx_left: int, idx_right: int, height: float,
              theta: float) -> tuple:
        """
        Merge two active lineages at the given height.
        Updates CLVs and accumulated log-scales in place.
        Returns (idx_left, log_lik_contribution).
        """
        assert idx_left < idx_right, "Call with idx_left < idx_right"

        clv_L  = self.clvs[idx_left]
        clv_R  = self.clvs[idx_right]
        h_L    = self.heights[idx_left]
        h_R    = self.heights[idx_right]
        ls_L   = self.log_scales[idx_left]   # (n_sites,) accumulated log-scale
        ls_R   = self.log_scales[idx_right]  # (n_sites,) accumulated log-scale

        P_L = gtjc16_pmatrix(height - h_L, theta)
        P_R = gtjc16_pmatrix(height - h_R, theta)

        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            new_clv = (P_L @ clv_L) * (P_R @ clv_R)   # (16, n_sites)

        # Replace any Inf/NaN (from numerical edge cases) with 0 before rescaling.
        # np.maximum(NaN, x) = NaN in NumPy, so we must clean first.
        new_clv = np.nan_to_num(new_clv, nan=0.0, posinf=0.0, neginf=0.0)

        # Per-site rescaling to prevent underflow
        col_max = new_clv.max(axis=0)
        col_max = np.maximum(col_max, 1e-300)   # floor prevents division issues
        new_clv  /= col_max
        log_scale_this = np.log(col_max)

        # Accumulated log-scale for the new merged lineage (CRITICAL for correctness)
        log_scale_new = log_scale_this + ls_L + ls_R   # (n_sites,)

        # Incremental log-likelihood ratio of the forest (scales cancel):
        #   log L(merged) - log L(left) - log L(right),  uniform root on each.
        root_new = np.log(np.maximum(new_clv.mean(axis=0), 1e-300)) + log_scale_this
        log_lik  = float(np.sum(root_new - _log_root_per_site(clv_L)
                                - _log_root_per_site(clv_R)))

        # Update constant-site CLV (for ASC correction)
        const_L = self.const_clvs[idx_left]    # (n_states,)
        const_R = self.const_clvs[idx_right]
        new_const = (P_L @ const_L) * (P_R @ const_R)
        new_const = np.nan_to_num(new_const, nan=0.0, posinf=0.0)
        cm = max(new_const.max(), 1e-300)
        new_const /= cm
        log_const_lik = (np.log(max(new_const.mean(), 1e-300)) + np.log(cm)
                         - np.log(max(const_L.mean(), 1e-300))
                         - np.log(max(const_R.mean(), 1e-300)))

        # Update state — idx_left < idx_right so pop(idx_right) doesn't shift idx_left
        self.clvs[idx_left]        = new_clv
        self.heights[idx_left]     = height
        self.log_scales[idx_left]  = log_scale_new
        self.const_clvs[idx_left]  = new_const
        self.const_scales[idx_left]= float(np.log(cm) +
                                            self.const_scales[idx_left] +
                                            self.const_scales[idx_right])

        self.clvs.pop(idx_right)
        self.heights.pop(idx_right)
        self.log_scales.pop(idx_right)
        self.const_clvs.pop(idx_right)
        self.const_scales.pop(idx_right)
        self.n_active -= 1

        # Returns (index of merged lineage, forest log-lik ratio over all sites
        # (unweighted), log-lik ratio for one constant-AA site).
        return idx_left, log_lik, log_const_lik

    def log_forest_likelihood(self, site_weights=None) -> float:
        """log L of the current forest = sum over active lineages of their root
        log-likelihoods (uniform root distribution), including scales."""
        w = np.ones(self.n_sites) if site_weights is None else site_weights
        return float(sum(np.dot(w, _log_root_per_site(c) + ls)
                         for c, ls in zip(self.clvs, self.log_scales)))

    def log_const_forest_likelihood(self) -> float:
        """log P(one constant-AA site) for the current forest."""
        return float(sum(np.log(max(c.mean(), 1e-300)) + cs
                         for c, cs in zip(self.const_clvs, self.const_scales)))

    def full_log_likelihood(self, theta: float) -> float:
        """
        Log-likelihood of the tree obtained by joining all remaining active
        lineages in a caterpillar above the current heights (debugging only).
        """
        import copy
        f = copy.deepcopy(self)
        h = max(f.heights) + 0.01
        while f.n_active > 1:
            f.merge(0, 1, h, theta)
            h += 0.01
        return f.log_forest_likelihood()

# ── Log-likelihood ratio for a candidate pair at a given height ───────────────

def log_lik_ratio_pair(clv_left: np.ndarray, clv_right: np.ndarray,
                       h_left: float, h_right: float,
                       height: float, theta: float,
                       log_scale_left: np.ndarray,   # accumulated log-scales for left lineage
                       log_scale_right: np.ndarray,  # accumulated log-scales for right lineage
                       site_weights: np.ndarray) -> float:
    """
    Incremental Felsenstein log-likelihood RATIO for merging clv_left and
    clv_right at 'height' (model time):
        log L(merged subtree) - log L(left subtree) - log L(right subtree),
    with a uniform root distribution on every subtree. This is the correct
    PriorPost weight for each candidate pair. The accumulated log-scales cancel
    and are accepted only for backward compatibility.
    """
    P_left  = gtjc16_pmatrix(height - h_left,  theta)
    P_right = gtjc16_pmatrix(height - h_right, theta)
    prop_left  = P_left  @ clv_left   # (16, n_sites)
    prop_right = P_right @ clv_right  # (16, n_sites)
    new_clv    = prop_left * prop_right
    # Clean any Inf/NaN before rescaling (np.maximum(NaN, x) = NaN in NumPy)
    new_clv    = np.nan_to_num(new_clv, nan=0.0, posinf=0.0, neginf=0.0)

    # Per-site scaling
    col_max = new_clv.max(axis=0)
    col_max = np.maximum(col_max, 1e-300)
    new_clv /= col_max
    log_scale = np.log(col_max)

    root_sum = np.maximum(new_clv.mean(axis=0), 1e-300)  # guard NaN/0
    log_lik  = np.dot(site_weights,
                      np.log(root_sum) + log_scale
                      - _log_root_per_site(clv_left)
                      - _log_root_per_site(clv_right))
    return float(log_lik) if np.isfinite(log_lik) else -1e10

def const_lik_ratio_pair(const_clv_left: np.ndarray, const_clv_right: np.ndarray,
                          h_left: float, h_right: float,
                          height: float, theta: float,
                          const_scale_left: float, const_scale_right: float) -> float:
    """
    Incremental log-likelihood RATIO for one constant-AA site when lineages
    L and R merge at 'height' (accumulated scales cancel; kept for API
    compatibility). Used for the n_inv x log P(constant AA) term.
    const_clv_left/right: (n_states,) vectors tracking P(subtree all-AA | root=s)
    const_scale_left/right: accumulated log-scaling scalars
    """
    P_left  = gtjc16_pmatrix(height - h_left,  theta)
    P_right = gtjc16_pmatrix(height - h_right, theta)
    new_c   = (P_left @ const_clv_left) * (P_right @ const_clv_right)
    new_c   = np.nan_to_num(new_c, nan=0.0, posinf=0.0)
    cm = max(new_c.max(), 1e-300)
    new_c /= cm
    root_const = max(new_c.mean(), 1e-300)
    return float(np.log(root_const) + np.log(cm)
                 - np.log(max(np.mean(const_clv_left), 1e-300))
                 - np.log(max(np.mean(const_clv_right), 1e-300)))

# ── SMC Particle ──────────────────────────────────────────────────────────────

class SMCParticle:
    """One SMC particle: a partially built coalescent tree."""

    def __init__(self, tip_sequences: np.ndarray, site_weights: np.ndarray,
                 Delta: float, T_origin: float, theta: float, K: float = 0.8,
                 seq_error: float = 0.0, ado: float = 0.0):
        self.fels      = IncrementalFelsenstein(tip_sequences, seq_error, ado)
        self.site_weights = site_weights
        self.Delta     = Delta
        self.T_origin  = T_origin
        self.theta     = theta
        self.K         = K
        self.log_weight = 0.0
        self.coal_times = []         # accepted coalescent times (model time)
        self.current_model_time = 0.0

    @property
    def n_active(self):
        return self.fels.n_active

    def propose_step(self, rng: np.random.Generator) -> float:
        """
        Propose one coalescent event using the PRIORPOST kernel:
        1. Sample height from prior (LBD coalescent)
        2. Sample pair from posterior (proportional to incremental Felsenstein)
        Returns log weight increment.
        """
        try:
            from .lbd_coalescent import sample_next_coal_time, log_lambda, Fmodel
        except ImportError:
            from lbdcoal.coalescent.lbd import sample_next_coal_time, log_lambda, Fmodel

        n = self.n_active
        # 1. Sample next coalescent time from the LBD coalescent prior
        t_new = sample_next_coal_time(
            self.current_model_time, self.T_origin,
            self.Delta, self.K, n, rng)
        h_new = t_new          # heights in model time; theta enters via P(t, theta)

        # Log prior density of this time
        log_prior = (np.log(n*(n-1)/2) +
                     log_lambda(t_new, self.T_origin, self.Delta, self.K) -
                     n*(n-1)/2 * Fmodel(t_new, self.T_origin, self.Delta, self.K))

        # 2. Evaluate all C(n,2) pairs at h_new
        pairs_log_lik = []
        for i in range(n):
            for j in range(i+1, n):
                ll = log_lik_ratio_pair(
                    self.fels.clvs[i], self.fels.clvs[j],
                    self.fels.heights[i], self.fels.heights[j],
                    h_new, self.theta,
                    self.fels.log_scales[i],  # accumulated log-scale for lineage i
                    self.fels.log_scales[j],  # accumulated log-scale for lineage j
                    self.site_weights)
                pairs_log_lik.append((i, j, ll))

        # 3. Sample pair proportionally to exp(log_lik)
        lls = np.array([x[2] for x in pairs_log_lik])
        lmax = lls.max()
        probs = np.exp(lls - lmax)
        log_sum_exp_pairs = lmax + np.log(probs.sum())   # log sum_pairs exp(ratio)
        probs /= probs.sum()
        chosen_idx = rng.choice(len(probs), p=probs)
        i_best, j_best, ll_best = pairs_log_lik[chosen_idx]

        # 4. Execute merge
        self.fels.merge(i_best, j_best, h_new, self.theta)
        self.coal_times.append(t_new)
        self.current_model_time = t_new

        # 5. PriorPost weight increment: log( (1/C(n,2)) * sum_pairs ratio )
        n_pairs = n*(n-1)//2
        log_w_increment = log_sum_exp_pairs - np.log(n_pairs)
        self.log_weight += log_w_increment
        return log_w_increment
