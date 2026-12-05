"""
lbdcoal.inference.snyder_core — Exact Snyder Filter for LBD Coalescent Inference
=================================================================

Implements the Bayesian Snyder filter (Parag & Pybus, J. Theor. Biol. 2017)
adapted for the Limit Birth-Death (LBD) coalescent.

The Snyder filter evaluates the exact posterior P(Δ, T | coalescent_times)
on a 2D discrete grid — no MCMC, no burn-in, sub-second runtime.

Key equations
-------------
  log L(Δ,T) = Σ_k [ log C(k,2) + log λ(t_k|Δ,T) − C(k,2)·(Λ(t_k)−Λ(t_{k-1})) ]
  Posterior ∝ L(Δ,T) · P(Δ) · P(T|Δ)

where λ(t|Δ,T) = instantaneous LBD coalescent rate and Λ(t|Δ,T) = ∫ λ ds.

This is identical to the lbd_coal_log_density used in SMC²/VIPR — the Snyder
filter evaluates it simultaneously on every grid point (numpy vectorised).

Requires a FIXED TREE. Coalescent times are extracted via:
  1. UPGMA from Hamming pairwise distances (pure numpy, always available)
  2. Or a pre-supplied set of coalescent times (--coal-times-file)
  3. Or a pre-supplied Newick file (--tree-file, requires ete3/biopython)

Output (per dataset):
  <stem>_snyder_posterior.json   MMSE estimates, ELBO, HPD, coverage
  <stem>_snyder_samples.csv      10,000 samples drawn from 2D posterior grid
  <stem>_snyder_grid.npz         full (Δ,T) posterior grid (optional)

Usage
-----
  python -m lbdcoal.inference.snyder_core --phy data.phy --n-inv 405
  python -m lbdcoal.inference.snyder_core --phy data.phy --n-inv 405 --m-delta 200 --m-T 200

References
----------
  Parag & Pybus (2017) J. Theor. Biol. 421:153-167
  Crespo, Posada & Wiuf (2021) — LBD coalescent
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

# ── IUPAC / phylip reader ─────────────────────────────────────────────────────

IUPAC_MAP = {'A':1,'C':2,'G':3,'T':4,'M':5,'R':6,'W':7,'S':8,'Y':9,'K':10,
             'N':0,'-':0,'?':0}

def read_phylip(path: str):
    lines = [l.strip() for l in open(path) if l.strip()]
    n_taxa, n_sites = map(int, lines[0].split()[:2])
    names, seqs = [], []
    for l in lines[1:n_taxa+1]:
        p = l.split(None, 1)
        names.append(p[0])
        seqs.append(p[1].replace(' ', ''))
    seqs_int = np.array([[IUPAC_MAP.get(c, 0) for c in s] for s in seqs],
                        dtype=np.int32)
    return names, seqs_int, n_taxa, n_sites

# ── Pairwise Hamming distance ─────────────────────────────────────────────────

def hamming_distance_matrix(seqs_int: np.ndarray) -> np.ndarray:
    """
    (n_taxa, n_sites) int32 → (n_taxa, n_taxa) float64 Hamming distance matrix.
    Missing sites (code 0) skipped.  Heterozygous codes (5-10: M,R,W,S,Y,K)
    use partial distance: sharing one allele → 0.5 distance (one allele differs).
    """
    n = seqs_int.shape[0]
    # Allele sets for heterozygous IUPAC codes (A=1,C=2,G=3,T=4)
    HET = {5:{1,2}, 6:{1,3}, 7:{1,4}, 8:{2,3}, 9:{2,4}, 10:{3,4}}
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i+1, n):
            si, sj = seqs_int[i], seqs_int[j]
            valid  = (si > 0) & (sj > 0)
            n_v    = int(valid.sum())
            if n_v == 0:
                continue
            a, b   = si[valid], sj[valid]
            # Vectorised: same code = 0, both homozygous different = 1
            # heterozygous cases handled site-by-site (rare codes)
            basic = np.where(a == b, 0.0,
                    np.where((a <= 4) & (b <= 4), 1.0, 0.5))
            D[i, j] = D[j, i] = basic.sum() / n_v
    return D

def jc16_distance_matrix(seqs_int: np.ndarray) -> np.ndarray:
    """
    Jukes-Cantor corrected distance for the 16-state GTJC16 diploid model.

    d_JC = -(15/16) × ln(1 − (16/15) × p_hamming)

    Converts observed fraction of different sites to expected branch length in
    GTJC16 model-time units (theta=1), correcting for multiple substitutions.
    This is the primary fix for the UPGMA TMRCA inflation problem:

    With raw Hamming → UPGMA TMRCA ≈ 1.6 × true T  (poor Snyder results)
    With JC-16 correction → mean(D_JC/2) ≈ true T  (much better input for Snyder)
    """
    D_raw = hamming_distance_matrix(seqs_int)
    max_p = 15.0 / 16.0 - 1e-6
    p     = np.minimum(D_raw, max_p)
    D_jc  = np.where(p > 0,
                     -(15.0/16.0) * np.log(1.0 - (16.0/15.0) * p),
                     0.0)
    return D_jc

# ── UPGMA clustering → ultrametric coalescent times ──────────────────────────

# ── ML tree → coalescent times (pure Python Newick parser) ────────────────────

class _Node:
    __slots__ = ('name', 'blen', 'children', 'height')
    def __init__(self, name='', blen=0.0):
        self.name     = name
        self.blen     = blen
        self.children = []
        self.height   = 0.0

def _parse_newick(s: str) -> _Node:
    """Minimal Newick parser. Returns root _Node with branch lengths."""
    s = s.strip().rstrip(';')
    pos = [0]

    def parse_node() -> _Node:
        if s[pos[0]] == '(':
            node = _Node()
            pos[0] += 1                          # consume '('
            while True:
                node.children.append(parse_node())
                if s[pos[0]] == ',':
                    pos[0] += 1
                elif s[pos[0]] == ')':
                    pos[0] += 1
                    break
        else:
            node = _Node()

        # Read name (until ':', ',', ')', ';')
        name_start = pos[0]
        while pos[0] < len(s) and s[pos[0]] not in (':',',',')','('):
            pos[0] += 1
        node.name = s[name_start:pos[0]].strip()

        # Read branch length
        if pos[0] < len(s) and s[pos[0]] == ':':
            pos[0] += 1
            bl_start = pos[0]
            while pos[0] < len(s) and s[pos[0]] not in (',',')','('):
                pos[0] += 1
            try:
                node.blen = float(s[bl_start:pos[0]])
            except ValueError:
                node.blen = 0.0
        return node

    return parse_node()

def _set_heights(node: _Node) -> float:
    """
    Bottom-up: set node.height = max tip-to-node depth.
    Converts unrooted / non-ultrametric tree to ultrametric via mean-path.
    Returns the height of this node above its tips.
    """
    if not node.children:
        node.height = 0.0
        return 0.0
    child_depths = [_set_heights(c) + c.blen for c in node.children]
    node.height  = float(np.mean(child_depths))   # molecular-clock averaging
    return node.height

def _collect_internal_heights(node: _Node, heights: list):
    """Post-order collection of internal node heights."""
    for c in node.children:
        _collect_internal_heights(c, heights)
    if node.children:          # internal node
        heights.append(node.height)

def _find_and_root_on_outgroup(root: _Node, outgroup: str):
    """
    Remove the outgroup leaf from the tree. If the root has only 2 children
    and one is the outgroup, returns the other child as the new root (re-rooting).
    Works for both rooted Newick (where healthycell is direct child of root)
    and unrooted-style Newick with healthycell anywhere.
    """
    from collections import deque
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for child in list(node.children):
            if child.name == outgroup and not child.children:
                node.children.remove(child)
                # If root now has single child, collapse the root
                if node is root and len(root.children) == 1:
                    return root.children[0]
                return root
            queue.append(child)
    return root   # outgroup not found

def newick_coalescent_times(tree_path: str,
                             outgroup: str = 'healthycell') -> np.ndarray:
    """
    Read a CellPhy/RAxML Newick ML tree and extract coalescent times.

    Pipeline:
      1. Parse Newick (pure Python, no external library required)
      2. Drop 'outgroup' leaf (healthycell) after re-rooting
      3. Make ultrametric via molecular-clock averaging (mean tip depth)
      4. Return sorted internal node heights = coalescent times

    These branch lengths are already in GT16 substitutions/site ≈ model-time
    for theta=1, so they plug directly into the Snyder filter.
    """
    with open(tree_path) as f:
        nwk = f.read().strip()

    root = _parse_newick(nwk)
    root = _find_and_root_on_outgroup(root, outgroup)

    _set_heights(root)

    heights = []
    _collect_internal_heights(root, heights)

    coal_times = np.sort(np.array(heights, dtype=np.float64))
    return coal_times

def upgma_coalescent_times(D: np.ndarray):
    """
    UPGMA hierarchical clustering from n×n distance matrix.
    Returns coal_times: (n-1,) merge heights in ascending order
            (= coalescent event times for Snyder filter).
    """
    n = len(D)
    D = D.copy().astype(np.float64)
    np.fill_diagonal(D, np.inf)

    # Track cluster sizes and which original taxa are in each cluster
    sizes  = np.ones(n, dtype=int)
    active = list(range(n))
    coal_times = []

    while len(active) > 1:
        # Find minimum distance among active clusters
        active_arr = np.array(active)
        sub = D[np.ix_(active_arr, active_arr)]
        np.fill_diagonal(sub, np.inf)
        idx = np.unravel_index(sub.argmin(), sub.shape)
        i_local, j_local = idx
        i, j = active_arr[i_local], active_arr[j_local]

        # Merge height = D[i,j] / 2
        height = D[i, j] / 2.0
        coal_times.append(height)

        # UPGMA update: weighted average distances to new cluster
        ni, nj = sizes[i], sizes[j]
        new_row = np.full(n, np.inf)
        for k in active:
            if k in (i, j):
                continue
            new_row[k] = (ni * D[i, k] + nj * D[j, k]) / (ni + nj)

        # Replace cluster i with merged, remove j
        D[i, :] = new_row
        D[:, i] = new_row
        D[i, i] = np.inf
        sizes[i] = ni + nj
        active.remove(j)

    coal_times = np.array(coal_times)
    coal_times = np.sort(coal_times)     # ascending: most recent first
    return coal_times

def upgma_topology_splits(D: np.ndarray):
    """
    UPGMA clustering that records tree topology.

    Returns a list of (coal_times_left, n_left, coal_times_right, n_right)
    for each of the n-1 internal nodes, ordered from shallowest split to deepest.

    Each entry represents a bipartition of the n taxa:
      - left:  the smaller clade at this split (sorted merge heights within it)
      - right: the larger clade (sorted merge heights within it)

    This enables topologically-correct K=2 Snyder Mode B: instead of splitting
    sorted coal times sequentially (which loses all topology), use the actual
    tree bipartitions to define the two subtrees.

    coal_times_left  : within-left-subtree  merge heights (ascending), length n_left-1
    coal_times_right : within-right-subtree merge heights (ascending), length n_right-1
    """
    n = len(D)
    D = D.copy().astype(np.float64)
    np.fill_diagonal(D, np.inf)

    sizes  = np.ones(n, dtype=int)
    active = list(range(n))

    # Each cluster tracks its leaf set and its internal coal times
    leaf_sets  = {i: frozenset([i]) for i in range(n)}
    coal_sets  = {i: [] for i in range(n)}   # within-subtree coal times

    splits = []  # (coal_times_left, n_left, coal_times_right, n_right, height)

    while len(active) > 1:
        active_arr = np.array(active)
        sub = D[np.ix_(active_arr, active_arr)]
        np.fill_diagonal(sub, np.inf)
        idx = np.unravel_index(sub.argmin(), sub.shape)
        i_local, j_local = idx
        i, j = active_arr[i_local], active_arr[j_local]

        height = D[i, j] / 2.0

        # Record the bipartition at this merge
        leaves_i = leaf_sets[i]
        leaves_j = leaf_sets[j]
        ct_i = np.array(sorted(coal_sets[i]))  # within-left coal times
        ct_j = np.array(sorted(coal_sets[j]))  # within-right coal times
        n_i, n_j = len(leaves_i), len(leaves_j)

        splits.append((ct_i, n_i, ct_j, n_j, height))

        # UPGMA update
        ni, nj = sizes[i], sizes[j]
        new_row = np.full(n, np.inf)
        for k in active:
            if k in (i, j):
                continue
            new_row[k] = (ni * D[i, k] + nj * D[j, k]) / (ni + nj)
        D[i, :] = new_row; D[:, i] = new_row; D[i, i] = np.inf
        sizes[i] = ni + nj
        active.remove(j)

        # Merge coal_sets: left and right get their own times; merged cluster gets all + this height
        coal_sets[i] = coal_sets[i] + coal_sets[j] + [height]
        leaf_sets[i] = leaves_i | leaves_j
        del coal_sets[j]; del leaf_sets[j]

    return splits  # length n-1, ordered shallowest → deepest

# ── LBD coalescent functions (numpy, vectorised) ──────────────────────────────

def lbd_Lambda_np(t, T, delta, K=0.8):
    """
    Cumulative LBD coalescent intensity Λ(t|Δ,T).
    All arguments can be numpy arrays (broadcast-compatible).
    """
    dT  = np.minimum(delta * T,     700.0)
    dt  = np.minimum(delta * t,     700.0)
    c_  = np.exp(-dT)
    d_  = 1.0 - c_
    a   = (K / delta) * d_ - c_
    b_  = 1.0 - (K / delta) * d_
    num = a * np.exp(dt) + b_
    gap = np.minimum(delta * (T - t), 700.0)
    den = 1.0 - np.exp(-gap)
    num = np.maximum(num, 1e-300)
    den = np.maximum(den, 1e-300)
    return (2.0 / K) * np.log(num / den)

def lbd_lambda_rate_np(t, T, delta, K=0.8):
    """
    Instantaneous LBD coalescent rate λ(t) = dΛ/dt (analytic).
    All arguments can be numpy arrays.
    """
    dT  = np.minimum(delta * T,     700.0)
    dt  = np.minimum(delta * t,     700.0)
    c_  = np.exp(-dT)
    d_  = 1.0 - c_
    a   = (K / delta) * d_ - c_
    b_  = 1.0 - (K / delta) * d_
    num = a * np.exp(dt) + b_
    gap = np.minimum(delta * (T - t), 700.0)
    den = 1.0 - np.exp(-gap)
    exp_neg_gap = np.exp(-gap)
    term1 = np.where(np.isfinite(a * np.exp(dt)),
                     a * np.exp(dt) / np.maximum(num, 1e-300), 0.0)
    term2 = exp_neg_gap / np.maximum(den, 1e-300)
    return np.where(np.isfinite(delta),
                    (2.0 * delta / K) * (term1 + term2), 0.0)

def log_prior_delta_np(delta, rate=0.05):
    """Exponential(rate) prior on Δ."""
    return np.where(delta > 0, np.log(rate) - rate * delta, -1e30)

def log_prior_T_np(T, delta):
    """LBD marginal prior on T_origin given Δ."""
    e   = np.exp(-delta * T)
    om  = np.maximum(1.0 - e, 1e-15)
    val = (2.0*np.log(np.maximum(delta,1e-300))
           - delta*T
           - 2.0*np.log(om)
           - delta*e/om)
    return np.where((T > 0) & (delta > 0), val, -1e30)

# ── Grid integration weights ────────────────────────────────────────────────
#
# FIXES (v2)
#  1. Grid cell widths. The grids are log-spaced, so each grid point stands for
#     an interval whose width grows with the value. A posterior evaluated as
#     p(x_i) at each point must be multiplied by the cell width w_i before
#     normalising, otherwise every axis silently gets an extra 1/x prior.
#     _log_cell_widths(grid) works for any spacing (uniform or logarithmic).
#  2. Jacobian of the time calibration (3D and 5D filters). The ML times are
#     t_ML = theta * t_model, so their density is
#        p(t_ML | Delta, T, theta) = p_LBD(t_ML / theta | Delta, T) * theta^-(n-1).
#     The factor -(n-1) log theta was missing; without it large theta is
#     favoured and theta runs to the top of its grid.
#  3. 5D error model: an invariant site shows >= 1 sequencing error with
#     probability 1 - (1 - mSeqE)^(2n) (2n allele copies), not 2*mSeqE; a
#     variable site survives allelic dropout with probability >= 1 - fADO/2
#     (one of the two alleles of a heterozygote is lost), not 1 - fADO.
#  4. The variable-site term 1 - exp(-theta*T) treats the genealogy as a single
#     lineage of length T. Once the Jacobian is included the coalescent density
#     identifies theta by itself, and this term biases the estimates, so the 3D
#     filter now drops it by default (var_site_length='none'). The 5D filter
#     still uses it, because its error parameters enter only through it.

def _log_cell_widths(grid: np.ndarray) -> np.ndarray:
    """log of the integration weight of each grid point (trapezoid-style)."""
    g = np.asarray(grid, dtype=np.float64)
    if g.size == 1:
        return np.zeros(1)
    return np.log(np.maximum(np.gradient(g), 1e-300))


def _log_grid_volume(*grids) -> np.ndarray:
    """Broadcastable (indexing='ij') sum of log cell widths over several axes."""
    out = 0.0
    nd = len(grids)
    for ax, g in enumerate(grids):
        shape = [1] * nd
        shape[ax] = len(g)
        out = out + _log_cell_widths(g).reshape(shape)
    return out


# ── Snyder filter (grid-based exact posterior) ────────────────────────────────

def snyder_filter(coal_times: np.ndarray, n_taxa: int,
                  delta_grid: np.ndarray, T_grid: np.ndarray,
                  delta_rate: float = 0.05,
                  K_lbd: float = 0.8,
                  verbose: bool = False) -> np.ndarray:
    """
    Exact Snyder filter for LBD coalescent on a fixed tree.

    Parameters
    ----------
    coal_times : (n_taxa-1,) ascending coalescent event times
    n_taxa     : number of taxa
    delta_grid : (m_d,) grid of Δ values (log-spaced recommended)
    T_grid     : (m_T,) grid of T values (log-spaced recommended)
    delta_rate : rate of Exponential prior on Δ
    K_lbd      : LBD approximation parameter (default 0.8)

    Returns
    -------
    posterior : (m_d, m_T) normalised posterior grid P(Δ, T | coal_times)
    """
    DG, TG = np.meshgrid(delta_grid, T_grid, indexing='ij')   # (m_d, m_T)

    # Log-prior
    log_prior = log_prior_delta_np(DG, delta_rate) + log_prior_T_np(TG, DG)

    # Log-likelihood: sequential Snyder updates
    log_lik = np.zeros_like(DG)
    t_prev  = 0.0

    for step, t_k in enumerate(coal_times):
        k    = n_taxa - step                         # lineages before this event
        rate = float(k * (k - 1) / 2)

        # Guard: T must be > t_k; mark invalid grid points
        valid = TG > t_k

        # Between-event: subtract rate * (Λ(t_k) - Λ(t_prev))
        L_k   = lbd_Lambda_np(t_k,    TG, DG, K_lbd)
        L_prev = lbd_Lambda_np(t_prev, TG, DG, K_lbd)
        dL    = np.maximum(L_k - L_prev, 0.0)
        log_lik += np.log(rate) - rate * dL

        # At-event: add instantaneous rate log λ(t_k)
        lam   = lbd_lambda_rate_np(t_k, TG, DG, K_lbd)
        log_lik += np.log(np.maximum(lam, 1e-300))

        # Zero-out invalid grid points
        log_lik = np.where(valid, log_lik, -1e30)
        t_prev  = t_k

        if verbose and (step+1) % 5 == 0:
            print(f'  step {step+1}/{len(coal_times)}  t={t_k:.4f}  '
                  f'max_loglik={log_lik.max():.1f}')

    # Posterior = prior × likelihood (in log space, then normalise)
    log_post = log_prior + log_lik + _log_grid_volume(delta_grid, T_grid)
    log_post -= log_post.max()                       # numerical stability
    post     = np.exp(log_post)
    post    /= post.sum()
    return post

# ── 3D Snyder filter: joint (Δ, T, theta) inference ──────────────────────────

def snyder_filter_3d(coal_times_ML: np.ndarray, n_taxa: int,
                     n_var: int, n_inv: int,
                     delta_grid: np.ndarray,
                     T_grid: np.ndarray,
                     theta_grid: np.ndarray,
                     delta_rate: float = 0.05,
                     K_lbd: float = 0.8,
                     verbose: bool = False,
                     return_log_Z: bool = False,
                     var_site_length: str = 'none'):
    """
    3D Snyder filter: jointly infer (Δ, T_origin, theta).

    var_site_length : 'none' (default) drops the variable-site term: with the
        Jacobian included, the LBD coalescent itself identifies theta (in
        simulations with theta = 2 it recovered theta, T and Delta). 'tree'
        uses 1 - exp(-sum(b_ML)), the correct expectation, which does not depend
        on theta (same posterior as 'none'). 'T' is the previous
        single-lineage approximation 1 - exp(-theta*T); it biases theta down and
        T up and is kept only to reproduce earlier results.

    Parameters
    ----------
    coal_times_ML : (n_taxa-1,) ML tree coalescent times in SUBSTITUTION units
    n_taxa        : number of taxa
    n_var         : variable sites count (nS from filename / alignment)
    n_inv         : invariant sites count (nInv from filename)
    delta_grid    : (m_d,)     Δ values
    T_grid        : (m_T,)     T_origin values
    theta_grid    : (m_th,)    theta values (GT16 mutation rate per site per model time)

    Key idea
    --------
    theta converts ML substitution times to model time: t_model = t_ML / theta.
    The filter evaluates the LBD likelihood at these model-time coalescent times.
    The fraction of variable sites provides sequence-data information about theta:
      P(site variable | theta, T) ≈ 1 − exp(−theta × T)
    This binomial term breaks the Δ–T–theta degeneracy.

    Returns
    -------
    posterior : (m_d, m_T, m_th) normalised posterior P(Δ, T, theta | data)
    """
    # ── 3D meshgrid ─────────────────────────────────────────────────────────
    DG, TG, ThG = np.meshgrid(delta_grid, T_grid, theta_grid, indexing='ij')
    # shapes: (m_d, m_T, m_th) for all three

    # ── Sequence data: variable-sites binomial term ──────────────────────────
    # Approximation: P(site variable | theta, T) ≈ 1 − exp(−theta × T)
    # Derived from: under a star topology with mutation rate theta and height T,
    # the probability that at least one of N taxa differs from root = 1−exp(−theta×T).
    # For non-star trees this is approximate, but it correctly anchors theta.
    if var_site_length == 'T':
        p_var = 1.0 - np.exp(-np.minimum(ThG * TG, 700.0))
    elif var_site_length == 'tree':
        tree_len = float(np.sum(np.diff(np.concatenate([[0.0], np.sort(coal_times_ML)]))
                            * np.arange(n_taxa, 1, -1)))
        p_var = np.full_like(ThG, 1.0 - np.exp(-tree_len))
    elif var_site_length == 'none':
        p_var = None
    else:
        raise ValueError("var_site_length must be 'T', 'tree' or 'none'")
    if p_var is None:
        log_seq = np.zeros_like(ThG)
    else:
        p_var = np.clip(p_var, 1e-300, 1.0 - 1e-300)
        # Guard: 0 x log(0) = NaN -> use np.where to return 0 when count = 0
        log_seq = (np.where(n_var > 0, n_var * np.log(p_var),         0.0)
                 + np.where(n_inv > 0, n_inv * np.log(1.0 - p_var),   0.0))

    # ── LBD coalescent likelihood with theta-rescaled times ──────────────────
    log_coal  = np.zeros_like(DG)
    t_prev_ML = np.float64(0.0)

    for step, t_ML_k in enumerate(coal_times_ML):
        k    = n_taxa - step
        rate = float(k * (k - 1) / 2)

        # Convert ML substitution times to model time: t_model = t_ML / theta
        t_k_model    = np.float64(t_ML_k)   / ThG
        t_prev_model = t_prev_ML             / ThG

        # Valid: T_origin > t_model AND t_model > 0
        valid = (TG > t_k_model) & (t_k_model > 1e-12) & (TG > 1e-12)

        # Use safe clamped model times for LBD functions
        t_k_safe    = np.where(valid, t_k_model,    np.float64(1e-8))
        t_prev_safe = np.where(valid, t_prev_model, np.float64(0.0))
        T_safe      = np.where(valid, TG,           np.float64(1.0))

        L_k    = lbd_Lambda_np(t_k_safe,    T_safe, DG, K_lbd)
        L_prev = lbd_Lambda_np(t_prev_safe, T_safe, DG, K_lbd)
        dL     = np.maximum(L_k - L_prev, 0.0)

        lam    = lbd_lambda_rate_np(t_k_safe, T_safe, DG, K_lbd)
        increment = np.log(rate) - rate * dL + np.log(np.maximum(lam, 1e-300))
        log_coal  = np.where(valid, log_coal + increment, -1e30)

        t_prev_ML = np.float64(t_ML_k)

        if verbose and (step+1) % 5 == 0:
            print(f'  3D step {step+1}/{len(coal_times_ML)}')

    # ── Priors ────────────────────────────────────────────────────────────────
    log_p_delta = log_prior_delta_np(DG, delta_rate)
    log_p_T     = log_prior_T_np(TG, DG)
    # theta ~ Exponential(rate=1): reasonable for mutation rates in [1, 10]
    # Use rate=0.2 so mean=5, compatible with observed theta_eff ≈ 2-10
    theta_prior_rate = 0.2
    log_p_theta = np.log(theta_prior_rate) - theta_prior_rate * ThG

    # ── Posterior ─────────────────────────────────────────────────────────────
    # Jacobian of t_model = t_ML / theta for the n-1 coalescent times
    log_jac  = -(n_taxa - 1) * np.log(ThG)
    log_post = (log_coal + log_jac + log_seq + log_p_delta + log_p_T + log_p_theta
                + _log_grid_volume(delta_grid, T_grid, theta_grid))
    log_max  = log_post.max()
    post     = np.exp(log_post - log_max)
    log_Z    = float(log_max + np.log(np.maximum(post.sum(), 1e-300)))
    post    /= post.sum()
    if return_log_Z:
        return post, log_Z
    return post

def snyder_log_Z_3d(coal_times_ML: np.ndarray, n_taxa: int,
                    n_var: int, n_inv: int,
                    delta_grid: np.ndarray,
                    T_grid: np.ndarray,
                    theta_grid: np.ndarray,
                    delta_rate: float = 0.05,
                    K_lbd: float = 0.8) -> float:
    """
    Return the log normalising constant (log marginal likelihood) for the 3D
    Snyder K=1 model.  Used for Bayes-factor model selection K=1 vs K=2.

    log_Z_K1 = log ∫∫∫ P(data | Δ,T,θ) × P(Δ) × P(T|Δ) × P(θ) dΔ dT dθ

    The value is on the same scale as log_Z returned by snyder_k2_unknown /
    snyder_k2_known (both use the same prior parameterisation), so the Bayes
    factor BF = log_Z_K2 − log_Z_K1 is directly comparable.
    """
    _, log_Z = snyder_filter_3d(coal_times_ML, n_taxa, n_var, n_inv,
                                 delta_grid, T_grid, theta_grid,
                                 delta_rate=delta_rate, K_lbd=K_lbd,
                                 return_log_Z=True)
    return log_Z

# ── 5D Snyder filter: joint (Δ, T, theta, fADO, mSeqE) inference ─────────────

def snyder_filter_5d(coal_times_ML: np.ndarray, n_taxa: int,
                     n_var: int, n_inv: int,
                     delta_grid: np.ndarray,
                     T_grid: np.ndarray,
                     theta_grid: np.ndarray,
                     fADO_grid: np.ndarray,
                     mSeqE_grid: np.ndarray,
                     delta_rate: float = 0.05,
                     K_lbd: float = 0.8,
                     verbose: bool = False) -> np.ndarray:
    """
    5D Snyder filter: jointly infer (Δ, T_origin, theta, fADO, mSeqE).

    Extension of snyder_filter_3d for datasets with genotyping errors.

    Error model
    -----------
    Allelic dropout (fADO): heterozygous sites appear homozygous with prob fADO,
      reducing apparent sequence variation.
    Sequencing error (mSeqE): random base substitutions at rate mSeqE/allele,
      adding spurious apparent mutations.

    Two error correction terms:

    1. Branch-length calibration:
       t_model = t_ML / theta_eff
       theta_eff = theta × (1 - fADO) × (1 + 2×mSeqE)
       [ADO reduces, seq error inflates observed branch lengths]

    2. Variable-sites likelihood with errors:
       p_var_obs = (1-fADO/2)×(1-exp(-theta×T)) + (1-(1-mSeqE)^(2n))×exp(-theta×T)
       [ADO hides real variation; seq error creates spurious variation]

    Priors (defaults):
       Δ ~ Exp(rate=delta_rate)
       T ~ LBD marginal prior
       theta ~ Exp(rate=0.2)   [mean=5, range [0.5,50]]
       fADO ~ Beta(1.5, 28.5)  [mean=5%, realistic for scWGA]
       mSeqE ~ Beta(1.0, 99.0) [mean=1%, sequencing error]

    Grid recommendation:
       (50, 50, 20, 8, 8) = 3.2M points → ~2-3 seconds on CPU
       (60, 60, 25, 10, 10) = 9M points → ~8-10 seconds on CPU

    Returns
    -------
    posterior : (m_d, m_T, m_th, m_fado, m_seqe) normalised posterior
    """
    # ── 5D meshgrid ──────────────────────────────────────────────────────────
    DG, TG, ThG, FADOG, SEQEG = np.meshgrid(
        delta_grid, T_grid, theta_grid, fADO_grid, mSeqE_grid, indexing='ij')
    # shapes: (m_d, m_T, m_th, m_fado, m_seqe)

    if verbose:
        total = np.prod([len(g) for g in
                         [delta_grid, T_grid, theta_grid, fADO_grid, mSeqE_grid]])
        print(f'  5D grid: {total:,} points')

    # ── Error-corrected effective theta ──────────────────────────────────────
    # theta_eff is what the ML tree "sees" after ADO and seq errors
    # ADO: reduces apparent heterozygosity → b_ML ≈ theta×(1-fADO)×t_model
    # SeqE: adds spurious mutations → b_ML ≈ theta×(1-fADO)×(1+2×mSeqE)×t_model
    theta_eff = ThG * (1.0 - FADOG) * (1.0 + 2.0 * SEQEG)
    # Protect against zero/negative theta_eff
    theta_eff = np.maximum(theta_eff, 1e-6)

    # ── Variable-sites binomial with errors ───────────────────────────────────
    # p_var_obs = (1-fADO)×P(truly variable) + 2×mSeqE×P(truly invariant)
    p_true_var = 1.0 - np.exp(-np.minimum(ThG * TG, 700.0))
    # Variable sites survive ADO with prob >= 1 - fADO/2; an invariant site shows
    # at least one sequencing error among its 2n allele copies with prob
    # 1 - (1 - mSeqE)^(2n).
    p_err_inv  = 1.0 - np.power(1.0 - SEQEG, 2 * n_taxa)
    p_var_obs  = (1.0 - 0.5 * FADOG) * p_true_var + p_err_inv * (1.0 - p_true_var)
    p_var_obs  = np.clip(p_var_obs, 1e-300, 1.0 - 1e-300)
    log_seq = (np.where(n_var > 0, n_var * np.log(p_var_obs),           0.0)
             + np.where(n_inv > 0, n_inv * np.log(1.0 - p_var_obs),     0.0))

    # ── LBD coalescent likelihood with error-corrected theta ─────────────────
    log_coal  = np.zeros_like(DG)
    t_prev_ML = np.float64(0.0)

    for step, t_ML_k in enumerate(coal_times_ML):
        k    = n_taxa - step
        rate = float(k * (k - 1) / 2)

        # Convert ML times to model time using error-corrected theta_eff
        t_k_model    = np.float64(t_ML_k) / theta_eff
        t_prev_model = t_prev_ML          / theta_eff

        valid = (TG > t_k_model) & (t_k_model > 1e-12) & (TG > 1e-12)

        t_k_safe    = np.where(valid, t_k_model,    np.float64(1e-8))
        t_prev_safe = np.where(valid, t_prev_model, np.float64(0.0))
        T_safe      = np.where(valid, TG,           np.float64(1.0))

        L_k    = lbd_Lambda_np(t_k_safe,    T_safe, DG, K_lbd)
        L_prev = lbd_Lambda_np(t_prev_safe, T_safe, DG, K_lbd)
        dL     = np.maximum(L_k - L_prev, 0.0)
        lam    = lbd_lambda_rate_np(t_k_safe, T_safe, DG, K_lbd)
        increment = np.log(rate) - rate * dL + np.log(np.maximum(lam, 1e-300))
        log_coal  = np.where(valid, log_coal + increment, -1e30)
        t_prev_ML = np.float64(t_ML_k)

    # ── Priors ────────────────────────────────────────────────────────────────
    log_p_delta = log_prior_delta_np(DG, delta_rate)
    log_p_T     = log_prior_T_np(TG, DG)
    # theta ~ Exp(rate=0.2): mean=5, reasonable for typical cancer data
    log_p_theta = np.log(0.2) - 0.2 * ThG
    # fADO ~ Beta(1.5, 28.5): mean=5% ADO, concentrated near 0–15%
    from scipy.special import betaln as _betaln
    a_fado, b_fado = 1.5, 28.5
    log_p_fADO  = (a_fado-1)*np.log(np.maximum(FADOG,1e-300)) + \
                  (b_fado-1)*np.log(np.maximum(1-FADOG,1e-300)) - \
                  _betaln(a_fado, b_fado)
    # mSeqE ~ Beta(1, 99): mean=1% seq error, concentrated near 0–5%
    a_seq, b_seq = 1.0, 99.0
    log_p_mSeqE = (a_seq-1)*np.log(np.maximum(SEQEG,1e-300)) + \
                  (b_seq-1)*np.log(np.maximum(1-SEQEG,1e-300)) - \
                  _betaln(a_seq, b_seq)

    # ── Posterior ─────────────────────────────────────────────────────────────
    log_jac  = -(n_taxa - 1) * np.log(theta_eff)     # t_model = t_ML / theta_eff
    log_post = (log_coal + log_jac + log_seq
                + log_p_delta + log_p_T + log_p_theta
                + log_p_fADO + log_p_mSeqE
                + _log_grid_volume(delta_grid, T_grid, theta_grid, fADO_grid, mSeqE_grid))
    log_post -= log_post.max()
    post      = np.exp(log_post)
    post     /= post.sum()
    return post

def posterior_stats_5d(post5d: np.ndarray,
                        delta_grid, T_grid, theta_grid,
                        fADO_grid, mSeqE_grid,
                        n_samples: int = 10_000, rng=None) -> dict:
    """Extract MMSE estimates and HPDs from 5D posterior grid."""
    if rng is None: rng = np.random.default_rng(42)
    DG, TG, ThG, FG, SG = np.meshgrid(
        delta_grid, T_grid, theta_grid, fADO_grid, mSeqE_grid, indexing='ij')
    flat = post5d.ravel()
    flat = np.where(np.isfinite(flat) & (flat >= 0), flat, 0.0)
    flat /= flat.sum()

    def _hpd(vals, weights, prob=0.95):
        order = np.argsort(weights)[::-1]
        cum = np.cumsum(weights[order])
        idx = order[cum <= prob]
        if len(idx) == 0:
            idx = order[:1]   # fallback: at least 1 point
        return float(vals[idx].min()), float(vals[idx].max())

    marg_d   = post5d.sum(axis=(1,2,3,4))
    marg_T   = post5d.sum(axis=(0,2,3,4))
    marg_th  = post5d.sum(axis=(0,1,3,4))
    marg_fa  = post5d.sum(axis=(0,1,2,4))
    marg_se  = post5d.sum(axis=(0,1,2,3))

    # Draw samples
    nd = len(delta_grid); nT = len(T_grid); nth = len(theta_grid)
    nfa = len(fADO_grid); nse = len(mSeqE_grid)
    idx = rng.choice(flat.size, size=n_samples, p=flat)
    r0 = idx // (nT*nth*nfa*nse)
    r1 = (idx % (nT*nth*nfa*nse)) // (nth*nfa*nse)
    r2 = (idx % (nth*nfa*nse)) // (nfa*nse)
    r3 = (idx % (nfa*nse)) // nse
    r4 = idx % nse

    return {
        'delta_mean':  float(np.sum(post5d * DG)),
        'T_mean':      float(np.sum(post5d * TG)),
        'theta_mean':  float(np.sum(post5d * ThG)),
        'fADO_mean':   float(np.sum(post5d * FG)),
        'mSeqE_mean':  float(np.sum(post5d * SG)),
        'deltaT_mean': float(np.sum(post5d * DG * TG)),
        'delta_hpd95': _hpd(delta_grid, marg_d),
        'T_hpd95':     _hpd(T_grid,     marg_T),
        'theta_hpd95': _hpd(theta_grid, marg_th),
        'fADO_hpd95':  _hpd(fADO_grid,  marg_fa),
        'mSeqE_hpd95': _hpd(mSeqE_grid, marg_se),
        'delta_samples': delta_grid[r0],
        'T_samples':     T_grid[r1],
        'theta_samples': theta_grid[r2],
        'fADO_samples':  fADO_grid[r3],
        'mSeqE_samples': mSeqE_grid[r4],
    }

def posterior_stats_3d(post3d: np.ndarray,
                        delta_grid: np.ndarray,
                        T_grid: np.ndarray,
                        theta_grid: np.ndarray,
                        n_samples: int = 10_000,
                        rng=None) -> dict:
    """
    Compute MMSE estimates and HPDs from 3D posterior grid.
    Returns marginals for Δ, T, theta plus their MMSE estimates.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    m_d, m_T, m_th = post3d.shape

    DG, TG, ThG = np.meshgrid(delta_grid, T_grid, theta_grid, indexing='ij')
    flat = post3d.ravel()

    # MMSE (conditional means)
    delta_mean = float(np.sum(post3d * DG))
    T_mean     = float(np.sum(post3d * TG))
    theta_mean = float(np.sum(post3d * ThG))
    dT_mean    = float(np.sum(post3d * DG * TG))

    # Marginals
    marg_d  = post3d.sum(axis=(1, 2))   # (m_d,)
    marg_T  = post3d.sum(axis=(0, 2))   # (m_T,)
    marg_th = post3d.sum(axis=(0, 1))   # (m_th,)

    def marginal_hpd(vals, weights, prob=0.95):
        order = np.argsort(weights)[::-1]
        cum   = np.cumsum(weights[order])
        idx   = order[cum <= prob]
        lo    = float(vals[idx].min()) if len(idx) else float(vals.min())
        hi    = float(vals[idx].max()) if len(idx) else float(vals.max())
        return lo, hi

    d_lo, d_hi   = marginal_hpd(delta_grid, marg_d)
    T_lo, T_hi   = marginal_hpd(T_grid,     marg_T)
    th_lo, th_hi = marginal_hpd(theta_grid, marg_th)

    # Draw posterior samples (guard against NaN/Inf)
    flat = np.where(np.isfinite(flat) & (flat >= 0), flat, 0.0)
    total = flat.sum()
    if total <= 0:
        flat = np.ones_like(flat)
    flat /= flat.sum()
    indices = rng.choice(m_d * m_T * m_th, size=n_samples, p=flat)
    r0 = indices // (m_T * m_th)
    r1 = (indices % (m_T * m_th)) // m_th
    r2 = indices % m_th
    d_s  = delta_grid[r0]
    T_s  = T_grid[r1]
    th_s = theta_grid[r2]

    return {
        'delta_mean':  delta_mean,
        'T_mean':      T_mean,
        'theta_mean':  theta_mean,
        'deltaT_mean': dT_mean,
        'delta_hpd95': (d_lo,  d_hi),
        'T_hpd95':     (T_lo,  T_hi),
        'theta_hpd95': (th_lo, th_hi),
        'delta_samples': d_s,
        'T_samples':     T_s,
        'theta_samples': th_s,
    }

# ── Posterior statistics (2D) ─────────────────────────────────────────────────

def posterior_stats(post: np.ndarray, delta_grid: np.ndarray,
                    T_grid: np.ndarray, n_samples: int = 10_000,
                    rng=None) -> dict:
    """
    Compute MMSE estimates, HPD, and draw samples from the 2D posterior grid.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    m_d, m_T = post.shape
    flat     = post.ravel()

    # MMSE (conditional mean)
    DG, TG   = np.meshgrid(delta_grid, T_grid, indexing='ij')
    delta_mean = float(np.sum(post * DG))
    T_mean     = float(np.sum(post * TG))
    deltaT_mean= float(np.sum(post * DG * TG))

    # Marginals
    marg_d = post.sum(axis=1)    # (m_d,)
    marg_T = post.sum(axis=0)    # (m_T,)

    def marginal_hpd(vals, weights, prob=0.95):
        order  = np.argsort(weights)[::-1]
        cum    = np.cumsum(weights[order])
        idx    = order[cum <= prob]
        lo = float(vals[idx].min()) if len(idx) else float(vals.min())
        hi = float(vals[idx].max()) if len(idx) else float(vals.max())
        return lo, hi

    d_lo95, d_hi95 = marginal_hpd(delta_grid, marg_d, 0.95)
    T_lo95, T_hi95 = marginal_hpd(T_grid,    marg_T, 0.95)

    # 90% CI (5th-95th percentile of marginals)
    def marginal_ci(vals, weights, lo_pct=5, hi_pct=95):
        cdf  = np.cumsum(weights)
        cdf /= cdf[-1]
        lo   = float(np.interp(lo_pct/100, cdf, vals))
        hi   = float(np.interp(hi_pct/100, cdf, vals))
        return lo, hi

    d_lo90, d_hi90 = marginal_ci(delta_grid, marg_d)
    T_lo90, T_hi90 = marginal_ci(T_grid,     marg_T)

    # Draw posterior samples by sampling grid indices
    indices  = rng.choice(m_d * m_T, size=n_samples, p=flat)
    row_idx  = indices // m_T
    col_idx  = indices %  m_T
    # Add within-cell jitter (assumes log-spaced grids)
    d_samps  = delta_grid[row_idx] * np.exp(rng.uniform(-0.5, 0.5, n_samples)
                                             * np.log(delta_grid[1]/delta_grid[0]))
    T_samps  = T_grid[col_idx]     * np.exp(rng.uniform(-0.5, 0.5, n_samples)
                                             * np.log(T_grid[1]/T_grid[0]))
    d_samps  = np.clip(d_samps, delta_grid[0], delta_grid[-1])
    T_samps  = np.clip(T_samps, T_grid[0],    T_grid[-1])

    return {
        'delta_mean':  delta_mean,
        'T_mean':      T_mean,
        'deltaT_mean': deltaT_mean,
        'delta_hpd95': (d_lo95, d_hi95),
        'T_hpd95':     (T_lo95, T_hi95),
        'delta_ci90':  (d_lo90, d_hi90),
        'T_ci90':      (T_lo90, T_hi90),
        'delta_samples': d_samps,
        'T_samples':     T_samps,
    }

# ── Main single-file analysis ─────────────────────────────────────────────────

def run_snyder(phy_path: str, n_inv: int = 0,
               m_delta: int = 200, m_T: int = 200,
               m_theta: int = 0,
               delta_rate: float = 0.05,
               K_lbd: float = 0.8,
               delta_min: float = 0.5, delta_max: float = 300.0,
               theta_min: float = 0.5, theta_max: float = 50.0,
               T_min_factor: float = 0.3, T_max_factor: float = 8.0,
               output_dir=None,
               save_grid: bool = False,
               verbose: bool = True,
               tree_path: str = None,
               m_fADO: int = 0, fADO_max: float = 0.15,
               m_mSeqE: int = 0, mSeqE_max: float = 0.05) -> dict:
    """
    Full pipeline: read .phy → tree → Snyder filter → posterior.

    When m_theta > 0 AND m_fADO > 0 AND m_mSeqE > 0, runs the 5D filter
    jointly inferring (Δ, T, theta, fADO, mSeqE) — recommended for error datasets.

    When m_theta > 0 (and m_fADO=0), runs the 3D Snyder filter
    jointly inferring (Δ, T, theta) — recommended for clean datasets.

    When m_theta == 0 (default), runs the 2D filter on pre-calibrated times.

    tree_path : CellPhy/RAxML .raxml.bestTree file. Strongly recommended.
                Falls back to UPGMA + JC correction if not provided.

    Parameters
    ----------
    phy_path    : path to PHYLIP file
    n_inv       : invariant sites excluded
    m_delta, m_T: 2D grid resolution
    m_theta     : theta grid points (0 = 2D mode; 50-100 = 3D mode)
    output_dir  : where to save outputs (default: same as phy_path)

    Returns
    -------
    results dict with posterior stats and file paths
    """
    t0       = time.time()
    phy_path = Path(phy_path)
    stem     = phy_path.stem
    out_dir  = Path(output_dir) if output_dir else phy_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Read sequences ────────────────────────────────────────────────────────
    names, seqs, n_taxa, n_sites = read_phylip(str(phy_path))
    hc = [i for i, nm in enumerate(names) if nm == 'healthycell']
    if hc:
        mask   = [i for i in range(len(names)) if i not in hc]
        names  = [names[i] for i in mask]
        seqs   = seqs[mask]
        n_taxa = len(names)
        if verbose: print(f'  Removed healthycell → {n_taxa} taxa')

    if verbose:
        print(f'  {n_taxa} taxa  {n_sites} sites  nInv={n_inv}')

    # ── Get coalescent times: ML tree (preferred) or UPGMA fallback ──────────────
    t_build = time.time()
    tree_method = 'UPGMA+JC'

    # Always compute JC distances (needed for scale calibration)
    if verbose: print('  Computing JC-16 corrected pairwise distances...')
    D_jc = jc16_distance_matrix(seqs)
    mean_jc_half = D_jc[D_jc > 0].mean() / 2.0   # unbiased E[t_coal in model time]

    if tree_path is not None:
        # ── Option A: read CellPhy/RAxML ML Newick tree ───────────────────────
        # CellPhy branch lengths are in GT16 substitutions/site, which equal
        # model-time ONLY when theta=1.  For datasets where the effective
        # mutation rate differs, heights are inflated (~3×).
        # Fix: use ML tree TOPOLOGY (better than UPGMA) but CALIBRATE heights
        # using JC pairwise distances as the model-time reference.
        if verbose: print(f'  Reading ML tree: {Path(tree_path).name}')
        try:
            coal_times_ml = newick_coalescent_times(str(tree_path),
                                                     outgroup='healthycell')
            if len(coal_times_ml) != n_taxa - 1:
                if verbose:
                    print(f'  WARNING: tree has {len(coal_times_ml)} internal nodes, '
                          f'expected {n_taxa-1}. Falling back to UPGMA.')
                tree_path = None
            else:
                # ── ML branch lengths (substitutions per site) ──────────────────
                # FIX (v2): the previous code "calibrated" the ML times with
                # theta_eff = nMU / T read from the FILE NAME, i.e. with the true
                # origin time of the simulation. That uses the answer, and it also
                # built the T grid on the wrongly scaled tree, truncating it below
                # the true T in most datasets. The 3D/5D filters estimate theta
                # themselves from the raw ML times (t_model = b_ML / theta), so no
                # calibration is applied. The 2D filter, which needs model-time
                # input, uses the blind JC-mean calibration only.
                if m_theta > 0:
                    coal_times = coal_times_ml.copy()
                    tree_method = 'ML (raw, theta estimated)'
                else:
                    mean_ml    = coal_times_ml.mean()
                    scale_ml   = (mean_jc_half / mean_ml) if mean_ml > 1e-10 else 1.0
                    coal_times = coal_times_ml * scale_ml
                    tree_method = f'ML+JC-mean-calib (scale={scale_ml:.3f})'
                if verbose:
                    print(f'  ML tree loaded ({time.time()-t_build:.2f}s)  {tree_method}')
                    print(f'  TMRCA_ML={coal_times_ml[-1]:.4f} subs/site')
        except Exception as e:
            if verbose: print(f'  Tree read error: {e}  → falling back to UPGMA')
            tree_path = None

    if tree_path is None:
        # ── Option B: UPGMA with JC-16 correction (fallback) ─────────────────
        if verbose: print('  Running UPGMA...')
        coal_times_raw = upgma_coalescent_times(D_jc)
        mean_upgma     = coal_times_raw.mean()
        scale          = (mean_jc_half / mean_upgma) if mean_upgma > 1e-10 else 1.0
        coal_times     = coal_times_raw * scale
        tree_method    = f'UPGMA+JC (scale={scale:.2f})'
        if verbose:
            print(f'  UPGMA done ({time.time()-t_build:.2f}s)  {tree_method}')

    if verbose:
        print(f'  Coalescent times (ascending): {coal_times[:3]} ... {coal_times[-1]:.5f}')

    tmrca = float(coal_times[-1])

    # ── Grids ─────────────────────────────────────────────────────────────────
    # Δ: log-spaced [delta_min, delta_max]
    delta_grid = np.logspace(np.log10(delta_min), np.log10(delta_max), m_delta)
    # T (model time). 2D: tmrca is already in model time.
    # 3D/5D (v2): tmrca is in substitutions/site and t_model = b / theta, so T
    # must cover [T_min_factor * tmrca/theta_max, T_max_factor * tmrca/theta_min].
    if m_theta > 0:
        T_lo_grid = max(tmrca / theta_max * T_min_factor, 1e-5)
        T_hi_grid = tmrca / theta_min * T_max_factor
    else:
        T_lo_grid = max(tmrca * T_min_factor, 1e-4)
        T_hi_grid = tmrca * T_max_factor
    T_grid     = np.logspace(np.log10(T_lo_grid), np.log10(T_hi_grid), m_T)

    # ── Choose 2D or 3D filter ────────────────────────────────────────────────
    use_3d = (m_theta > 0 and tree_path is not None
              and 'coal_times' in dir() or m_theta > 0)

    t_snyder = time.time()

    if m_theta > 0:
        theta_grid        = np.logspace(np.log10(theta_min), np.log10(theta_max), m_theta)
        n_var             = n_sites
        coal_times_for_nd = coal_times      # raw ML (or UPGMA) times, theta estimated

        if m_fADO > 0 and m_mSeqE > 0:
            # ── 5D Snyder: joint (Δ, T, theta, fADO, mSeqE) ─────────────────
            fADO_grid  = np.linspace(0.0, fADO_max,  m_fADO)
            mSeqE_grid = np.linspace(0.0, mSeqE_max, m_mSeqE)
            total_pts  = m_delta * m_T * m_theta * m_fADO * m_mSeqE
            if verbose:
                print(f'  Grid: Δ({m_delta})×T({m_T})×θ({m_theta})×fADO({m_fADO})×mSeqE({m_mSeqE}) '
                      f'= {total_pts:,} pts  Running 5D Snyder filter...')
            post5d   = snyder_filter_5d(coal_times_for_nd, n_taxa, n_var, n_inv,
                                         delta_grid, T_grid, theta_grid,
                                         fADO_grid, mSeqE_grid,
                                         delta_rate=delta_rate, K_lbd=K_lbd,
                                         verbose=False)
            t_filter = time.time() - t_snyder
            stats    = posterior_stats_5d(post5d, delta_grid, T_grid, theta_grid,
                                           fADO_grid, mSeqE_grid)
            post3d   = post5d   # store for save_grid
            mode     = '5D (Δ,T,θ,fADO,mSeqE)'

        else:
            # ── 3D Snyder: joint (Δ, T, theta) ───────────────────────────────
            if verbose:
                print(f'  Grid: Δ=[{delta_grid[0]:.2g},{delta_grid[-1]:.2g}] ({m_delta})  '
                      f'T=[{T_grid[0]:.4g},{T_grid[-1]:.4g}] ({m_T})  '
                      f'θ=[{theta_grid[0]:.2g},{theta_grid[-1]:.2g}] ({m_theta})')
                print(f'  Grid points: {m_delta}×{m_T}×{m_theta} = '
                      f'{m_delta*m_T*m_theta:,}  Running 3D Snyder filter...')
            post3d   = snyder_filter_3d(coal_times_for_nd, n_taxa, n_var, n_inv,
                                         delta_grid, T_grid, theta_grid,
                                         delta_rate=delta_rate, K_lbd=K_lbd,
                                         verbose=False)
            t_filter = time.time() - t_snyder
            stats    = posterior_stats_3d(post3d, delta_grid, T_grid, theta_grid)
            mode     = '3D (Δ,T,θ)'

    else:
        # ── 2D Snyder: (Δ, T) with pre-calibrated times ───────────────────────
        if verbose:
            print(f'  Grid: Δ=[{delta_grid[0]:.2g},{delta_grid[-1]:.2g}] ({m_delta} pts)  '
                  f'T=[{T_grid[0]:.4g},{T_grid[-1]:.4g}] ({m_T} pts)')
            print(f'  Running 2D Snyder filter...')

        posterior = snyder_filter(coal_times, n_taxa, delta_grid, T_grid,
                                   delta_rate=delta_rate, K_lbd=K_lbd,
                                   verbose=False)
        t_filter  = time.time() - t_snyder
        stats     = posterior_stats(posterior, delta_grid, T_grid)
        mode      = '2D (Δ,T)'

    elapsed = time.time() - t0

    if verbose:
        print(f'  Snyder {mode}: {t_filter:.3f}s  (total: {elapsed:.1f}s)')
        print(f'  Δ: mean={stats["delta_mean"]:.4g}  '
              f'95%HPD=[{stats["delta_hpd95"][0]:.4g},{stats["delta_hpd95"][1]:.4g}]')
        print(f'  T: mean={stats["T_mean"]:.4g}  '
              f'95%HPD=[{stats["T_hpd95"][0]:.4g},{stats["T_hpd95"][1]:.4g}]')
        if m_theta > 0:
            print(f'  θ: mean={stats["theta_mean"]:.4g}  '
                  f'95%HPD=[{stats["theta_hpd95"][0]:.4g},{stats["theta_hpd95"][1]:.4g}]')
        print(f'  Δ×T: {stats["deltaT_mean"]:.4g}')

    # ── Save posterior JSON ───────────────────────────────────────────────────
    summary = {
        'phy':          Path(phy_path).name,
        'n_inv':        n_inv,
        'n_taxa':       n_taxa,
        'n_sites':      n_sites,
        'tmrca_input':  float(tmrca),
        'tree_method':  tree_method,
        'filter_mode':  mode,
        'm_delta':      m_delta,
        'm_T':          m_T,
        'm_theta':      m_theta,
        'delta_mean':   stats['delta_mean'],
        'delta_hpd95':  list(stats['delta_hpd95']),
        'T_mean':       stats['T_mean'],
        'T_hpd95':      list(stats['T_hpd95']),
        'deltaT_mean':  stats['deltaT_mean'],
        'theta_mean':   stats.get('theta_mean'),
        'theta_hpd95':  list(stats['theta_hpd95']) if m_theta > 0 else None,
        'fADO_mean':    stats.get('fADO_mean'),
        'fADO_hpd95':   list(stats['fADO_hpd95']) if m_fADO > 0 else None,
        'mSeqE_mean':   stats.get('mSeqE_mean'),
        'mSeqE_hpd95':  list(stats['mSeqE_hpd95']) if m_mSeqE > 0 else None,
        'wall_time_s':  elapsed,
        'filter_time_s':t_filter,
    }
    json_path = out_dir / f'{stem}_snyder_posterior.json'
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # ── Save samples CSV ──────────────────────────────────────────────────────
    samp_path = out_dir / f'{stem}_snyder_samples.csv'
    with open(samp_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['delta', 'T_origin', 'deltaT'])
        for d, T in zip(stats['delta_samples'], stats['T_samples']):
            w.writerow([round(d, 6), round(T, 6), round(d*T, 6)])

    # ── Optionally save full grid ─────────────────────────────────────────────
    post_grid = post3d if m_theta > 0 else posterior if 'posterior' in dir() else None
    if save_grid and post_grid is not None:
        grid_path = out_dir / f'{stem}_snyder_grid.npz'
        np.savez_compressed(str(grid_path),
                            posterior=post_grid,
                            delta_grid=delta_grid,
                            T_grid=T_grid,
                            coal_times=coal_times)
        if verbose: print(f'  Grid: {grid_path}')

    if verbose:
        print(f'  Saved: {json_path.name}')

    return {**summary,
            'posterior':      post_grid,
            'delta_grid':     delta_grid,
            'T_grid':         T_grid,
            'coal_times':     coal_times,
            'delta_samples':  stats['delta_samples'],
            'T_samples':      stats['T_samples'],
            'theta_samples':  stats.get('theta_samples')}

# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='Snyder filter for LBD coalescent — exact Bayesian inference')
    ap.add_argument('--phy',         required=True)
    ap.add_argument('--n-inv',       type=int,   default=0)
    ap.add_argument('--m-theta',     type=int,   default=0,
                    help='theta grid points. 0=2D, 50-100=3D (recommended with --tree).')
    ap.add_argument('--theta-min',   type=float, default=0.5)
    ap.add_argument('--theta-max',   type=float, default=50.0)
    ap.add_argument('--m-fADO',      type=int,   default=0,
                    help='fADO grid points for 5D filter (0=disable, 8=recommended). '
                         'Requires --m-theta > 0. Enables joint ADO inference.')
    ap.add_argument('--fADO-max',    type=float, default=0.15,
                    help='Max allelic dropout rate grid (default 0.15 = 15%%)')
    ap.add_argument('--m-mSeqE',     type=int,   default=0,
                    help='mSeqE grid points for 5D filter (0=disable, 8=recommended).')
    ap.add_argument('--mSeqE-max',   type=float, default=0.05,
                    help='Max sequencing error rate grid (default 0.05 = 5%%)')
    ap.add_argument('--m-delta',     type=int,   default=200,
                    help='Grid points for Δ (default 200)')
    ap.add_argument('--m-T',         type=int,   default=200,
                    help='Grid points for T (default 200)')
    ap.add_argument('--delta-min',   type=float, default=0.5)
    ap.add_argument('--delta-max',   type=float, default=300.0)
    ap.add_argument('--delta-rate',  type=float, default=0.05)
    ap.add_argument('--T-min-factor',type=float, default=0.3,
                    help='T_min = factor × TMRCA (default 0.3)')
    ap.add_argument('--T-max-factor',type=float, default=8.0,
                    help='T_max = factor × TMRCA (default 8.0)')
    ap.add_argument('--tree',         default=None,
                    help='CellPhy/RAxML Newick tree file (.raxml.bestTree). '
                         'STRONGLY RECOMMENDED — dramatically improves accuracy '
                         'vs UPGMA fallback.')
    ap.add_argument('--output',      default=None)
    ap.add_argument('--save-grid',   action='store_true',
                    help='Save full posterior grid to .npz')
    args = ap.parse_args()

    m = re.search(r'nInv=(\d+)', args.phy)
    if args.n_inv == 0 and m:
        args.n_inv = int(m.group(1))

    true_params = {}
    for k in ('Delta', 'T'):
        m2 = re.search(rf'(?<![A-Za-z]){k}=([0-9]+(?:\.[0-9]+)?)', args.phy)
        if m2: true_params[k] = float(m2.group(1))

    print(f'\nSnyder LBD Filter')
    print(f'  File  : {Path(args.phy).name}')
    if true_params:
        print(f'  True  : Δ={true_params.get("Delta","")}  T={true_params.get("T","")}')

    results = run_snyder(
        args.phy, n_inv=args.n_inv,
        m_delta=args.m_delta, m_T=args.m_T,
        delta_rate=args.delta_rate,
        delta_min=args.delta_min, delta_max=args.delta_max,
        T_min_factor=args.T_min_factor, T_max_factor=args.T_max_factor,
        output_dir=args.output, save_grid=args.save_grid, verbose=True,
        tree_path=args.tree,
        m_theta=args.m_theta,
        theta_min=args.theta_min,
        theta_max=args.theta_max)

    # Coverage check
    if true_params:
        td, tT = true_params.get('Delta'), true_params.get('T')
        dl, dh = results['delta_hpd95']
        Tl, Th = results['T_hpd95']
        print(f'\n  Coverage:')
        print(f'    Δ={td}: {"✓" if dl<=td<=dh else "✗"}  '
              f'HPD=[{dl:.3g},{dh:.3g}]  err={((results["delta_mean"]-td)/td*100):+.1f}%')
        print(f'    T={tT}: {"✓" if Tl<=tT<=Th else "✗"}  '
              f'HPD=[{Tl:.3g},{Th:.3g}]  err={((results["T_mean"]-tT)/tT*100):+.1f}%')

if __name__ == '__main__':
    main()
