"""Shared helpers: a small simulator of LBD genealogies and GT16 genotypes."""
import numpy as np
import pytest

from lbdcoal.coalescent.lbd import sample_next_coal_time
from lbdcoal.likelihood.gt16 import gtjc16_pmatrix

# ordered GT16 states -> unphased IUPAC genotype codes used in the PHYLIP files
STATE_TO_IUPAC = ['A', 'C', 'G', 'T', 'M', 'R', 'W', 'S', 'Y', 'K',
                  'M', 'R', 'W', 'S', 'Y', 'K']


def simulate_genealogy(n, delta, T, rng, K=0.8):
    """Random LBD genealogy: returns (heights of internal nodes, merges).

    merges[j] = (child_a, child_b, new_node); tips are 0..n-1."""
    active = list(range(n))
    t, nxt, heights, merges = 0.0, n, {i: 0.0 for i in range(n)}, []
    while len(active) > 1:
        t = sample_next_coal_time(t, T, delta, K, len(active), rng)
        a, b = rng.choice(len(active), 2, replace=False)
        ca, cb = active[a], active[b]
        merges.append((ca, cb, nxt))
        heights[nxt] = t
        active = [x for x in active if x not in (ca, cb)] + [nxt]
        nxt += 1
    return heights, merges


def simulate_gt16(heights, merges, n, n_sites, theta, rng):
    """Simulate ordered GT16 states down the genealogy (root uniform)."""
    root = merges[-1][2]
    states = {root: rng.integers(0, 16, n_sites)}
    children = {m[2]: (m[0], m[1]) for m in merges}
    stack = [root]
    while stack:
        node = stack.pop()
        if node not in children:
            continue
        for ch in children[node]:
            P = gtjc16_pmatrix(heights[node] - heights[ch], theta)
            cum = np.cumsum(P[states[node]], axis=1)
            u = rng.random(n_sites)[:, None]
            states[ch] = (u > cum).sum(axis=1).clip(0, 15)
            stack.append(ch)
    return np.array([states[i] for i in range(n)])


def to_newick(heights, merges, n, theta):
    """Ultrametric Newick with branch lengths theta * model time."""
    sub = {i: f'cell{i}' for i in range(n)}
    for a, b, p in merges:
        la = theta * (heights[p] - heights[a])
        lb = theta * (heights[p] - heights[b])
        sub[p] = f'({sub[a]}:{la:.10f},{sub[b]}:{lb:.10f})'
    return sub[merges[-1][2]] + ';'


def write_phylip(path, states, variable_only=True):
    codes = np.array(STATE_TO_IUPAC)[states]
    if variable_only:
        keep = [j for j in range(codes.shape[1]) if len(set(codes[:, j])) > 1]
        codes = codes[:, keep]
    n, m = codes.shape
    with open(path, 'w') as fh:
        fh.write(f'{n} {m}\n')
        for i in range(n):
            fh.write(f'cell{i} ' + ''.join(codes[i]) + '\n')
    return m


@pytest.fixture
def rng():
    return np.random.default_rng(20261203)
