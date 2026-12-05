"""The inner SMC returns an unbiased estimate of p(data | Delta, T, theta).

For three cells the exact marginal likelihood is a two-dimensional integral
over the coalescent times (and a sum over the three topologies), computed here
by quadrature in the Kingman time scale, where the waiting times are
exponential."""
import numpy as np

from lbdcoal.coalescent.lbd import kingman_to_model_time
from lbdcoal.likelihood.gt16 import gtjc16_pmatrix
from lbdcoal.likelihood.smc_fast import run_inner_smc_fast

TIP = {1: [0], 2: [1], 3: [2], 4: [3], 5: [4, 10], 6: [5, 11], 7: [6, 12],
       8: [7, 13], 9: [8, 14], 10: [9, 15]}


def tip_vectors(codes):
    X = np.zeros((16, len(codes)))
    for s, c in enumerate(codes):
        X[TIP[int(c)], s] = 1.0
    return X


def exact_log_Z(seqs, delta, T, theta, n_inv, n_grid=120):
    tips = [tip_vectors(s) for s in seqs]
    if n_inv:
        const = np.zeros((16, n_inv)); const[0] = 1.0
        tips = [np.hstack([x, const]) for x in tips]
    u = (np.arange(n_grid) + 0.5) / n_grid
    V1 = -np.log1p(-u) / 3.0            # first event: rate C(3,2) = 3
    D = -np.log1p(-u)                   # second event: rate 1
    t1 = np.array([kingman_to_model_time(v, T, delta) for v in V1])
    logs = []
    for i in range(n_grid):
        P1 = gtjc16_pmatrix(t1[i], theta)
        for k in range(n_grid):
            t2 = kingman_to_model_time(V1[i] + D[k], T, delta)
            P2 = gtjc16_pmatrix(t2, theta)
            P21 = gtjc16_pmatrix(t2 - t1[i], theta)
            tot = 0.0
            for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                inner = P21 @ ((P1 @ tips[a]) * (P1 @ tips[b]))
                site = (inner * (P2 @ tips[c])).sum(axis=0) / 16.0
                tot += np.exp(np.log(site).sum()) / 3.0
            logs.append(tot)
    return np.log(np.mean(logs))


def test_inner_smc_unbiased():
    rng = np.random.default_rng(7)
    seqs = rng.integers(1, 11, size=(3, 12)).astype(np.int32)
    seqs[:, :6] = seqs[0, :6]          # some shared genotypes
    delta, T, theta, n_inv = 4.0, 0.8, 1.0, 5
    ref = exact_log_Z(seqs, delta, T, theta, n_inv)
    w = np.ones(seqs.shape[1])
    est = np.array([run_inner_smc_fast(seqs, w, delta, T, theta, 0.8,
                                       n_particles=40, n_inv=n_inv, rng=rng)
                    for _ in range(400)])
    ratio = np.exp(est - ref)
    se = ratio.std(ddof=1) / np.sqrt(len(ratio))
    assert abs(ratio.mean() - 1.0) < 4 * se + 0.01, (ratio.mean(), se)
