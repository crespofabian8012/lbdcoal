"""The VIPR variational density over ultrametric trees integrates to one."""
import numpy as np
import pytest

tf = pytest.importorskip('tensorflow')
from lbdcoal.inference.vipr_tf import vipr_log_q_tree_tf  # noqa: E402


def test_tree_density_integrates_to_one():
    rng = np.random.default_rng(3)
    T = 1.0
    mu = tf.constant(rng.normal(0, 1, 3), tf.float64)        # pairs 01, 02, 12
    sig = tf.constant(rng.uniform(0.4, 1.2, 3), tf.float64)
    Tt = tf.constant(T, tf.float64)
    # midpoint grid in logit(t / T)
    n = 60
    z = np.linspace(-9, 9, n + 1)
    zc = 0.5 * (z[1:] + z[:-1]); dz = z[1] - z[0]
    t = T / (1 + np.exp(-zc)); jac = t * (1 - t / T) * dz
    total = 0.0
    for k in range(3):                       # pair that merges first
        others = [p for p in range(3) if p != k]
        merges = [(0, 1, k), (3, 2, others[0])]
        cross = [[k], others]
        for i in range(n):
            for j in range(i + 1, n):
                tp = np.full(3, 0.999 * T)
                tp[k], tp[others[0]] = t[i], t[j]
                lq = vipr_log_q_tree_tf(merges, cross, tf.constant(tp, tf.float64),
                                        mu, sig, Tt)
                total += np.exp(float(lq)) * jac[i] * jac[j]
    assert total == pytest.approx(1.0, abs=0.02)
