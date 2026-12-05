"""
lbdcoal.coalescent.priors
=========================
Priors on the LBD parameters shared by the inference methods.

    Delta ~ Exponential(rate)          (default rate 0.05, mean 20)
    T | Delta ~ LBD marginal of the time of origin:
        P(T <= t | Delta) = exp(-Delta / (exp(Delta t) - 1)),
    with density
        log f(T | Delta) = 2 log Delta - Delta T - 2 log(1 - e^{-Delta T})
                           - Delta e^{-Delta T} / (1 - e^{-Delta T}).
    This is the density of lbdcoal.coalescent.lbd.sample_T_origin.
"""
import numpy as np


def log_prior_delta(d, rate=0.05):
    """log density of Delta ~ Exponential(rate)."""
    return np.log(rate) - rate * d if d > 0 else -np.inf


def log_prior_T(T, delta):
    """log density of the LBD time of origin T given Delta."""
    if T <= 0:
        return -np.inf
    e = np.exp(-delta * T)
    om = 1.0 - e
    if om <= 0:
        return -np.inf
    return 2 * np.log(delta) - delta * T - 2 * np.log(om) - delta * e / om


def gelman_rubin(chains):
    """Gelman-Rubin R-hat for a list of 1-D chains."""
    if len(chains) < 2:
        return float('nan')
    n = min(len(c) for c in chains)
    chains = [np.asarray(c[:n]) for c in chains]
    chain_means = np.array([c.mean() for c in chains])
    B = n * np.var(chain_means, ddof=1)
    W = np.mean([np.var(c, ddof=1) for c in chains])
    if W == 0:
        return float('nan')
    var_hat = (n - 1) / n * W + B / n
    return float(np.sqrt(var_hat / W))
