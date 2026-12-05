"""LBD coalescent: intensity, rate, sampler of T, priors."""
import numpy as np
import pytest
from scipy import integrate, stats

from lbdcoal.coalescent.lbd import (Fmodel, log_coal_rate, log_lambda,
                                    kingman_to_model_time, sample_T_origin,
                                    sample_next_coal_time)
from lbdcoal.coalescent.priors import log_prior_T, log_prior_delta


@pytest.mark.parametrize('delta,T', [(0.5, 2.0), (5.0, 0.6), (40.0, 0.15)])
def test_rate_is_derivative_of_intensity(delta, T):
    for frac in (0.1, 0.4, 0.8):
        t = frac * T
        h = 1e-7 * T
        num = (Fmodel(t + h, T, delta) - Fmodel(t - h, T, delta)) / (2 * h)
        assert np.exp(log_coal_rate(t, T, delta)) == pytest.approx(num, rel=1e-5)
        # rate = 2 / h(t) with h = exp(log_lambda)
        assert np.exp(log_coal_rate(t, T, delta)) == pytest.approx(
            2.0 / np.exp(log_lambda(t, T, delta)), rel=1e-12)


def test_intensity_boundaries():
    assert Fmodel(0.0, 1.0, 3.0) == 0.0
    assert np.isinf(Fmodel(1.0, 1.0, 3.0))
    t = kingman_to_model_time(0.7, 1.0, 3.0)
    assert Fmodel(t, 1.0, 3.0) == pytest.approx(0.7, rel=1e-8)


@pytest.mark.parametrize('delta', [1.0, 5.0, 20.0])
def test_T_prior_density_normalised(delta):
    val, _ = integrate.quad(lambda T: np.exp(log_prior_T(T, delta)), 0, np.inf,
                            limit=200)
    assert val == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize('delta', [0.5, 5.0, 20.0])
def test_T_sampler_matches_prior(delta):
    """Probability integral transform F(T) is uniform (KS test)."""
    rng = np.random.default_rng(1)
    T = np.array([sample_T_origin(delta, rng) for _ in range(20000)])
    u = np.exp(-delta / np.expm1(delta * T))
    assert stats.kstest(u, 'uniform').pvalue > 1e-3


def test_delta_prior():
    assert np.exp(log_prior_delta(0.0 + 1e-12)) == pytest.approx(0.05, rel=1e-6)
    assert log_prior_delta(-1.0) == -np.inf


def test_coalescent_times_follow_kingman_in_intensity_scale():
    """With 2 lineages, Lambda(t_coal) ~ Exp(1)."""
    rng = np.random.default_rng(2)
    delta, T = 8.0, 0.5
    v = [Fmodel(sample_next_coal_time(0.0, T, delta, 0.8, 2, rng), T, delta)
         for _ in range(4000)]
    assert stats.kstest(v, 'expon').pvalue > 1e-3
