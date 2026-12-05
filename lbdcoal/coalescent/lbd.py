"""
lbd_coalescent.py
=================
LBD (Limit Birth-Death) coalescent functions for the SMC.
Mirrors Population::LogLambda, Population::FmodelTstandard in C++.
"""
import numpy as np


def _H(t: float, T: float, delta: float, K: float = 0.8) -> float:
    """h(t) = exp(log_lambda(t)): LBD relative population size (the coalescent
    rate is 2 / h(t)). Mirrors Population::CalculateH."""
    if t >= T or t < 0:
        return 1e-300
    c = np.exp(-delta * T)
    d = 1.0 - c
    exp_dt = np.exp(delta * t)
    exp_neg = np.exp(-delta * (T - t))
    a_num = 1.0 - exp_neg
    if a_num <= 0:
        return 1e-300
    extra = 1.0 + (K/delta)*d*(exp_dt - 1.0)/a_num
    if extra <= 0:
        return 1e-300
    # H = (1-exp(-delta*(T-t)))^2 / exp(-delta*t) / (extra) × (some factor)
    # Computed via exp(log_lambda):
    ll = log_lambda(t, T, delta, K)
    return np.exp(ll) if ll > -700 else 1e-300


def log_lambda(t: float, T: float, delta: float, K: float = 0.8) -> float:
    """log h(t): log of the LBD relative population size at model time t.

    WARNING (name kept for backward compatibility): this is NOT the log of the
    coalescent rate. The pairwise coalescent rate is lambda(t) = 2 / h(t)
    = dFmodel/dt; use log_coal_rate() for log lambda(t).
    """
    if t >= T or t < 0:
        return -np.inf
    # Guard: for large delta*t, exp(delta*t) overflows float64 (>709)
    delta_t = min(delta * t, 700.0)
    delta_T = min(delta * T, 700.0)
    c = np.exp(-delta_T)
    d = 1.0 - c
    a = (K / delta) * d - c
    b = 1.0 - (K / delta) * d
    third = np.exp(delta_t)
    gap = delta * (T - t)
    gap = min(gap, 700.0)
    one_m_exp_gap = 1.0 - np.exp(-gap)
    if one_m_exp_gap <= 0 or c >= 1.0:
        return -np.inf
    above = 2.0 * np.log(one_m_exp_gap) - delta_t
    below = 2.0 * np.log(1.0 - c)
    inner = (K / delta) * d * (third - 1.0) / one_m_exp_gap
    if inner <= -1.0:
        return -np.inf
    extra = np.log1p(inner)
    return above - below + extra


def Fmodel(t: float, T: float, delta: float, K: float = 0.8) -> float:
    """Lambda(t): cumulative LBD coalescent intensity (standard time)."""
    if t <= 0:
        return 0.0
    if t >= T:
        return np.inf
    delta_T = min(delta * T, 700.0)
    delta_t = min(delta * t, 700.0)
    c = np.exp(-delta_T)
    d = 1.0 - c
    a = (K / delta) * d - c
    b = 1.0 - (K / delta) * d
    num = a * np.exp(delta_t) + b
    gap = min(delta * (T - t), 700.0)
    den = 1.0 - np.exp(-gap)
    if den <= 0 or num <= 0:
        return np.inf
    return (2.0 / K) * np.log(num / den)


def sample_next_coal_time(t_current: float, T: float, delta: float, K: float,
                          n_active: int, rng: np.random.Generator,
                          max_tries: int = 10000) -> float:
    """
    Sample the next coalescent time from the LBD coalescent prior,
    given n_active lineages currently alive at model time t_current.

    Converts t_current to Kingman standard time first, adds exponential
    increment in Kingman units, then converts back to model time.
    Mirrors Population::proposeNextCoalEventTime in C++.
    """
    rate_coalescent = n_active * (n_active - 1) / 2.0

    # Convert current model time → Kingman standard time
    V_current = Fmodel(t_current, T, delta, K) if t_current > 1e-12 else 0.0
    if not np.isfinite(V_current):
        return T * 0.9999

    for _ in range(max_tries):
        # Exponential waiting time in Kingman units
        u = rng.exponential(1.0 / rate_coalescent) if rate_coalescent > 0 else 1.0
        # Advance Kingman time, then convert back to model time
        V_new = V_current + u
        t_prop = kingman_to_model_time(V_new, T, delta, K)
        if t_current < t_prop < T:   # must be strictly forward in model time
            return t_prop

    return (t_current + T) * 0.5


def kingman_to_model_time(V: float, T: float, delta: float, K: float = 0.8) -> float:
    """Convert Kingman (standard) time V to model time t.

    Solves Λ(t) = V via BISECTION — guaranteed monotone convergence.
    Newton's method fails for large Δ (oscillates between 1e-10 and T).
    """
    if V <= 0:
        return 1e-10
    T_max = T * 0.9999

    # Check upper bound
    F_max = Fmodel(T_max, T, delta, K)
    if not np.isfinite(F_max) or V >= F_max:
        return T_max

    # Bisection: find t in [lo, hi] such that Λ(t) = V
    lo, hi = 1e-10, T_max
    for _ in range(80):   # 80 iterations → ~24 sig figs
        mid = (lo + hi) / 2.0
        Fm = Fmodel(mid, T, delta, K)
        if not np.isfinite(Fm):
            hi = mid
        elif Fm < V:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * T:
            break
    return (lo + hi) / 2.0


def sample_T_origin(delta: float, rng: np.random.Generator,
                    max_tries: int = 50000) -> float:
    """Exact draw of T from the LBD marginal f(T | Delta).

    With s = e^{-Delta T} / (1 - e^{-Delta T}),
        f(T | Delta) dT = Delta e^{-Delta s} ds,
    so s ~ Exp(Delta) and T = log(1 + 1/s) / Delta.

    FIX: the previous rejection sampler used Exp(Delta) as envelope without a
    bounding constant (accept with prob. min(1, f/g) although f/g exceeds 1),
    which drew T about 25% too small for Delta >= 5. `max_tries` is kept for
    backward compatibility and ignored.
    """
    s = rng.exponential(1.0 / delta)
    return float(np.log1p(1.0 / s) / delta)


def log_coal_rate(t: float, T: float, delta: float, K: float = 0.8) -> float:
    """log lambda(t) = log 2 - log h(t): log of the pairwise coalescent rate,
    equal to log dLambda/dt for Lambda = Fmodel."""
    lh = log_lambda(t, T, delta, K)
    return np.log(2.0) - lh if np.isfinite(lh) else -np.inf


# Clearer name for log_lambda (which returns log h(t), the relative population
# size, NOT the log coalescent rate; the rate is 2 / h(t)).
log_h = None  # set below

log_h = log_lambda
