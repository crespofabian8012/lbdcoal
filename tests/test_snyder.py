"""Snyder 3D filter: proper posterior, calibrated intervals, end-to-end run."""
import numpy as np
import pytest

from lbdcoal.coalescent.lbd import sample_T_origin
from lbdcoal.inference.snyder_core import (snyder_filter_3d, posterior_stats_3d,
                                           newick_coalescent_times)
from lbdcoal import run_snyder, SnyderResult
from conftest import simulate_genealogy, simulate_gt16, to_newick, write_phylip


def _grids(coal):
    tm = coal.max()
    return (np.geomspace(0.5, 300, 60), np.geomspace(0.3 * tm, 8 * tm, 60),
            np.geomspace(0.3, 3.0, 30))


def test_posterior_is_normalised(rng):
    h, m = simulate_genealogy(15, 10.0, 0.4, rng)
    coal = np.sort([h[x[2]] for x in m])
    dg, tg, thg = _grids(coal)
    post = snyder_filter_3d(coal, 15, 500, 500, dg, tg, thg)
    assert post.shape == (60, 60, 30)
    assert np.all(np.isfinite(post)) and post.min() >= 0
    assert post.sum() == pytest.approx(1.0, abs=1e-9)


def test_intervals_are_calibrated_on_prior_draws():
    """Truth drawn from the prior should fall in the 95% HPD most of the time."""
    rng = np.random.default_rng(11)
    hit_d = hit_T = 0
    n_rep = 30
    for _ in range(n_rep):
        delta = 0.5 + rng.exponential(20.0)
        T = sample_T_origin(delta, rng)
        h, m = simulate_genealogy(16, delta, T, rng)
        coal = np.sort([h[x[2]] for x in m])        # theta = 1
        dg, tg, thg = _grids(coal)
        post = snyder_filter_3d(coal, 16, 500, 500, dg, tg, thg)
        st = posterior_stats_3d(post, dg, tg, thg, rng=rng)
        hit_d += st['delta_hpd95'][0] <= delta <= st['delta_hpd95'][1]
        hit_T += st['T_hpd95'][0] <= T <= st['T_hpd95'][1]
    assert hit_d >= 0.75 * n_rep and hit_T >= 0.75 * n_rep, (hit_d, hit_T)


def test_end_to_end_with_tree_file(tmp_path, rng):
    n, delta, T = 14, 8.0, 0.35
    h, m = simulate_genealogy(n, delta, T, rng)
    states = simulate_gt16(h, m, n, 1500, 1.0, rng)
    phy = tmp_path / 'sim.phy'
    write_phylip(phy, states)
    tree = tmp_path / 'sim.raxml.bestTree'
    tree.write_text(to_newick(h, m, n, 1.0))
    times = newick_coalescent_times(str(tree))
    assert np.allclose(times, np.sort([h[x[2]] for x in m]), rtol=1e-6)
    res = run_snyder(str(phy), tree_path=str(tree), m_theta=30,
                     m_delta=80, m_T=80)
    assert isinstance(res, SnyderResult)
    assert res.delta_hpd95[0] < res.delta_mean < res.delta_hpd95[1]
    assert res.T_hpd95[0] < res.T_mean < res.T_hpd95[1]
    assert res.theta_mean is not None and 0.2 < res.theta_mean < 5
