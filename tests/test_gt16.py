"""GTJC16 transition matrix: stochastic, symmetric, correct one-allele structure."""
import numpy as np
import pytest

from lbdcoal.likelihood.gt16 import gtjc16_entries, gtjc16_pmatrix, _C_MASK
from lbdcoal.likelihood.smc_fast import gtjc16_pmatrix_batch

STATES = ['AA', 'CC', 'GG', 'TT', 'AC', 'AG', 'AT', 'CG', 'CT', 'GT',
          'CA', 'GA', 'TA', 'GC', 'TC', 'TG']


@pytest.mark.parametrize('t', [0.0, 0.01, 0.3, 1.0, 5.0, 50.0])
def test_rows_sum_to_one(t):
    P = gtjc16_pmatrix(t, 1.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(P, P.T)
    d, c, b = gtjc16_entries(t)
    assert d + 6 * c + 9 * b == pytest.approx(1.0, abs=1e-12)


def test_neighbour_structure():
    """c-entries are exactly the genotypes differing in one allele."""
    for i, si in enumerate(STATES):
        for j, sj in enumerate(STATES):
            n_diff = (si[0] != sj[0]) + (si[1] != sj[1])
            assert _C_MASK[i, j] == (n_diff == 1)


def test_matches_product_of_two_jc_alleles():
    """Genotype matrix = Kronecker product of two JC allele matrices,
    each allele mutating at rate theta/2."""
    t, theta = 0.7, 1.3
    a = theta / 2 * t
    e = np.exp(-4 * a / 3)
    J = np.full((4, 4), (1 - e) / 4) + np.eye(4) * e
    base = 'ACGT'
    P = gtjc16_pmatrix(t, theta)
    for i, si in enumerate(STATES):
        for j, sj in enumerate(STATES):
            want = J[base.index(si[0]), base.index(sj[0])] * \
                   J[base.index(si[1]), base.index(sj[1])]
            assert P[i, j] == pytest.approx(want, rel=1e-12)


def test_batch_matches_scalar():
    bl = np.array([0.0, 0.2, 1.5])
    Pb = gtjc16_pmatrix_batch(bl, 0.8)
    for k, b in enumerate(bl):
        assert np.allclose(Pb[k], gtjc16_pmatrix(b, 0.8), atol=1e-14)


def test_genotype_rate_is_theta():
    """Total rate of leaving a genotype is theta (allele rate theta/2)."""
    h, theta = 1e-6, 2.0
    P = gtjc16_pmatrix(h, theta)
    assert (1 - P[0, 0]) / h == pytest.approx(theta, rel=1e-4)
