"""SMC^2 runs end to end on a tiny dataset and returns a posterior."""
import numpy as np

from lbdcoal.inference.smc2 import run_smc2
from conftest import simulate_genealogy, simulate_gt16, STATE_TO_IUPAC

CODE = {c: i for i, c in enumerate(['N', 'A', 'C', 'G', 'T', 'M', 'R', 'W',
                                    'S', 'Y', 'K'])}


def test_smc2_smoke(rng):
    h, m = simulate_genealogy(5, 6.0, 0.5, rng)
    st = simulate_gt16(h, m, 5, 200, 1.0, rng)
    codes = np.vectorize(lambda s: CODE[STATE_TO_IUPAC[s]])(st).astype(np.int32)
    var = [j for j in range(codes.shape[1]) if len(set(codes[:, j])) > 1]
    seqs = codes[:, var]
    res = run_smc2(seqs, np.ones(seqs.shape[1]), N=24, M=10,
                   n_inv=200 - len(var), n_beta=4, n_workers=1, n_mcmc=1,
                   n_final_mcmc=1)
    assert np.isfinite(res['delta_mean']) and np.isfinite(res['T_mean'])
    lo, hi = res['delta_hpd95']
    assert lo <= res['delta_mean'] <= hi
