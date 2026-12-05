"""
lbdcoal — Bayesian inference for the Limit Birth-Death (LBD) coalescent
=======================================================================

Estimate the scaled growth rate Delta and the time of origin T of a tumour
from diploid (GT16) single-cell DNA sequencing data, under the LBD coalescent
of Crespo, Posada & Wiuf (2021).

Methods
-------
    lbdcoal.inference.snyder    Snyder filter on a CellPhy tree: 3D (Delta, T, theta)
                                and 5D (+ allelic dropout and sequencing error);
                                seconds per dataset
    lbdcoal.inference.smc2      SMC^2 with a tempered pseudo-marginal sampler
    lbdcoal.inference.vipr_tf   VIPR variational inference (TensorFlow)
    lbdcoal.inference.beast_xml BEAST2 XML for the lbdcoala package (LBD tree prior,
                                GT16 likelihood with the invariant sites appended)
    lbdcoal.inference.cellphy   CellPhy (raxml-ng-cellphy) maximum-likelihood trees

Batch drivers (python -m lbdcoal.batch.<name> --help):
    snyder, smc2, vipr, beast, cellphy

Quick start
-----------
    from lbdcoal import run_snyder, read_phylip

    res = run_snyder("data.phy", tree_path="data.raxml.bestTree", m_theta=60)
    print(res)
"""

__version__ = "0.3.1"
__author__ = "Fausto F. Crespo"

from lbdcoal.io.phylip import read_phylip, parse_params_from_filename
from lbdcoal.inference.snyder import (
    SnyderFilter,
    SnyderResult,
    run_snyder,
    run_snyder_batch,
)

__all__ = [
    "read_phylip",
    "parse_params_from_filename",
    "SnyderFilter",
    "SnyderResult",
    "run_snyder",
    "run_snyder_batch",
]
