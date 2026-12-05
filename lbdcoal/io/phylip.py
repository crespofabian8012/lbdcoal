"""
lbdcoal.io.phylip — PHYLIP file I/O for single-cell sequencing data
====================================================================
"""
import numpy as np
from pathlib import Path

IUPAC_MAP = {
    'A': 1, 'C': 2, 'G': 3, 'T': 4,
    'M': 5, 'R': 6, 'W': 7, 'S': 8, 'Y': 9, 'K': 10,
    'N': 0, '-': 0, '?': 0,
}


def read_phylip(path: str):
    """
    Read a PHYLIP-format alignment of IUPAC diploid genotype codes.

    Parameters
    ----------
    path : str
        Path to .phy file.

    Returns
    -------
    names    : list[str]          taxon names
    seqs_int : np.ndarray[int32]  (n_taxa, n_sites) integer IUPAC codes
    n_taxa   : int
    n_sites  : int
    """
    lines = [l.strip() for l in open(path) if l.strip()]
    n_taxa, n_sites = map(int, lines[0].split()[:2])
    names, seqs = [], []
    for l in lines[1:n_taxa + 1]:
        parts = l.split(None, 1)
        names.append(parts[0])
        seqs.append(parts[1].replace(' ', ''))
    seqs_int = np.array([[IUPAC_MAP.get(c, 0) for c in s] for s in seqs],
                        dtype=np.int32)
    return names, seqs_int, n_taxa, n_sites


def parse_params_from_filename(path: str) -> dict:
    """
    Extract simulation parameters from a filename like
    true_hap_Delta=20.000_T=0.098_..._nInv=405_....phy

    For datasets with genotyping errors the observed counts nSobs and nInvobs
    are what an analysis of real data would see; use them, not nS / nInv.
    """
    import re
    name = Path(path).name
    params = {}
    for key in ('Delta', 'T', 'theta', 'nMU', 'n', 'nS', 'nInv', 'fADO',
                'mSeqE', 'vSeqE', 'nSobs', 'nInvobs'):
        m = re.search(rf'(?:^|_){key}=([\d.]+)', name)
        if m:
            params[key] = float(m.group(1))
    return params
