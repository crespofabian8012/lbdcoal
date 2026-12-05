"""PHYLIP reading, filename parsing and BEAST2 XML generation."""
import re
import subprocess
import sys

import numpy as np

from lbdcoal.io.phylip import read_phylip, parse_params_from_filename
from conftest import simulate_genealogy, simulate_gt16, write_phylip


def test_read_phylip(tmp_path):
    p = tmp_path / 'x.phy'
    p.write_text('3 4\na ACMN\nb AC-K\nc GTYR\n')
    names, seqs, n, m = read_phylip(str(p))
    assert names == ['a', 'b', 'c'] and (n, m) == (3, 4)
    assert seqs.tolist() == [[1, 2, 5, 0], [1, 2, 0, 10], [3, 4, 9, 6]]


def test_parse_observed_counts():
    f = ('true_hap_Delta=32.723_T=0.139_theta=1.000_nMU=0.765_n=20_nS=529_'
         'nInv=471_fADO=0.050_mSeqE=0.010_vSeqE=0.001_nSobs=752_nInvobs=248_0007.phy')
    p = parse_params_from_filename(f)
    assert p['Delta'] == 32.723 and p['T'] == 0.139 and p['n'] == 20
    assert p['nInv'] == 471 and p['nInvobs'] == 248 and p['nSobs'] == 752
    assert p['fADO'] == 0.05 and p['mSeqE'] == 0.01


def test_beast_xml_appends_invariant_sites(tmp_path, rng):
    h, m = simulate_genealogy(8, 5.0, 0.6, rng)
    st = simulate_gt16(h, m, 8, 300, 1.0, rng)
    phy = tmp_path / 'd.phy'
    n_var = write_phylip(phy, st)
    out = tmp_path / 'd.xml'
    subprocess.run([sys.executable, '-m', 'lbdcoal.inference.beast_xml',
                    '--phy', str(phy), '--n-inv', '37', '--output', str(out)],
                   check=True, capture_output=True)
    xml = out.read_text()
    seqs = re.findall(r'<sequence [^>]*value="([^"]+)"', xml)
    assert len(seqs) == 8
    assert {len(s) for s in seqs} == {n_var + 37}
    assert 'value="0.5"' in xml               # LBD popSize scaling
