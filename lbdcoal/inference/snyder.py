"""
lbdcoal.inference.snyder — Snyder filter for the LBD coalescent (class API)
===========================================================================

Grid-based Bayesian filter (Parag & Pybus 2017) adapted to the LBD coalescent
(Crespo, Posada & Wiuf 2021). Given the coalescent times of one ultrametric
CellPhy maximum-likelihood tree, it evaluates the posterior of

  * 3D filter: (Delta, T, theta)                      — clean data
  * 5D filter: (Delta, T, theta, fADO, mSeqE)         — data with genotyping errors

on a discrete grid, in seconds, without MCMC. The 3D filter includes the
Jacobian theta^-(n-1) of the time calibration t_model = t_ML / theta and the
grid-cell volumes, so its posterior is a proper discretisation of the
continuous posterior. The computations live in lbdcoal.inference.snyder_core;
this module wraps them in a small object-oriented API.

Quick start
-----------
    from lbdcoal.inference.snyder import run_snyder

    # 3D filter on a CellPhy GT16JC+FE tree (recommended for clean data)
    res = run_snyder("data.phy", tree_path="data.raxml.bestTree", m_theta=60)
    print(res)

    # 5D filter for data with allelic dropout and sequencing errors.
    # n_inv must be the OBSERVED number of invariant sites (nInvobs).
    res = run_snyder("data.phy", tree_path="data.raxml.bestTree", n_inv=79,
                     m_theta=40, m_fADO=10, m_mSeqE=10)

The tree should come from CellPhy with the GT16JC+FE model (with an
ascertainment correction for variable-only alignments): with the default
GT16+FO model the ultrametrised node heights are inflated with depth.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from lbdcoal.inference.snyder_core import (   # noqa: F401  (re-exported)
    run_snyder as _run_snyder,
    snyder_filter,
    snyder_filter_3d,
    snyder_filter_5d,
    posterior_stats,
    posterior_stats_3d,
    posterior_stats_5d,
    jc16_distance_matrix,
    upgma_coalescent_times,
    newick_coalescent_times,
    lbd_Lambda_np,
    lbd_lambda_rate_np,
    log_prior_delta_np,
    log_prior_T_np,
)


def _pair(x):
    return tuple(float(v) for v in x) if x is not None else None


@dataclass
class SnyderResult:
    """Posterior summaries from the Snyder filter.

    Means are posterior means (MMSE); intervals are 95% highest posterior
    density (HPD) intervals of the marginal posteriors on the grid.
    """
    delta_mean: float = 0.0
    T_mean: float = 0.0
    delta_hpd95: tuple = (0.0, 0.0)
    T_hpd95: tuple = (0.0, 0.0)
    deltaT_mean: float = 0.0
    theta_mean: Optional[float] = None
    theta_hpd95: Optional[tuple] = None
    fADO_mean: Optional[float] = None
    fADO_hpd95: Optional[tuple] = None
    mSeqE_mean: Optional[float] = None
    mSeqE_hpd95: Optional[tuple] = None
    delta_samples: Optional[np.ndarray] = None
    T_samples: Optional[np.ndarray] = None
    theta_samples: Optional[np.ndarray] = None
    filter_mode: str = ''
    tree_method: str = ''
    tmrca: float = 0.0
    n_taxa: int = 0
    n_sites: int = 0
    n_inv: int = 0
    filter_time_s: float = 0.0
    wall_time_s: float = 0.0
    phy: str = ''

    def in_hpd(self, true_delta: float | None = None,
               true_T: float | None = None) -> dict:
        """Coverage flags: is each true value inside its 95% HPD interval?"""
        out = {}
        if true_delta is not None:
            out['delta'] = self.delta_hpd95[0] <= true_delta <= self.delta_hpd95[1]
        if true_T is not None:
            out['T'] = self.T_hpd95[0] <= true_T <= self.T_hpd95[1]
        return out

    def to_dict(self) -> dict:
        """Scalar summaries (no posterior samples), e.g. for a CSV row."""
        d = {}
        for k, v in self.__dict__.items():
            if k.endswith('_samples'):
                continue
            if isinstance(v, tuple):
                d[k + '_lo'], d[k + '_hi'] = v
            else:
                d[k] = v
        return d

    def __str__(self) -> str:
        lines = [f'Snyder posterior ({self.filter_mode}, {self.filter_time_s:.2f} s)',
                 f'  Delta: mean={self.delta_mean:.4g}  95% HPD=[{self.delta_hpd95[0]:.4g}, {self.delta_hpd95[1]:.4g}]',
                 f'  T:     mean={self.T_mean:.4g}  95% HPD=[{self.T_hpd95[0]:.4g}, {self.T_hpd95[1]:.4g}]']
        for name, m, h in (('theta', self.theta_mean, self.theta_hpd95),
                           ('fADO', self.fADO_mean, self.fADO_hpd95),
                           ('mSeqE', self.mSeqE_mean, self.mSeqE_hpd95)):
            if m is not None and h is not None:
                lines.append(f'  {name + ":":6s} mean={m:.4g}  95% HPD=[{h[0]:.4g}, {h[1]:.4g}]')
        return '\n'.join(lines)


def _dict_to_result(d: dict) -> SnyderResult:
    return SnyderResult(
        delta_mean=float(d['delta_mean']),
        T_mean=float(d['T_mean']),
        delta_hpd95=_pair(d['delta_hpd95']),
        T_hpd95=_pair(d['T_hpd95']),
        deltaT_mean=float(d['deltaT_mean']),
        theta_mean=d.get('theta_mean'),
        theta_hpd95=_pair(d.get('theta_hpd95')),
        fADO_mean=d.get('fADO_mean'),
        fADO_hpd95=_pair(d.get('fADO_hpd95')),
        mSeqE_mean=d.get('mSeqE_mean'),
        mSeqE_hpd95=_pair(d.get('mSeqE_hpd95')),
        delta_samples=d.get('delta_samples'),
        T_samples=d.get('T_samples'),
        theta_samples=d.get('theta_samples'),
        filter_mode=str(d.get('filter_mode', '')),
        tree_method=str(d.get('tree_method', '')),
        tmrca=float(d.get('tmrca_input', 0.0)),
        n_taxa=int(d.get('n_taxa', 0)),
        n_sites=int(d.get('n_sites', 0)),
        n_inv=int(d.get('n_inv', 0)),
        filter_time_s=float(d.get('filter_time_s', 0.0)),
        wall_time_s=float(d.get('wall_time_s', 0.0)),
        phy=str(d.get('phy', '')),
    )


class SnyderFilter:
    """Snyder filter with fixed settings, applied to one or many datasets.

    Parameters
    ----------
    n_inv      : number of invariant sites not in the alignment. For data with
                 genotyping errors use the OBSERVED count (nInvobs). Only the
                 5D filter uses it.
    m_delta, m_T, m_theta : grid sizes. m_theta = 0 gives the 2D filter on
                 pre-calibrated times; m_theta > 0 the 3D filter (recommended).
    m_fADO, m_mSeqE : grid sizes for the error rates; both > 0 (with
                 m_theta > 0) give the 5D filter.
    **kwargs   : other arguments of snyder_core.run_snyder (delta_min,
                 delta_max, theta_min, theta_max, delta_rate, ...).
    """

    def __init__(self, n_inv: int = 0, m_delta: int = 200, m_T: int = 200,
                 m_theta: int = 60, m_fADO: int = 0, m_mSeqE: int = 0,
                 **kwargs):
        self.n_inv = int(n_inv)
        self.settings = dict(m_delta=m_delta, m_T=m_T, m_theta=m_theta,
                             m_fADO=m_fADO, m_mSeqE=m_mSeqE, **kwargs)

    def fit_from_file(self, phy_path: str, tree_path: str | None = None,
                      n_inv: int | None = None, verbose: bool = False,
                      output_dir: str | None = None) -> SnyderResult:
        """Run the filter on one PHYLIP file (and its CellPhy tree)."""
        raw = _run_snyder(str(phy_path),
                          n_inv=self.n_inv if n_inv is None else int(n_inv),
                          tree_path=tree_path, verbose=verbose,
                          output_dir=output_dir, **self.settings)
        return _dict_to_result(raw)


def run_snyder(phy_path: str, tree_path: str | None = None, n_inv: int = 0,
               m_theta: int = 60, verbose: bool = False,
               **kwargs) -> SnyderResult:
    """Functional form of SnyderFilter(...).fit_from_file(...)."""
    return SnyderFilter(n_inv=n_inv, m_theta=m_theta, **kwargs).fit_from_file(
        phy_path, tree_path=tree_path, verbose=verbose)


def run_snyder_batch(phy_dir: str, tree_dir: str | None = None,
                     pattern: str = '*.phy', csv_path: str | None = None,
                     observed_counts: bool = True, verbose: bool = False,
                     **kwargs) -> list[SnyderResult]:
    """Run the filter on every PHYLIP file in a directory.

    The tree for <stem>.phy is looked up as <tree_dir>/<stem>.raxml.bestTree.
    n_inv is read from the file name (nInvobs when observed_counts is True and
    the name contains it, otherwise nInv). Results are optionally written to
    csv_path, one row per dataset.
    """
    from lbdcoal.io.phylip import parse_params_from_filename

    results, rows = [], []
    for phy in sorted(Path(phy_dir).glob(pattern)):
        p = parse_params_from_filename(str(phy))
        n_inv = p.get('nInvobs') if observed_counts and 'nInvobs' in p else p.get('nInv', 0)
        tree = None
        if tree_dir:
            cand = Path(tree_dir) / f'{phy.stem}.raxml.bestTree'
            tree = str(cand) if cand.exists() else None
        res = run_snyder(str(phy), tree_path=tree, n_inv=int(n_inv or 0),
                         verbose=verbose, **kwargs)
        results.append(res)
        row = res.to_dict()
        if 'Delta' in p and 'T' in p:
            row.update(true_Delta=p['Delta'], true_T=p['T'],
                       **{f'{k}_in_hpd': v for k, v in
                          res.in_hpd(p['Delta'], p['T']).items()})
        rows.append(row)
    if csv_path and rows:
        keys = sorted({k for r in rows for k in r})
        with open(csv_path, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
    return results
