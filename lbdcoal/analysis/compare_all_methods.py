
"""
compare_all_methods.py — Side-by-side comparison of all inference methods
=========================================================================

Reads batch summary CSVs from each method's output directory and produces:

  methods_comparison_delta.png   — Δ HPD bars, all methods × all datasets
  methods_comparison_T.png       — T_origin HPD bars, all methods × all datasets
  methods_comparison_combined.png— both panels in one figure
  methods_coverage_table.csv     — coverage summary per method

Usage
-----
  python -m lbdcoal.analysis.compare_all_methods \\
    --results-dir /path/to/Results/ \\
    --output      plots/

  # Or specify each method's CSV individually:
  python -m lbdcoal.analysis.compare_all_methods \\
    --smc2-csv   output_smc2/smc2_batch_summary.csv \\
    --beast-csv  output_beast/analysis/beast_batch_summary.csv \\
    --stan-csv   output_stan/stan_batch_analysis.csv \\
    --vipr-csv   output_vipr/vipr_batch_analysis.csv \\
    --snyder-csv output_snyder_3d/snyder_batch_summary.csv \\
    --output     plots/

Expected CSV columns per method
--------------------------------
  SMC2:   file, true_Delta, true_T, delta_mean, hpd95_lo, hpd95_hi, T_mean, T_hpd95_lo, T_hpd95_hi
          (smc2_batch_analysis.csv; falls back to ci90_* if no HPD columns)
  BEAST:  file, true_Delta, true_T, Delta_mean, Delta_lo95, Delta_hi95, T_mean, T_lo95, T_hi95
  Stan:   file, true_Delta, true_T, delta_mean, delta_lo95, delta_hi95, T_mean, T_lo95, T_hi95
  VIPR:   file, true_Delta|Delta, true_T|T, delta_mean, hpd95_lo, hpd95_hi, T_mean, T_hpd95_lo, T_hpd95_hi
          (vipr_batch_summary.csv has point estimates only -> coverage reported as n/a)
  Snyder: file, Delta, T, delta_mean, delta_lo95, delta_hi95, T_mean, T_lo95, T_hi95
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _PLOT = True
except ImportError:
    _PLOT = False
    print('WARNING: matplotlib not installed — pip install matplotlib')

# ── Method definitions (colours, column names) ───────────────────────────────

# One fixed colour + marker per method (identity, never coverage), used in every
# panel and every figure. Colours from a validated categorical palette:
# all-pairs colour-vision-deficiency separation dE >= 13 and normal-vision
# separation dE >= 16 (OKLab x100), so any two methods can be told apart even
# though their bars are interleaved. Markers give a second, colour-free cue.
# Misses are NOT recoloured: they keep the method colour and are drawn hollow
# with hatching. The true value is a black tick (no red, which would compete
# with the method colours).
METHODS = {
    'SMC²':          {'color': '#0f4a96', 'marker': 'o'},   # navy
    'BEAST2+ASC':    {'color': '#f2a600', 'marker': 's'},   # amber
    'Stan+CellPhy':  {'color': '#008a17', 'marker': '^'},   # green
    'VIPR-TF':       {'color': '#ee7fac', 'marker': 'D'},   # pink
    'Snyder 3D':     {'color': '#6a4ce2', 'marker': 'P'},   # violet
    'BEAST2 no ASC': {'color': '#7f7f7f', 'marker': 'v'},   # grey (optional)
}
TRUE_COLOR = '#000000'


def _draw_interval(ax, y, lo, hi, mn, in_ci, color, marker, h):
    """One method's interval on one dataset row.
    Covered: filled bar in the method colour. Missed: hollow, hatched bar with
    the method colour as edge, so the method stays identifiable."""
    if lo is not None and hi is not None and hi > lo:
        if in_ci:
            ax.barh(y, hi - lo, left=lo, height=h, color=color, alpha=0.55,
                    edgecolor=color, linewidth=0.8, zorder=2)
        else:
            ax.barh(y, hi - lo, left=lo, height=h, facecolor='white',
                    edgecolor=color, hatch='////', linewidth=1.0, zorder=2)
    if mn is not None:
        ax.plot(mn, y, marker=marker, color=color, ms=6, mec='white', mew=0.8,
                ls='none', zorder=4)


def _legend_handles(methods_present):
    from matplotlib.patches import Patch
    hs = []
    for m in methods_present:
        c = METHODS.get(m, {}).get('color', '#404040')
        mk = METHODS.get(m, {}).get('marker', 'o')
        hs.append(plt.Line2D([0], [0], marker=mk, color=c, mec='white', ms=8,
                             lw=6, alpha=1.0, label=m))
    hs.append(Patch(facecolor='#bbbbbb', alpha=0.55, label='interval covers truth'))
    hs.append(Patch(facecolor='white', edgecolor='#555555', hatch='////',
                    label='interval misses truth'))
    hs.append(plt.Line2D([0], [0], marker='|', color=TRUE_COLOR, ms=14, mew=2.5,
                         lw=0, label='true value'))
    return hs

# Column mapping: method → (file_col, true_d_col, true_T_col,
#                            d_mean, d_lo, d_hi, T_mean, T_lo, T_hi)
# Each entry also lists fallback column names (tried in order) for flexibility.
# Format: tuples of (primary, *fallbacks) for each position.
# Column candidates per field, tried in order (first column present in the CSV
# wins). Intervals are 95% for every method (HPD where the CSV has it), so the
# coverage numbers are comparable. If a CSV has no interval columns (e.g.
# vipr_batch_summary.csv, point estimates only) the interval is None and the
# method is reported as "n/a" instead of 0/10.
COL_MAP = {
    'SMC²': dict(
        file=['file'], true_d=['true_Delta', 'Delta'], true_T=['true_T', 'T'],
        d_mean=['delta_mean'], d_lo=['hpd95_lo', 'delta_lo95', 'ci90_lo', 'delta_lo90'],
        d_hi=['hpd95_hi', 'delta_hi95', 'ci90_hi', 'delta_hi90'],
        T_mean=['T_mean'], T_lo=['T_hpd95_lo', 'T_lo95', 'T_ci90_lo', 'T_lo90'],
        T_hi=['T_hpd95_hi', 'T_hi95', 'T_ci90_hi', 'T_hi90']),
    'BEAST2 no ASC': dict(
        file=['file'], true_d=['true_Delta', 'Delta'], true_T=['true_T', 'T'],
        d_mean=['Delta_mean'], d_lo=['Delta_lo95'], d_hi=['Delta_hi95'],
        T_mean=['T_origin_mean'], T_lo=['T_origin_lo95'], T_hi=['T_origin_hi95']),
    'BEAST2+ASC': dict(
        file=['file'], true_d=['true_Delta', 'Delta'], true_T=['true_T', 'T'],
        d_mean=['Delta_mean'], d_lo=['Delta_lo95'], d_hi=['Delta_hi95'],
        T_mean=['T_origin_mean'], T_lo=['T_origin_lo95'], T_hi=['T_origin_hi95']),
    'Stan+CellPhy': dict(
        file=['file'], true_d=['true_Delta', 'Delta'], true_T=['true_T', 'T'],
        d_mean=['delta_mean'], d_lo=['delta_lo95', 'hpd95_lo'], d_hi=['delta_hi95', 'hpd95_hi'],
        T_mean=['T_mean'], T_lo=['T_lo95', 'T_hpd95_lo'], T_hi=['T_hi95', 'T_hpd95_hi']),
    'VIPR-TF': dict(
        file=['file'], true_d=['true_Delta', 'Delta'], true_T=['true_T', 'T'],
        d_mean=['delta_mean'], d_lo=['hpd95_lo', 'delta_lo95'], d_hi=['hpd95_hi', 'delta_hi95'],
        T_mean=['T_mean'], T_lo=['T_hpd95_lo', 'T_lo95'], T_hi=['T_hpd95_hi', 'T_hi95']),
    'Snyder 3D': dict(
        file=['file'], true_d=['Delta', 'true_Delta'], true_T=['T', 'true_T'],
        d_mean=['delta_mean'], d_lo=['delta_lo95'], d_hi=['delta_hi95'],
        T_mean=['T_mean'], T_lo=['T_lo95'], T_hi=['T_hi95']),
}

def parse_true_params(filename: str) -> dict:
    p = {}
    for key in ('Delta', 'T', 'n'):
        m = re.search(rf'(?<![A-Za-z]){key}=([0-9]+(?:\.[0-9]+)?)', filename)
        if m:
            p[key] = float(m.group(1))
    return p

def _pick(row: dict, names: list, default=None):
    """Value of the first candidate column present (and non-empty) in row."""
    for n in names:
        v = row.get(n)
        if v not in (None, '', 'nan', 'NaN'):
            return v
    return default


def load_csv(path: str, method: str) -> list[dict]:
    """Load a batch summary CSV, normalise column names, return list of row dicts.

    FIX: the previous version looked for one fixed column name per field and
    silently used 0 when it was missing. The SMC² CSV has ci90_lo / hpd95_lo
    (not delta_lo90) and vipr_batch_summary.csv has no interval columns, so both
    intervals became [0, 0] and every dataset was counted as a miss (0/10).
    """
    rows = []
    if not path or not Path(path).exists():
        return rows
    cm = COL_MAP[method]
    with open(path) as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        used = {k: next((n for n in v if n in header), None) for k, v in cm.items()}
        missing = [k for k in ('d_lo', 'd_hi', 'T_lo', 'T_hi') if used[k] is None]
        print(f"  {method:14s} {Path(path).name}: columns {used}"
              + (f"  (no interval columns for {missing}: coverage n/a)" if missing else ""))
        for row in reader:
            try:
                fname = _pick(row, cm['file'], '')
                params = parse_true_params(fname)
                true_d = float(_pick(row, cm['true_d'], params.get('Delta', 0)) or 0)
                true_T = float(_pick(row, cm['true_T'], params.get('T', 0)) or 0)
                f_ = lambda k: (float(_pick(row, cm[k])) if _pick(row, cm[k]) is not None else None)
                dm, dlo, dhi = f_('d_mean'), f_('d_lo'), f_('d_hi')
                tm, tlo, thi = f_('T_mean'), f_('T_lo'), f_('T_hi')
                cov = lambda lo, hi, tv: (lo <= tv <= hi) if (lo is not None and hi is not None and tv > 0) else None
                rows.append({
                    'file': fname, 'true_d': true_d, 'true_T': true_T,
                    'd_mean': dm if dm is not None else float('nan'),
                    'd_lo': dlo, 'd_hi': dhi,
                    'T_mean': tm if tm is not None else float('nan'),
                    'T_lo': tlo, 'T_hi': thi,
                    'd_in_ci': cov(dlo, dhi, true_d),
                    'T_in_ci': cov(tlo, thi, true_T),
                })
            except (ValueError, KeyError) as e:
                print(f"    skipped row ({e})")
    # same dataset order for every method: sort by true Delta
    rows.sort(key=lambda r: (r['true_d'], r['true_T']))
    return rows


def coverage_str(rows: list, key: str) -> str:
    """'k/n' over rows with an interval, or 'n/a' when the CSV has no intervals."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return f"{sum(vals)}/{len(vals)}" if vals else "n/a"


def _short_label(fname: str) -> str:
    """Convert long filename to short dataset label."""
    m_d = re.search(r'Delta=([\d.]+)', fname)
    m_T = re.search(r'_T=([\d.]+)', fname)
    m_n = re.search(r'_n=(\d+)', fname)
    if m_d and m_T:
        label = f'Δ={float(m_d.group(1)):.3g}, T={float(m_T.group(1)):.3f}'
        if m_n:
            label += f', n={m_n.group(1)}'
        return label
    return Path(fname).stem[-30:]

def align_datasets(data: dict[str, list[dict]]) -> list[str]:
    """FIX: rows were matched across methods by their position in each CSV, so a
    CSV in a different order (or with a missing dataset) put estimates on the
    wrong row. Datasets are now matched by (true Delta, true T); each row gets
    its y position and the common labels are returned."""
    keys = {}
    for rows in data.values():
        for r in rows:
            k = (round(r['true_d'], 3), round(r['true_T'], 3))
            keys.setdefault(k, _short_label(r['file']))
    order = sorted(keys)
    pos = {k: i for i, k in enumerate(order)}
    for rows in data.values():
        for r in rows:
            r['y'] = pos[(round(r['true_d'], 3), round(r['true_T'], 3))]
    return [keys[k] for k in order]


def plot_comparison(data: dict[str, list[dict]],
                    param: str,
                    out_path: Path,
                    title_suffix: str = ''):
    """
    Horizontal bar chart: one row per dataset, one colour per method.
    param: 'delta' or 'T'
    """
    if not _PLOT:
        return

    # Collect dataset labels (from first available method)
    labels = align_datasets(data)
    n_datasets = len(labels)
    if n_datasets == 0:
        return

    methods_present = {m: rows for m, rows in data.items() if rows}
    n_methods = len(methods_present)
    if n_methods == 0:
        return

    fig, ax = plt.subplots(figsize=(14, max(6, n_datasets * 0.8 + 2)))

    height = 0.8 / n_methods
    offsets = np.linspace(-(n_methods-1)/2, (n_methods-1)/2, n_methods) * height

    for mi, (method, rows) in enumerate(methods_present.items()):
        color  = METHODS.get(method, {}).get('color', '#404040')
        marker = METHODS.get(method, {}).get('marker', 'o')

        for i, row in enumerate(rows):
            if param == 'delta':
                mn, lo, hi = row['d_mean'], row['d_lo'], row['d_hi']
                tv         = row['true_d']
                in_ci      = row['d_in_ci']
            else:
                mn, lo, hi = row['T_mean'], row['T_lo'], row['T_hi']
                tv         = row['true_T']
                in_ci      = row['T_in_ci']

            y = row['y'] + offsets[mi]
            _draw_interval(ax, y, lo, hi, mn, in_ci, color, marker, height*0.8)


    # Per-row true-value markers
    seen = {}
    for rows_ in methods_present.values():
        for row in rows_:
            seen[row['y']] = row['true_d'] if param == 'delta' else row['true_T']
    for yy, tv in seen.items():
        if tv > 0:
            ax.plot(tv, yy, '|', color=TRUE_COLOR, ms=16, mew=2.5, zorder=5)

    ax.set_yticks(range(n_datasets))
    ax.set_yticklabels(labels, fontsize=8)
    xlabel = 'Δ (scaled growth rate)' if param == 'delta' else 'T_origin'
    ax.set_xlabel(xlabel, fontsize=11)

    # Coverage annotation per method
    cov_lines = []
    for method, rows in methods_present.items():
        key = 'd_in_ci' if param == 'delta' else 'T_in_ci'
        cov_lines.append(f'{method}: {coverage_str(rows, key)}')
    cov_text = '   '.join(cov_lines)

    ax.set_title(f'{"Δ" if param=="delta" else "T_origin"} posterior 95% CI — all methods\n'
                 f'black | = true value    {cov_text}',
                 fontsize=9)

    # Legend (below the plot, outside the data)
    ax.legend(handles=_legend_handles(methods_present), fontsize=8, ncol=5,
              loc='upper center', bbox_to_anchor=(0.5, -0.08), frameon=False)
    for k in range(n_datasets - 1):
        ax.axhline(k + 0.5, color='#e5e5e5', lw=0.6, zorder=0)

    ax.tick_params(axis='x', labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')

def plot_combined(data: dict[str, list[dict]], out_path: Path):
    """Two-panel figure: Δ (left) and T (right) for all methods."""
    if not _PLOT:
        return

    labels = align_datasets(data)
    n_datasets = len(labels)
    methods_present = {m: rows for m, rows in data.items() if rows}
    n_methods = len(methods_present)
    if not labels or not methods_present:
        return

    fig, axes = plt.subplots(1, 2, figsize=(20, max(6, n_datasets * 0.9 + 2)))
    height = 0.8 / n_methods
    offsets = np.linspace(-(n_methods-1)/2, (n_methods-1)/2, n_methods) * height

    for ax_i, (ax, param, xlabel) in enumerate(zip(
            axes,
            ['delta', 'T'],
            ['Δ (scaled growth rate)', 'T_origin'])):

        for mi, (method, rows) in enumerate(methods_present.items()):
            color  = METHODS.get(method, {}).get('color', '#404040')
            marker = METHODS.get(method, {}).get('marker', 'o')

            for i, row in enumerate(rows):
                mn  = row['d_mean'] if param == 'delta' else row['T_mean']
                lo  = row['d_lo']   if param == 'delta' else row['T_lo']
                hi  = row['d_hi']   if param == 'delta' else row['T_hi']
                tv  = row['true_d'] if param == 'delta' else row['true_T']
                in_ci = row['d_in_ci'] if param == 'delta' else row['T_in_ci']
                y   = row['y'] + offsets[mi]
                _draw_interval(ax, y, lo, hi, mn, in_ci, color, marker, height*0.8)

        # True values
        seen = {}
        for rows_ in methods_present.values():
            for row in rows_:
                seen[row['y']] = row['true_d'] if param == 'delta' else row['true_T']
        for yy, tv in seen.items():
            if tv > 0:
                ax.plot(tv, yy, '|', color=TRUE_COLOR, ms=16, mew=2.5, zorder=5)

        ax.set_yticks(range(n_datasets))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel(xlabel, fontsize=10)

        key = 'd_in_ci' if param == 'delta' else 'T_in_ci'
        cov_parts = []
        for method, rows in methods_present.items():
            cov_parts.append(f'{method}: {coverage_str(rows, key)}')
        ax.set_title(f'{xlabel} — 95% CI\n' + '  '.join(cov_parts), fontsize=8)
        ax.tick_params(axis='x', labelsize=8)

        for k in range(n_datasets - 1):
            ax.axhline(k + 0.5, color='#e5e5e5', lw=0.6, zorder=0)

    fig.legend(handles=_legend_handles(methods_present), fontsize=9, ncol=9,
               loc='lower center', bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle('LBD Coalescent Inference — All Methods Comparison\n'
                 '(bars = 95% interval, marker = posterior mean, black | = true value; hatched = misses the truth)',
                 fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Combined: {out_path}')

def save_coverage_table(data: dict[str, list[dict]], out_path: Path):
    """Save per-method coverage summary to CSV."""
    rows = []
    for method, mrows in data.items():
        if not mrows:
            continue
        n   = len(mrows)
        dv  = [r['d_in_ci'] for r in mrows if r.get('d_in_ci') is not None]
        tv  = [r['T_in_ci'] for r in mrows if r.get('T_in_ci') is not None]
        rows.append({'method': method, 'n_datasets': n,
                     'delta_coverage': coverage_str(mrows, 'd_in_ci'),
                     'delta_pct': round(100*sum(dv)/len(dv)) if dv else 'n/a',
                     'T_coverage': coverage_str(mrows, 'T_in_ci'),
                     'T_pct': round(100*sum(tv)/len(tv)) if tv else 'n/a'})

    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['method','n_datasets',
                                           'delta_coverage','delta_pct',
                                           'T_coverage','T_pct'])
        w.writeheader(); w.writerows(rows)
    print(f'  Coverage CSV: {out_path}')

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='Cross-method comparison plot for LBD coalescent inference')
    ap.add_argument('--results-dir', default=None,
                    help='Parent dir containing output_smc2/, output_beast/, etc. '
                         'Auto-discovers method CSVs.')
    ap.add_argument('--smc2-csv',   default=None)
    ap.add_argument('--beast-csv',  default=None,
                    help='beast_batch_summary.csv from analyze_beast_batch.py')
    ap.add_argument('--stan-csv',   default=None,
                    help='stan_batch_analysis.csv from analyze_stan_batch.py')
    ap.add_argument('--vipr-csv',   default=None,
                    help='vipr_batch_analysis.csv from analyze_vipr_batch.py')
    ap.add_argument('--snyder-csv', default=None,
                    help='snyder_batch_summary.csv from run_snyder_batch.py')
    ap.add_argument('--output',     default='.',
                    help='Output directory for plots (default: current dir)')
    args = ap.parse_args()

    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)

    # Auto-discover CSVs from --results-dir
    rdir = Path(args.results_dir) if args.results_dir else None

    def _find(explicit: str, *candidates) -> str | None:
        if explicit and Path(explicit).exists():
            return explicit
        if rdir:
            for c in candidates:
                p = rdir / c
                if p.exists():
                    return str(p)
        return None

    smc2_csv   = _find(args.smc2_csv,
                       'output_smc2/smc2_batch_summary.csv',
                       'output_smc2/smc2_batch_analysis.csv')
    beast_csv  = _find(args.beast_csv,
                       'output_beast/analysis/beast_batch_summary.csv',
                       'output_beast/beast_batch_summary.csv')
    stan_csv   = _find(args.stan_csv,
                       'output_stan/stan_batch_analysis.csv',
                       'output_stan/analysis/stan_batch_analysis.csv',
                       'inference_true_haplotypes_results_theta_equals_1_updated.csv')
    vipr_csv   = _find(args.vipr_csv,
                       'output_vipr/analysis/vipr_batch_analysis.csv',
                       'output_vipr/vipr_batch_analysis.csv')
    snyder_csv = _find(args.snyder_csv,
                       'output_snyder_3d/snyder_batch_summary.csv',
                       'output_snyder/snyder_batch_summary.csv')

    print('Loading method results:')
    for name, path in [('SMC²', smc2_csv), ('BEAST', beast_csv),
                        ('Stan', stan_csv),  ('VIPR', vipr_csv),
                        ('Snyder', snyder_csv)]:
        print(f'  {name:10s}: {path or "(not found)"}')

    data = {
        'SMC²':          load_csv(smc2_csv,   'SMC²'),
        'BEAST2+ASC':    load_csv(beast_csv,  'BEAST2+ASC'),
        'Stan+CellPhy':  load_csv(stan_csv,   'Stan+CellPhy'),
        'VIPR-TF':       load_csv(vipr_csv,   'VIPR-TF'),
        'Snyder 3D':     load_csv(snyder_csv, 'Snyder 3D'),
    }

    # Remove methods with no data
    data = {k: v for k, v in data.items() if v}
    if not data:
        sys.exit('No method data found. Check --results-dir or individual --*-csv paths.')

    n_loaded = sum(len(v) for v in data.values())
    print(f'\nLoaded {n_loaded} rows from {len(data)} method(s)')
    for method, rows in data.items():
        print(f'  {method:16s}: n={len(rows)}  Δ={coverage_str(rows, "d_in_ci")}  '
              f'T={coverage_str(rows, "T_in_ci")}')

    print(f'\nGenerating plots → {out_dir}')
    if _PLOT:
        plot_comparison(data, 'delta', out_dir/'methods_comparison_delta.png')
        plot_comparison(data, 'T',     out_dir/'methods_comparison_T.png')
        plot_combined(data,            out_dir/'methods_comparison_combined.png')
    save_coverage_table(data,          out_dir/'methods_coverage_table.csv')
    print('\nDone.')

if __name__ == '__main__':
    main()
