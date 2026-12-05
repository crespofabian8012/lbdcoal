"""
lbdcoal.inference.cellphy — CellPhy GT16 ML tree inference helper for Python
==============================================================

Provides find_cellphy() and run_cellphy(), used by lbdcoal.batch.snyder
to build ML trees from .phy files using the same model and settings as
the R script run_cellphy.R (GT16+FO+E, --outgroup healthycell, --blopt nr_safe).

CellPhy binary search order:
  1. CELLPHY_BIN environment variable (exact path to raxml-ng-cellphy binary)
  2. CELLPHY_DIR environment variable / --cellphy-dir argument
  3. Common install locations: ~/cellphy-master, ~/Downloads/cellphy-master, etc.
  4. PATH lookup: raxml-ng-cellphy, raxml-ng-cellphy-linux, raxml-ng-cellphy-osx

GT16 map file search: <cellphy_dir>/bin/GT16.map next to the binary.

Usage
-----
  from lbdcoal.inference.cellphy import find_cellphy, run_cellphy

  binary, gt16_map = find_cellphy()          # auto-discover
  tree_path = run_cellphy(binary, gt16_map, 'data.phy', 'trees/')
  if tree_path:
      print(f'ML tree: {tree_path}')
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


# ── Binary discovery ──────────────────────────────────────────────────────────

_BINARY_NAMES = [
    'raxml-ng-cellphy',
    'raxml-ng-cellphy-osx',
    'raxml-ng-cellphy-linux',
    'raxml-ng-cellphy-win',
    'raxml-ng-cellphy-static',
]

_SEARCH_DIRS = [
    '~/cellphy-master/bin',
    '~/Downloads/cellphy-master/bin',
    '~/tools/cellphy/bin',
    '~/opt/cellphy/bin',
]


def find_cellphy(cellphy_dir: str = None) -> tuple:
    """
    Locate the CellPhy (raxml-ng-cellphy) binary and GT16.map file.

    Parameters
    ----------
    cellphy_dir : optional path to CellPhy installation directory.
                  Overrides the CELLPHY_DIR environment variable.

    Returns
    -------
    (binary_path, gt16_map_path) — both None if not found.
    binary_path  : str path to executable, or None
    gt16_map_path: str path to GT16.map, or None (model still works without it)
    """
    # Priority 1: explicit CELLPHY_BIN env var (exact path to binary)
    env_bin = os.environ.get('CELLPHY_BIN', '')
    if env_bin and Path(env_bin).is_file():
        return _verify_binary(env_bin)

    # Priority 2: cellphy_dir argument or CELLPHY_DIR env var
    cdir = cellphy_dir or os.environ.get('CELLPHY_DIR', '')
    if cdir:
        result = _search_in_dir(Path(cdir).expanduser())
        if result[0]:
            return result

    # Priority 3: well-known install paths
    for d in _SEARCH_DIRS:
        result = _search_in_dir(Path(d).expanduser())
        if result[0]:
            return result

    # Priority 4: PATH
    for name in _BINARY_NAMES:
        found = shutil.which(name)
        if found:
            return _verify_binary(found)

    return None, None


def _search_in_dir(d: Path) -> tuple:
    """Search for CellPhy binary inside a directory."""
    if not d.is_dir():
        return None, None
    for name in _BINARY_NAMES:
        candidate = d / name
        if candidate.is_file():
            return _verify_binary(str(candidate))
    return None, None


def _verify_binary(path: str) -> tuple:
    """Verify binary is executable and find sibling GT16.map."""
    p = Path(path)
    if not p.is_file():
        return None, None
    # Make executable if needed
    if not os.access(str(p), os.X_OK):
        try:
            p.chmod(p.stat().st_mode | 0o111)
        except Exception:
            pass
    # Quick probe: --version
    try:
        rc = subprocess.run([str(p), '--version'],
                            capture_output=True, timeout=10).returncode
        if rc != 0:
            return None, None
    except Exception:
        return None, None
    # GT16.map sibling
    gt16_map = None
    for cand in [p.parent / 'GT16.map', p.parent.parent / 'GT16.map']:
        if cand.is_file():
            gt16_map = str(cand)
            break
    return str(p), gt16_map


# ── Run CellPhy ───────────────────────────────────────────────────────────────

def run_cellphy(binary: str,
                gt16_map: str,
                phy_path: str,
                out_dir: str,
                outgroup: str = 'healthycell',
                threads: int = 2,
                verbose: bool = True,
                seed: int = 1,
                model: str = 'GT16JC+FE+ASC_LEWIS') -> str | None:
    """
    Run CellPhy ML tree search on a PHYLIP alignment.

    Settings:
      model    `model` (default GT16JC+FE+ASC_LEWIS; +M{GT16.map} is appended
               when a map file is available). Use GT16JC+FE with an ascertainment
               correction for variable-only alignments: the default GT16+FO
               inflates node heights with depth. For data with genotyping errors
               use GT16JC+FE+E+ASC_STAM{...} (see lbdcoal.batch.cellphy); the +E
               error model cannot be combined with ASC_LEWIS.
      tree     pars{1}    (parsimony starting tree)
      blopt    nr_safe    (numerical safety for GT16)
      outgroup healthycell

    Parameters
    ----------
    binary    : path to raxml-ng-cellphy executable
    gt16_map  : path to GT16.map, or None
    phy_path  : path to .phy alignment file
    out_dir   : directory for output files
    outgroup  : outgroup taxon name (default 'healthycell')
    threads   : number of CPU threads (default 2)
    verbose   : print progress
    seed      : random seed for parsimony starting tree
    model     : RAxML-NG/CellPhy model string without the +M{map} part

    Returns
    -------
    Path to the bestTree file (str), or None if CellPhy failed.
    """
    phy_path = Path(phy_path)
    out_dir  = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem      = phy_path.stem
    prefix    = str(out_dir / stem)
    tree_out  = Path(f'{prefix}.raxml.bestTree')

    # Build model string
    model = str(model)
    if gt16_map and Path(gt16_map).is_file():
        model += f'+M{{{gt16_map}}}'

    cmd = [
        binary,
        '--search',
        '--msa',        str(phy_path),
        '--model',      model,
        '--msa-format', 'auto',
        '--prefix',     prefix,
        '--tree',       'pars{1}',        # 1 parsimony starting tree (matches R script)
        '--blopt',      'nr_safe',        # numerical safety for GT16 (matches R script)
        '--force',      'perf_threads',   # allow multi-threaded execution
        '--seed',       str(seed),
        '--redo',
    ]

    # Add outgroup only if it's likely in the alignment
    # (skip for files where healthycell was already removed)
    cmd += ['--outgroup', outgroup]

    # CellPhy (raxml-ng fork) uses --force perf_threads for multi-threading,
    # NOT --workers (which is standard raxml-ng but not supported by CellPhy).
    # Thread count is controlled via the OS scheduler — no explicit thread flag needed.

    log_file = f'{prefix}.raxml.log'
    if verbose:
        print(f'  CellPhy: {phy_path.name}  model={model}')

    try:
        import time as _time
        t0 = _time.time()
        result = subprocess.run(
            cmd,
            stdout=open(log_file, 'w'),
            stderr=subprocess.STDOUT,
            timeout=3600          # 1-hour timeout per file
        )
        elapsed = _time.time() - t0

        if result.returncode == 0 and tree_out.exists():
            if verbose:
                # Show any estimated error params from log
                try:
                    with open(log_file) as f:
                        for line in f:
                            if 'SEQ_ERROR' in line or 'ADO_RATE' in line:
                                print(f'    {line.strip()}')
                                break
                except Exception:
                    pass
                print(f'    ✓ ML tree in {elapsed:.1f}s → {tree_out.name}')
            return str(tree_out)
        else:
            if verbose:
                print(f'    ✗ CellPhy failed (rc={result.returncode})  '
                      f'log: {log_file}')
                try:
                    with open(log_file) as f:
                        lines = f.readlines()
                    for line in lines[-10:]:
                        if line.strip():
                            print(f'      {line.rstrip()}')
                except Exception:
                    pass
            return None

    except subprocess.TimeoutExpired:
        if verbose:
            print(f'    ✗ CellPhy timed out after 3600s')
        return None
    except FileNotFoundError:
        if verbose:
            print(f'    ✗ CellPhy binary not found: {binary}')
        return None
    except Exception as e:
        if verbose:
            print(f'    ✗ CellPhy error: {e}')
        return None


# ── CLI helper ────────────────────────────────────────────────────────────────

def main():
    """Quick test: find CellPhy and show its version."""
    import argparse
    ap = argparse.ArgumentParser(description='CellPhy binary discovery test')
    ap.add_argument('--cellphy-dir', default=None)
    ap.add_argument('--run', default=None, help='Test on this .phy file')
    ap.add_argument('--out', default='/tmp/cellphy_test')
    args = ap.parse_args()

    binary, gt16_map = find_cellphy(args.cellphy_dir)
    if binary:
        print(f'Found CellPhy: {binary}')
        print(f'GT16.map:      {gt16_map or "(not found — model works without it)"}')
        if args.run:
            result = run_cellphy(binary, gt16_map, args.run, args.out, verbose=True)
            print(f'Tree: {result}')
    else:
        print('CellPhy NOT found.')
        print('Set CELLPHY_DIR or CELLPHY_BIN, or install to ~/cellphy-master/bin/')
        print('Download: https://github.com/amkozlov/cellphy')
        sys.exit(1)


if __name__ == '__main__':
    main()
