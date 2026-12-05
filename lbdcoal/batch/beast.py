
"""
run_beast_batch.py — Batch BEAST2 inference for LBD coalescent on multiple .phy datasets
==========================================================================================

For each .phy file in TRUE_HAP_DIR:
  1. Parse n_inv from filename (nInv=NNN)
  2. Generate XML via lbdcoal.inference.beast_xml  →  <stem>.xml  in XML_OUT_DIR
  3. Run BEAST2 via BeastHeadless              →  <stem>.log / <stem>.trees in same dir

Output structure:
  xml_out/
    true_hap_Delta=20.000_T=0.117_...xml
    true_hap_Delta=20.000_T=0.117_...log
    true_hap_Delta=20.000_T=0.117_...trees
    ...

Usage:
  python -m lbdcoal.batch.beast \\
    --phy-dir /path/to/true_haplotypes_dir \\
    --xml-out /path/to/beast_xml_out \\
    --beast-base /path/to/BEAST.base.jar \\
    --lbd-jar   /path/to/lbdcoala_fixed.jar \\
    --classpath "/path/to/BEAST.base.jar:/path/to/BeastHeadless_classes:/path/to/launcher.jar"

Environment variable fallbacks:
  BEASTBASE  →  --beast-base
  LBDJAR     →  --lbd-jar
  BEAST_CP   →  --classpath   (full -cp string for java)

Example (Mac, env vars already set):
  python -m lbdcoal.batch.beast \\
    --phy-dir ~/data/true_haplotypes_dir \\
    --xml-out ~/data/beast_xml_out
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ── the XML generator is lbdcoal.inference.beast_xml, run as a module ─────────
GENERATOR_MODULE = 'lbdcoal.inference.beast_xml'

# ── BEAST2 run parameters ──────────────────────────────────────────────────────
CHAIN_LENGTH = 10_000_000
LOG_EVERY    = 1_000
DELTA_INIT   = 1.0
T_INIT       = 5.0
DELTA_RATE   = 0.05   # Exponential prior mean = 1/0.05 = 20

# Files to process (set to None to process all *.phy in phy_dir)
# v2: process every *.phy in --phy-dir (the hard-coded list referred to the
# legacy datasets, which have been regenerated).
PHY_NAMES = None

def parse_ninv(filename: str) -> int:
    """Extract nInv value from filename like ..._nInv=405_..."""
    m = re.search(r'nInvobs=(\d+)', filename) or re.search(r'nInv=(\d+)', filename)
    if m:
        return int(m.group(1))
    raise ValueError(f"Could not find nInv= in filename: {filename}")

def parse_true_params(filename: str) -> dict:
    """Extract true Delta and T from filename for display."""
    params = {}
    for key in ('Delta', 'T', 'n'):
        m = re.search(rf'{key}=([\d.]+)', filename)
        if m:
            params[key] = float(m.group(1))
    return params

def generate_xml(phy_path: Path, xml_path: Path, n_inv: int) -> bool:
    """Run lbdcoal.inference.beast_xml to produce the XML. Returns True on success."""
    cmd = [
        sys.executable, '-m', GENERATOR_MODULE,
        '--phy',          str(phy_path),
        '--n-inv',        str(n_inv),
        '--chain-length', str(CHAIN_LENGTH),
        '--log-every',    str(LOG_EVERY),
        '--delta-init',   str(DELTA_INIT),
        '--T-init',       str(T_INIT),
        '--delta-rate',   str(DELTA_RATE),
        '--output',       str(xml_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f'  [XML ERROR] {result.stderr.strip()}')
        return False
    print(f'  XML: {xml_path.name}')
    return True

def run_beast(xml_path: Path, beast_base: str, lbd_jar: str, classpath: str) -> bool:
    """Run BeastHeadless on the XML. Returns True on success."""
    cmd = [
        'java',
        f'-Dbeast.base.jar={beast_base}',
        f'-Dlbd.jar={lbd_jar}',
        '-cp', classpath,
        'BeastHeadless',
        str(xml_path),
    ]
    print(f'  CMD: {" ".join(cmd[:4])} ... BeastHeadless {xml_path.name}')
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=False, text=True,
                            cwd=str(xml_path.parent))
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f'  [BEAST ERROR] exit code {result.returncode}  ({elapsed/60:.1f} min)')
        return False
    print(f'  DONE in {elapsed/60:.1f} min')
    return True

def main():
    ap = argparse.ArgumentParser(description='Batch BEAST2 LBD inference')
    ap.add_argument('--phy-dir',    required=True,
                    help='Directory containing .phy files')
    ap.add_argument('--xml-out',    default=None,
                    help='Output directory for XMLs + BEAST logs (default: phy-dir/beast_out)')
    ap.add_argument('--beast-base', default=os.environ.get('BEASTBASE', ''),
                    help='Path to BEAST.base.jar  [$BEASTBASE]')
    ap.add_argument('--lbd-jar',    default=os.environ.get('LBDJAR', ''),
                    help='Path to lbdcoala_fixed.jar  [$LBDJAR]')
    ap.add_argument('--classpath',  default=os.environ.get('BEAST_CP', os.environ.get('CP', '')),
                    help='Full -cp string for java  [$BEAST_CP or $CP]')
    ap.add_argument('--skip-existing', action='store_true',
                    help='Skip datasets whose .log file already exists')
    args = ap.parse_args()

    phy_dir  = Path(args.phy_dir).expanduser().resolve()
    xml_dir  = Path(args.xml_out).expanduser().resolve() if args.xml_out \
               else phy_dir / 'beast_out'
    xml_dir.mkdir(parents=True, exist_ok=True)

    if not args.beast_base:
        sys.exit('Error: --beast-base or $BEASTBASE required')
    if not args.lbd_jar:
        sys.exit('Error: --lbd-jar or $LBDJAR required')
    if not args.classpath:
        sys.exit('Error: --classpath or $BEAST_CP / $CP required')

    # Resolve phy files:
    # 1. Try the hardcoded PHY_NAMES list first
    # 2. If none found (e.g. error dataset directory), fall back to ALL .phy in dir
    phy_files = [phy_dir / name for name in (PHY_NAMES or [])]
    phy_files = [p for p in phy_files if p.exists()]

    if not phy_files:
        # Fallback: discover all .phy files in directory (e.g. snv_haplotypes_dir)
        phy_files = sorted(phy_dir.glob('*.phy'))
        if phy_files:
            print(f'NOTE: PHY_NAMES not found in {phy_dir.name} — '
                  f'processing all {len(phy_files)} .phy files found.')
        else:
            sys.exit(f'No .phy files found in {phy_dir}')

    # Validate nInv parseable for each file (skip those without it)
    valid = []
    for p in phy_files:
        try:
            parse_ninv(p.name)
            valid.append(p)
        except ValueError:
            print(f'  SKIP (no nInv= in filename): {p.name}')
    phy_files = valid
    if not phy_files:
        sys.exit('No valid .phy files with nInv= in filename.')

    print(f'\nBatch BEAST2 run — {len(phy_files)} datasets')
    print(f'  phy_dir : {phy_dir}')
    print(f'  xml_out : {xml_dir}')
    print(f'  chain   : {CHAIN_LENGTH:,}  log_every={LOG_EVERY:,}')
    print()

    results = []
    t_total = time.time()

    for i, phy_path in enumerate(phy_files, 1):
        stem     = phy_path.stem
        xml_path = xml_dir / (stem + '.xml')
        log_path = xml_dir / (stem + '.log')
        params   = parse_true_params(phy_path.name)
        n_inv    = parse_ninv(phy_path.name)

        print(f'[{i}/{len(phy_files)}] {phy_path.name}')
        print(f'  True Δ={params.get("Delta","?")}, T={params.get("T","?")}'
              f', n={int(params.get("n",0))}, nInv={n_inv}')

        if args.skip_existing and log_path.exists():
            print(f'  SKIPPED (log already exists)')
            results.append({'file': stem, 'status': 'skipped'})
            continue

        # Step 1: generate XML
        ok_xml = generate_xml(phy_path, xml_path, n_inv)
        if not ok_xml:
            results.append({'file': stem, 'status': 'xml_failed'})
            continue

        # Step 2: run BEAST2
        ok_beast = run_beast(xml_path, args.beast_base, args.lbd_jar, args.classpath)
        status = 'ok' if ok_beast else 'beast_failed'
        results.append({'file': stem, 'status': status,
                        'delta': params.get('Delta'), 'T': params.get('T')})
        print()

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_total
    print(f'\n{"="*60}')
    print(f'Batch complete  ({elapsed/60:.1f} min total)\n')
    print(f'  {"Status":<12}  {"File":<65}')
    print(f'  {"-"*12}  {"-"*65}')
    for r in results:
        print(f'  {r["status"]:<12}  {r["file"][:65]}')

    n_ok     = sum(1 for r in results if r['status'] == 'ok')
    n_skip   = sum(1 for r in results if r['status'] == 'skipped')
    n_failed = sum(1 for r in results if 'failed' in r['status'])
    print(f'\n  OK: {n_ok}  Skipped: {n_skip}  Failed: {n_failed}')
    print(f'\nLog files in: {xml_dir}')

if __name__ == '__main__':
    main()
