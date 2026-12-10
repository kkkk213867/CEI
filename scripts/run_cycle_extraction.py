#!/usr/bin/env python3
"""Sequential, timeout-bounded extraction of four-molecule cycles."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduce import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--outputs-root', required=True, type=Path)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--force', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    a.device = 'cpu'
    cores=os.cpu_count() or 1
    allowance=cores-30 if cores>30 else max(1,cores-1)
    if a.threads < 1 or a.threads > allowance:
        p.error('threads must be positive and leave 30 logical CPUs free when available')
    if hasattr(os,'sched_getaffinity'):
        available = sorted(os.sched_getaffinity(0))
        allowance=len(available)-30 if len(available)>30 else max(1,len(available)-1)
        if a.threads > allowance:p.error('requested threads exceed affinity allowance')
        os.sched_setaffinity(0,available[:a.threads])
    import pandas as pd
    os.environ['PYTHONPATH'] = str(ROOT/'third_party/python')
    os.environ['CEI_MMPDB_JOBS'] = str(a.threads)
    out = a.outputs_root.resolve()
    if ROOT != out and ROOT not in out.parents:p.error('outputs must stay inside the repository')
    for row in pd.read_csv(a.manifest).itertuples(index=False):
        source = ROOT/row.input_file
        dest = out/source.stem
        dest.mkdir(parents=True,exist_ok=True)
        command=[sys.executable, ROOT/'scripts/nonadditivity_cli.py', '-i', source,
                 '-p','pActivity','-u','noconv','-m','55','--max-heavy-in-transformation',
                 '10','-o',dest,'--canonicalize']
        if (dest/'fragments.json').exists():command.append('--update')
        run(command,a,[(dest/'NAA_output.csv').relative_to(ROOT)])


if __name__=='__main__':main()
