#!/usr/bin/env python3
"""Check cycle invariance, deterministic feature resume, and process timeout."""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]


def load(path):
    spec=importlib.util.spec_from_file_location('cycle_features',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    module=load(ROOT/'scripts/build_multiview_features.py')
    rng=np.random.default_rng(11)
    a,b,c,d=rng.normal(size=(4,32)).astype(np.float32)
    ref=module.invariant_blocks(a,b,c,d)
    for corners in [(a,c,b,d),(d,b,c,a),(b,a,d,c),(c,d,a,b)]:
        np.testing.assert_allclose(module.invariant_blocks(*corners),ref,atol=1e-6)
    molecule=module.encode('CCOc1ccccc1',256)
    assert len(molecule)==1456
    assert len(module.invariant_blocks(molecule,molecule,molecule,molecule))==7280
    out=ROOT/'validation_output/feature_smoke'
    out.mkdir(parents=True,exist_ok=True)
    # A fresh trial prevents an earlier smoke run from masking interruption.
    import tempfile
    trial=Path(tempfile.mkdtemp(prefix='trial_',dir=out))
    common=[sys.executable,str(ROOT/'scripts/build_multiview_features.py'),
        '--panel','data/processed/panel_benchmark/panel_benchmark.parquet',
        '--repo-root',str(ROOT),'--workers','1','--max-chemistries','16','--chunk-size','8']
    resumed=trial/'resumed';full=trial/'full'
    fault=subprocess.run([*common,'--output-dir',str(resumed),'--fault-after-chunks','1'],cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert fault.returncode!=0 and 'intentional' in fault.stderr.lower(),fault.stderr
    subprocess.run([*common,'--output-dir',str(resumed)],cwd=ROOT,check=True,timeout=120,capture_output=True)
    subprocess.run([*common,'--output-dir',str(full)],cwd=ROOT,check=True,timeout=120,capture_output=True)
    # A limited smoke intentionally writes durable chunks, not a full-panel cache.
    x=sparse.vstack([sparse.load_npz(p) for p in sorted((resumed/'chunks').glob('*.npz'))])
    y=sparse.vstack([sparse.load_npz(p) for p in sorted((full/'chunks').glob('*.npz'))])
    assert x.shape==y.shape and (x!=y).nnz==0
    for p in sorted((resumed/'chunks').glob('*.json')):
        assert json.loads(p.read_text())==json.loads((full/'chunks'/p.name).read_text())
    # Invoke the actual managed launcher; its child must terminate at timeout.
    sys.path.insert(0,str(ROOT))
    from reproduce import run
    from types import SimpleNamespace
    args=SimpleNamespace(force=True,dry_run=False,threads=1,device='cpu',timeout=1)
    try:
        run([sys.executable,'-c','import time; time.sleep(60)'],args)
        raise AssertionError('timeout did not stop the subprocess')
    except SystemExit as e:
        assert 'Stopped experiment' in str(e)
    print(json.dumps({'status':'passed','invariant_width':7280,
        'fault_injection':'passed','resumed_matches_uninterrupted':True,'subprocess_timeout':'passed'}))


if __name__=='__main__':main()
