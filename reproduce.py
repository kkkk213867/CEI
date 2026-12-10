#!/usr/bin/env python3
"""Portable, sequential entry points for the released experiments."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent
SEEDS = (11, 23, 37)


@contextmanager
def gpu_lease(device):
    """Refuse occupied devices and hold a per-device lock during one job."""
    if device == 'cpu':
        yield
        return
    if os.name != 'posix':
        raise SystemExit('The audited GPU launcher requires Linux.')
    import fcntl
    state=ROOT/'state';state.mkdir(exist_ok=True)
    with (state/f'gpu_{device}.lock').open('w') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Selected GPU is already leased by another experiment.')
        try:
            row=subprocess.check_output(['nvidia-smi','-i',device,
                '--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15).strip().split(',')
            uuid,memory,util=row[0].strip(),int(row[1]),int(row[2])
            owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
                '--format=csv,noheader'],text=True,timeout=15).splitlines()
            if uuid in [x.strip() for x in owners] or memory>=500 or util>5:
                raise SystemExit('Selected GPU failed the process, memory or utilization availability check.')
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)


def run(command, args, expected=None):
    if expected and all((ROOT / p).is_file() for p in expected) and not args.force:
        print('Completed:', expected[0], flush=True)
        return
    print(' '.join(map(str, command)), flush=True)
    if args.dry_run:
        return
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = str(args.threads)
    env['CUDA_VISIBLE_DEVICES'] = '' if args.device == 'cpu' else args.device
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    with gpu_lease(args.device):
        _wait(command,args,env)


def _wait(command,args,env):
    p = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env,
                         start_new_session=(os.name == 'posix'))
    try:
        rc = p.wait(timeout=args.timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        if os.name == 'posix':
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        else:
            import psutil
            children=psutil.Process(p.pid).children(recursive=True)
            for child in children:
                try:child.terminate()
                except psutil.NoSuchProcess:pass
            p.terminate()
            _,alive=psutil.wait_procs(children,timeout=10)
            for child in alive:
                try:child.kill()
                except psutil.NoSuchProcess:pass
            p.wait(timeout=10)
        raise SystemExit('Stopped experiment; completed outputs can be reused on restart.')
    if rc:
        raise SystemExit(rc)


def script(name, *args):
    return [sys.executable, ROOT / 'scripts' / name, *args]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=('features', 'main', 'controls', 'graphcliff', 'statistics', 'external'))
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--timeout', type=int, default=7200, help='Seconds per subprocess')
    p.add_argument('--device', default='cpu', help='cpu or a single CUDA device index')
    p.add_argument('--folds', type=int, nargs='+', default=list(range(5)), choices=range(5))
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS), choices=SEEDS)
    p.add_argument('--protocol', choices=('chemistry', 'temporal', 'both'), default='both')
    p.add_argument('--model', choices=('final', 'previous', 'original'), default='final')
    p.add_argument('--replicates', type=int, default=10000)
    p.add_argument('--force', action='store_true', help='Recompute already bundled outputs')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.threads < 1 or a.timeout < 1 or a.replicates < 1:
        p.error('threads, timeout and replicates must be positive')
    if a.device != 'cpu' and not a.device.isdecimal():
        p.error('device must be cpu or one nonnegative GPU index')
    if a.task == 'graphcliff' and a.device == 'cpu' and not a.dry_run:
        p.error('GraphCliff training requires --device followed by one available CUDA device index')
    available = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else list(range(os.cpu_count() or 1))
    allowance = len(available)-30 if len(available)>30 else max(1,len(available)-1)
    if a.threads > allowance:
        p.error('requested threads must leave 30 logical CPUs free when available')
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, available[:a.threads])

    panel = 'data/processed/panel_benchmark/panel_benchmark.parquet'
    pairs = 'results/cycle_audit/same_document_cross_target_pairs.parquet'
    noise = 'results/cycle_audit/same_target_assay_pairs.csv'
    base = ['--repo-root', ROOT]
    common = ['--pairs', pairs, '--same-target-noise', noise, '--panel', panel,
              '--features', 'data/processed/base_features', '--cpus', a.threads, *base]
    relation = ['--enable-pair-edit-logodds', '--fixed-logodds-alpha', .25,
                '--fixed-logodds-prior-strength', 1]
    calibrated = [*relation, '--enable-logodds-calibration', '--enable-quantile-threshold']
    if a.task == 'features':
        commands = [
            ('build_base_features.py', ['--benchmark', panel], 'base_features', 'chemistry_features.npz'),
            ('build_second_order_features.py', ['--panel', panel, '--workers', a.threads], 'second_order_features', 'cycle_edit_features.npz')]
        for name, extra, dest, result in commands:
            out = f'data/processed/{dest}'
            run(script(name, *extra, *base, '--output-dir', out), a, [f'{out}/{result}'])
        for variant, dest in [('geometry', 'multiview_features'), ('capacity_single', 'capacity_features'), ('simple_multiset', 'simple_features')]:
            out = f'data/processed/{dest}'
            run(script('build_multiview_features.py', '--panel', panel, *base,
                '--workers', a.threads, '--variant', variant, '--output-dir', out), a,
                [f'{out}/cycle_edit_features.npz'])
    elif a.task in ('main', 'graphcliff'):
        protocols = ('chemistry', 'temporal') if a.protocol == 'both' else (a.protocol,)
        for protocol in protocols:
            for fold in a.folds if protocol == 'chemistry' else (0,):
                for seed in a.seeds:
                    spec = ['--protocol', protocol, '--fold', fold, '--seed', seed]
                    if protocol == 'temporal':
                        spec += ['--document-metadata', 'data/processed/target_metadata/document_metadata.parquet']
                    runid = f'chemistry/fold{fold}_seed{seed}' if protocol == 'chemistry' else f'temporal/seed{seed}'
                    if a.task == 'main':
                        dest = {'final': 'cei', 'previous': 'previous', 'original': 'original_direct'}[a.model]
                        extra = [] if a.model == 'original' else ['--extra-chemistry-features',
                            'data/processed/'+('multiview_features' if a.model == 'final' else 'second_order_features'), *calibrated]
                        command = script('train_cei.py', *common, *spec, *extra)
                    else:
                        dest = 'graphcliff'
                        command = script('graphcliff.py', *base, '--panel', panel, '--pairs', pairs,
                            '--same-target-noise', noise, '--enriched-cycles', 'data/processed/enriched_cycles/assay_cycles_enriched.parquet',
                            '--target-features', 'data/processed/base_features/target_features.npz',
                            '--target-feature-row-ids', 'data/processed/base_features/row_ids.npy',
                            '--hidden', 256, '--batch-size', 3072, '--direct-batch-size', 8192,
                            '--workers', min(4,a.threads), '--epochs', 60, '--patience', 10, *spec)
                    out = f'results/{dest}/{runid}'
                    run([*command, '--output-dir', out], a, [f'{out}/metrics.csv', f'{out}/predictions.parquet'])
    elif a.task == 'controls':
        variants = {
            'controls/capacity_single': ['--extra-chemistry-features', 'data/processed/capacity_features'],
            'controls/simple_multiset': ['--extra-chemistry-features', 'data/processed/simple_features'],
            'controls/no_support_gate': ['--extra-chemistry-features', 'data/processed/multiview_features', *relation, '--logodds-gate-power', 0],
            'controls/relation_only': ['--enable-pair-edit-fusion', '--fixed-pair-edit-strength', 1, '--fixed-pair-edit-weight', .5],
            'noise_q95/chemistry': ['--extra-chemistry-features', 'data/processed/multiview_features', *calibrated, '--noise-quantile', .95],
            'noise_q995/chemistry': ['--extra-chemistry-features', 'data/processed/multiview_features', *calibrated, '--noise-quantile', .995],
        }
        for dest, extra in variants.items():
            for fold in a.folds:
                for seed in a.seeds:
                    out = f'results/{dest}/fold{fold}_seed{seed}'
                    run(script('train_cei.py', *common, '--protocol', 'chemistry', '--fold', fold,
                        '--seed', seed, *extra, '--output-dir', out), a,
                        [f'{out}/metrics.csv', f'{out}/predictions.parquet'])
    elif a.task == 'statistics':
        for name, dest, extra in [
            ('summarize_controls.py', 'control_summary', []),
            ('robustness.py', 'robustness', []),
            ('paired_bootstrap.py', 'paired_statistics', ['--replicates', a.replicates]),
            ('summarize_graphcliff.py', 'graphcliff_summary', ['--replicates', a.replicates])]:
            run(script(name, *base, '--output-dir', 'results/'+dest, *extra), a)
    elif a.task == 'external':
        for dest, source in [('bindingdb_cei', 'cei'), ('bindingdb_previous', 'previous')]:
            extra = []
            for fold in range(5):
                for flag, directory in [('--old', 'original_direct'), ('--new', source)]:
                    # The released external CEI/previous scores were locked at seed 11.
                    paths = f'results/{directory}/chemistry/fold{fold}_seed11/predictions.parquet'
                    extra += [flag, f'{fold}={paths}']
            run(script('evaluate_bindingdb.py', *base, '--external-pairs', 'results/bindingdb/replicated_pairs.parquet',
                '--output-dir', 'results/'+dest, '--bootstrap', a.replicates, *extra), a)


if __name__ == '__main__':
    main()
