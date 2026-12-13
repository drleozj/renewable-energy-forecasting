"""Fresh-process GPU seed gates and frozen 30-window timing measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

from gpu_runtime import (DEFAULT_CHECKPOINTS, DEFAULT_OUTPUT, FULL, HERE, MODELS,
                         child_environment, install_gpu_adapter, output_scope, sha256,
                         signature, utc_now, verify_gpu_gate)

KEYS = ('point_raw', 'quantiles_raw', 'point', 'quantiles')


def worker(args):
    import numpy as np
    output = output_scope(args.output_root)
    if args.phase == 'timing':
        verify_gpu_gate(output / 'determinism/summary.json', args.input, args.manifest)
    elif args.model not in ('chronos2', 'tirex') or args.seed not in (42, 1):
        raise ValueError('Only the quantile heads have a two-seed deterministic gate')
    gpu_adapter, runtime = install_gpu_adapter(args.checkpoint_root)
    from full_model_adapter import postprocess, seed_all
    from full_runner import ProcessLock, atomic_json, atomic_npz
    folder = output / args.phase / args.model
    folder.mkdir(parents=True, exist_ok=True)
    status_path, result_path = folder / f'seed_{args.seed}.json', folder / f'seed_{args.seed}.npz'
    expected_signature = signature(args.input, args.manifest)
    with ProcessLock(output / 'locks' / f'{args.phase}_{args.model}_{args.seed}.lock'):
        adapter = gpu_adapter(args.model, device='cuda', threads=8)
        if status_path.exists():
            previous = json.loads(status_path.read_text(encoding='utf-8'))
            if previous.get('status') == 'completed':
                comparable = lambda m: {k: v for k, v in m.items() if k != 'load_seconds'}
                if (previous['signature'] != expected_signature or previous['output_sha256'] != sha256(result_path) or
                        comparable(previous['metadata']) != comparable(adapter.metadata)):
                    raise RuntimeError('Completed GPU evidence differs; preserve it before a separate rerun')
                print(json.dumps(dict(status='verified_existing', phase=args.phase, model=args.model, seed=args.seed)), flush=True)
                return
        with np.load(args.input, allow_pickle=False) as data:
            contexts, series, domains, ids = (data[k].copy() for k in ('contexts', 'series', 'domain', 'window_id'))
        if contexts.shape != (30, 168) or not np.isfinite(contexts).all() or len(set(ids)) != 30:
            raise ValueError('Exactly the original 30 complete unique windows are required')
        seed_all(args.seed)
        state = dict(status='running', model=args.model, seed=args.seed, phase=args.phase,
                     started_at=utc_now(), signature=expected_signature, completed_windows=0)
        atomic_json(status_path, state)
        collected = {key: [] for key in KEYS}
        seconds = []
        started = time.perf_counter()
        for i, (context, name, domain) in enumerate(zip(contexts, series, domains)):
            tick = time.perf_counter()
            result = postprocess(adapter.predict(context, str(domain)), context, str(name))
            seconds.append(time.perf_counter() - tick)
            for key in KEYS:
                if not np.isfinite(result[key]).all():
                    raise ValueError('Nonfinite GPU forecast')
                collected[key].append(result[key])
            state.update(completed_windows=i+1, last_window=str(ids[i]), last_seconds=seconds[-1])
            atomic_json(status_path, state)
        arrays = {key: np.stack(value) for key, value in collected.items()}
        arrays.update(window_ids=ids, domain=domains, series=series, seconds=np.asarray(seconds))
        atomic_npz(result_path, **arrays)
        domain_seconds = {}
        for domain in ('point', 'gefcom'):
            values = arrays['seconds'][domains == domain]
            if not len(values):
                raise ValueError('Frozen timing selection must cover both point and GEFCom domains')
            domain_seconds[domain] = dict(n_windows=len(values), mean=float(np.mean(values)),
                                          median=float(np.median(values)), p90=float(np.quantile(values, .9)))
        state.update(status='completed', completed_windows=30, output_sha256=sha256(result_path),
                     metadata=adapter.metadata, finished_at=utc_now(), wall_seconds=time.perf_counter()-started,
                     inference_seconds=sum(seconds), domain_seconds=domain_seconds)
        atomic_json(status_path, state)
        print(json.dumps(dict(status='completed', phase=args.phase, model=args.model, seed=args.seed,
                              inference_seconds=sum(seconds), domain_seconds=domain_seconds)), flush=True)


def compare(args):
    import numpy as np
    from full_runner import atomic_json
    output = output_scope(args.output_root)
    expected_signature = signature(args.input, args.manifest)
    results = {}
    for model in ('chronos2', 'tirex'):
        folder = output / 'determinism' / model
        states = [json.loads((folder / f'seed_{seed}.json').read_text(encoding='utf-8')) for seed in (42, 1)]
        for state in states:
            if (state['status'] != 'completed' or state['completed_windows'] != 30 or
                    state['signature'] != expected_signature or
                    state['output_sha256'] != sha256(folder / f'seed_{state["seed"]}.npz')):
                raise RuntimeError('Missing or altered GPU seed evidence')
        meta = lambda state: {k: v for k, v in state['metadata'].items() if k != 'load_seconds'}
        if meta(states[0]) != meta(states[1]):
            raise RuntimeError('GPU seed workers used different models, devices or environments')
        comparisons = {}
        with np.load(folder / 'seed_42.npz', allow_pickle=False) as a, np.load(folder / 'seed_1.npz', allow_pickle=False) as b:
            if not np.array_equal(a['window_ids'], b['window_ids']):
                raise ValueError('GPU seed window alignment differs')
            for key in KEYS:
                x, y = a[key], b[key]
                same = x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
                comparisons[key] = dict(shape=list(x.shape), dtype=str(x.dtype), bytewise_equal=same,
                                        array_equal=bool(np.array_equal(x, y)),
                                        max_abs_diff=float(np.max(np.abs(x.astype(float)-y.astype(float)))))
        passed = all(c['bytewise_equal'] and c['array_equal'] for c in comparisons.values())
        results[model] = dict(status='passed' if passed else 'failed', all_bytewise_equal=passed,
                             comparisons=comparisons, metadata=states[0]['metadata'],
                             seed_output_sha256={str(s['seed']): s['output_sha256'] for s in states},
                             inference_seconds={str(s['seed']): s['inference_seconds'] for s in states})
    passed = all(result['status'] == 'passed' for result in results.values())
    result = dict(status='passed' if passed else 'failed', models=['chronos2', 'tirex'], seeds=[42, 1],
                  windows_per_seed=30, predictions_total=120, checked_at=utc_now(),
                  **expected_signature, results=results,
                  scope='Original 30 windows; fresh-process seeds 42/1; this GPU, runtime and package versions only. No CPU/GPU equality claim.')
    gate = output / 'determinism/summary.json'
    if gate.exists():
        old = json.loads(gate.read_text(encoding='utf-8'))
        stable = lambda value: {k: v for k, v in value.items() if k != 'checked_at'}
        if stable(old) != stable(result):
            raise RuntimeError('Existing GPU gate changed; preserve it and use a separate output tree')
    else:
        atomic_json(gate, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'results'}), flush=True)
    if not passed:
        raise RuntimeError('GPU bytewise equality failed; full inference is forbidden')


def run_checks(args):
    output = output_scope(args.output_root)
    for model, python in [('chronos2', args.chronos2_python), ('tirex', args.tirex_python)]:
        if not python:
            raise ValueError('Both --chronos2-python and --tirex-python are required')
        for seed in (42, 1):
            folder = output / 'determinism' / model
            folder.mkdir(parents=True, exist_ok=True)
            command = [str(python), '-B', str(Path(__file__).resolve()), 'worker', '--phase', 'determinism',
                       '--model', model, '--seed', str(seed), '--output-root', str(output),
                       '--checkpoint-root', str(args.checkpoint_root), '--input', str(args.input),
                       '--manifest', str(args.manifest)]
            with (folder / f'seed_{seed}.log').open('a', encoding='utf-8') as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                               timeout=args.worker_timeout, env=child_environment(seed))
    # Comparison needs NumPy but can be launched in a model environment by the supervisor.
    compare(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'worker', 'compare'))
    parser.add_argument('--phase', choices=('determinism', 'timing'), default='determinism')
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--seed', type=int, choices=(42, 1), default=42)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--checkpoint-root', type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument('--input', type=Path, default=FULL / 'determinism/input.npz')
    parser.add_argument('--manifest', type=Path, default=FULL / 'input/manifest.json')
    parser.add_argument('--chronos2-python', type=Path)
    parser.add_argument('--tirex-python', type=Path)
    parser.add_argument('--worker-timeout', type=int, default=1800)
    args = parser.parse_args()
    if args.action == 'worker' and not args.model:
        parser.error('--model is required for workers')
    try:
        {'run': run_checks, 'worker': worker, 'compare': compare}[args.action](args)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
