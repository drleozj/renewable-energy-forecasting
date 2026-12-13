"""Real GPU, fresh-process MOIRAI RNG restoration checks; no full inference.

Run once per --model after the GPU head gate and 30-window timing measurements.
All evidence lives in <gpu-root>/runner_validation/gpu_rng_v1/<model>/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from gpu_runtime import (DEFAULT_CHECKPOINTS, DEFAULT_OUTPUT, FULL, HERE, ROOT,
                         child_environment, install_gpu_adapter, output_scope, sha256,
                         signature, utc_now, verify_gpu_gate)

MODELS = ('moirai-small', 'moirai-base')
RNG_REQUIRED = ('rng_torch_cpu', 'rng_torch_cuda_0', 'rng_numpy_keys', 'rng_numpy_info', 'rng_python')


def identical(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def location(args):
    if Path(args.name).name != args.name:
        raise ValueError('Validation name must be a plain name')
    base = output_scope(args.output_root) / 'runner_validation' / args.name
    return base, base / args.model


def prepare(args):
    import numpy as np
    from full_runner import atomic_json, atomic_npz
    gpu = output_scope(args.output_root)
    gate = gpu / 'determinism/summary.json'
    verify_gpu_gate(gate, args.input, args.manifest)
    expected = signature(args.input, args.manifest)
    timing_file = gpu / 'timing' / args.model / 'seed_42.json'
    timing = json.loads(timing_file.read_text(encoding='utf-8'))
    if (timing['status'] != 'completed' or timing['completed_windows'] != 30 or timing['signature'] != expected or
            timing['output_sha256'] != sha256(timing_file.with_suffix('.npz'))):
        raise ValueError('A matching completed GPU timing run is required before RNG validation')
    _, folder = location(args)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    jobs = {job['id']: job for job in manifest['jobs']}

    def source(job):
        path = ROOT / job['npz']
        if sha256(path) != job['sha256']:
            raise ValueError('Frozen full input checksum changed')
        with np.load(path, allow_pickle=False) as values:
            return {key: values[key].copy() for key in values.files}

    point_job = next(job for job in manifest['jobs'] if job['domain'] == 'point' and job['n_windows'] >= 3)
    point_data = source(point_job)
    selected = {'point': [(point_job, point_data, i) for i in range(3)]}
    gef = []
    with np.load(args.input, allow_pickle=False) as original:
        positions = [i for i in range(len(original['domain']))
                     if str(original['domain'][i]) == 'gefcom' and str(original['series'][i]) == 'wind'][:3]
        if len(positions) != 3:
            raise ValueError('The original head-check selection must include three wind zones')
        for position in positions:
            job = jobs[str(original['job_id'][position])]
            values, index = source(job), int(original['window_index'][position])
            if (str(values['window_ids'][index]) != str(original['window_id'][position]) or
                    not np.array_equal(values['contexts'][index], original['contexts'][position]) or
                    not np.array_equal(values['targets'][index], original['targets'][position])):
                raise ValueError('Selected GEF window differs from its frozen source job')
            gef.append((job, values, index))
    if len({job['zone'] for job, _, _ in gef}) != 3:
        raise ValueError('GEF validation must cross three different zones within the wind track')
    selected['gefcom'] = gef
    selections = {}
    for domain, rows in selected.items():
        selection_path = folder / 'input' / f'{domain}.npz'
        arrays = {key: np.stack([data[key][i] for _, data, i in rows])
                  for key in ('contexts', 'targets', 'origins', 'window_ids', 'source_indices')}
        arrays.update(job_ids=np.asarray([job['id'] for job, _, _ in rows]),
                      series=np.asarray([job['series'] for job, _, _ in rows]),
                      zones=np.asarray([job['zone'] for job, _, _ in rows]),
                      domain=np.asarray([domain] * 3), source_window_indices=np.asarray([i for _, _, i in rows]))
        atomic_npz(selection_path, **arrays)
        selections[domain] = dict(input_sha256=sha256(selection_path),
                                  rows=[dict(job_id=job['id'], zone=job['zone'], window_index=i,
                                             window_id=str(data['window_ids'][i]), source_npz_sha256=job['sha256'])
                                        for job, data, i in rows])
    config = dict(model=args.model, seed=42, device='cuda', threads=8, selection=selections,
                  signature=expected, validation_script_sha256=sha256(__file__),
                  gate_sha256=sha256(gate), timing_receipt_sha256=sha256(timing_file),
                  selection_rule='point: first three windows in one original series/year job; GEF: original head-check wind zone 1/2/3 windows, one seed reset before the complete track sequence',
                  point_samples=20, gefcom_samples=500, created_at=utc_now())
    atomic_json(folder / 'configuration.json', config)


def checked_configuration(args):
    _, folder = location(args)
    config = json.loads((folder / 'configuration.json').read_text(encoding='utf-8'))
    if (config['model'] != args.model or config['signature'] != signature(args.input, args.manifest) or
            config['validation_script_sha256'] != sha256(__file__)):
        raise ValueError('RNG validation source/configuration changed')
    gpu = output_scope(args.output_root)
    if (config['gate_sha256'] != sha256(gpu / 'determinism/summary.json') or
            config['timing_receipt_sha256'] != sha256(gpu / 'timing' / args.model / 'seed_42.json')):
        raise ValueError('GPU gate or timing evidence changed during RNG validation')
    for domain, selection in config['selection'].items():
        if selection['input_sha256'] != sha256(folder / 'input' / f'{domain}.npz'):
            raise ValueError('RNG test selection checksum changed')
    return folder, config


def worker(args):
    import numpy as np
    import random
    from full_model_adapter import capture_rng, postprocess, restore_rng, seed_all
    from full_runner import ProcessLock, atomic_json, atomic_npz
    folder, config = checked_configuration(args)
    gpu_class, runtime = install_gpu_adapter(args.checkpoint_root)
    import torch
    destination = folder / args.domain / args.phase
    destination.mkdir(parents=True, exist_ok=False)
    with ProcessLock(folder / f'{args.domain}_{args.phase}.lock'):
        adapter = gpu_class(args.model, device='cuda', threads=8)
        timing = json.loads((output_scope(args.output_root) / 'timing' / args.model / 'seed_42.json').read_text(encoding='utf-8'))
        stable = lambda metadata: {k: v for k, v in metadata.items() if k != 'load_seconds'}
        if stable(adapter.metadata) != stable(timing['metadata']):
            raise ValueError('GPU model/environment differs from its completed timing measurement')
        with np.load(folder / 'input' / f'{args.domain}.npz', allow_pickle=False) as values:
            inputs = {key: values[key].copy() for key in values.files}
        state = dict(status='running', pid=__import__('os').getpid(), model=args.model, domain=args.domain,
                     phase=args.phase, metadata=adapter.metadata, configuration_sha256=sha256(folder / 'configuration.json'),
                     started_at=utc_now(), completed_windows=0, output_sha256={})
        atomic_json(destination / 'state.json', state)
        if args.phase == 'resume':
            checkpoint = folder / args.domain / 'prefix/windows/000000.npz'
            prefix = json.loads((checkpoint.parents[1] / 'state.json').read_text(encoding='utf-8'))
            if (prefix['status'] != 'completed' or prefix['completed_windows'] != 1 or
                    prefix['output_sha256']['000000.npz'] != sha256(checkpoint) or
                    prefix['configuration_sha256'] != state['configuration_sha256']):
                raise ValueError('Missing or altered first-window RNG checkpoint')
            # Deliberately disturb all four RNG families before restoring. These
            # draws are outside inference and are discarded by the restore.
            seed_all(914207)
            random.random(); np.random.random(17); torch.rand(17); torch.rand(17, device='cuda')
            torch.cuda.synchronize()
            with np.load(checkpoint, allow_pickle=False) as saved:
                if not all(key in saved.files for key in RNG_REQUIRED):
                    raise ValueError('The persisted checkpoint lacks a complete CUDA/CPU RNG state')
                restore_rng(saved)
                restored = capture_rng()
                if not all(identical(saved[key], restored[key]) for key in restored):
                    raise ValueError('Restored GPU RNG bytes differ before resumed prediction')
            indices = (1, 2)
            state.update(restored_from_sha256=sha256(checkpoint), all_rng_families_restored_bytewise=True,
                         all_rng_families_scrambled_before_restore=True)
        else:
            seed_all(42)
            indices = (0,) if args.phase == 'prefix' else (0, 1, 2)
        for index in indices:
            tick = time.perf_counter()
            prediction = postprocess(adapter.predict(inputs['contexts'][index], args.domain),
                                     inputs['contexts'][index], str(inputs['series'][index]))
            elapsed = time.perf_counter() - tick
            rng = capture_rng()
            if not all(key in rng for key in RNG_REQUIRED):
                raise ValueError('The CUDA validation unexpectedly lacks a GPU RNG state')
            payload = dict(**prediction, **rng, index=np.asarray(index), seconds=np.asarray(elapsed),
                           window_id=inputs['window_ids'][index], job_id=inputs['job_ids'][index],
                           zone=inputs['zones'][index], origin=inputs['origins'][index],
                           target=inputs['targets'][index], source_index=inputs['source_indices'][index])
            path = destination / 'windows' / f'{index:06d}.npz'
            atomic_npz(path, **payload)
            state['completed_windows'] += 1
            state['output_sha256'][path.name] = sha256(path)
            atomic_json(destination / 'state.json', state)
        state.update(status='completed', finished_at=utc_now())
        atomic_json(destination / 'state.json', state)
        print(json.dumps(dict(status='completed', model=args.model, domain=args.domain,
                              phase=args.phase, windows=state['completed_windows'], pid=state['pid'])), flush=True)


def compare(args):
    import numpy as np
    from full_runner import atomic_json
    folder, config = checked_configuration(args)
    results = {}
    for domain in ('point', 'gefcom'):
        states = {phase: json.loads((folder / domain / phase / 'state.json').read_text(encoding='utf-8'))
                  for phase in ('continuous', 'prefix', 'resume')}
        expected_counts = {'continuous': 3, 'prefix': 1, 'resume': 2}
        stable = lambda m: {k: v for k, v in m.items() if k != 'load_seconds'}
        for phase, state in states.items():
            if (state['status'] != 'completed' or state['completed_windows'] != expected_counts[phase] or
                    state['configuration_sha256'] != sha256(folder / 'configuration.json') or
                    stable(state['metadata']) != stable(states['continuous']['metadata'])):
                raise ValueError('Validation workers used different configuration or incomplete outputs')
        if not states['resume'].get('all_rng_families_restored_bytewise'):
            raise ValueError('Resume did not confirm exact RNG restoration before prediction')
        comparisons = {}
        for index in range(3):
            restored_phase = 'prefix' if index == 0 else 'resume'
            paths = [folder / domain / phase / 'windows' / f'{index:06d}.npz'
                     for phase in ('continuous', restored_phase)]
            for phase, path in zip(('continuous', restored_phase), paths):
                if states[phase]['output_sha256'][path.name] != sha256(path):
                    raise ValueError('A validation window was altered after its worker completed')
            with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
                if set(a.files) != set(b.files):
                    raise ValueError('Continuous/restored checkpoint field sets differ')
                names = [key for key in a.files if key != 'seconds']
                checks = {key: identical(a[key], b[key]) for key in names}
                if not all(checks.values()):
                    raise ValueError(f'GPU restore differs for {domain}/{index}: {[k for k,v in checks.items() if not v]}')
                required = set(RNG_REQUIRED) | {'point_raw', 'point', 'quantiles_raw', 'quantiles', 'samples'}
                if domain == 'gefcom':
                    required |= {'quantiles99_raw', 'quantiles99'}
                if not required.issubset(a.files) or a['samples'].shape != ((20 if domain == 'point' else 500), 24):
                    raise ValueError('Required raw samples, quantiles or RNG arrays are absent')
                comparisons[str(index)] = dict(window_id=str(a['window_id']), arrays=checks,
                                               continuous_sha256=sha256(paths[0]), resumed_sha256=sha256(paths[1]))
        results[domain] = dict(status='passed', windows=3, samples=20 if domain == 'point' else 500,
                               worker_pids={p: s['pid'] for p, s in states.items()}, comparisons=comparisons,
                               worker_state_sha256={p: sha256(folder / domain / p / 'state.json') for p in states},
                               resume_restored_all_rng_families=True)
    result = dict(status='passed', model=args.model, seed=42, device='cuda', threads=8,
                  comparisons=results, selection=config['selection'], selection_rule=config['selection_rule'],
                  gpu_runtime=states['continuous']['metadata']['gpu_runtime'],
                  metadata=states['continuous']['metadata'], signature=config['signature'],
                  validation_script_sha256=sha256(__file__), configuration_sha256=sha256(folder / 'configuration.json'),
                  comparison_rule='Every prediction, sample, quantile, metadata and CPU/CUDA/NumPy/Python RNG array must match shape, dtype and bytes; only elapsed seconds are excluded.',
                  checked_at=utc_now())
    atomic_json(folder / 'summary.json', result)
    base, _ = location(args)
    all_models = {}
    for model in MODELS:
        path = base / model / 'summary.json'
        if path.exists():
            evidence = json.loads(path.read_text(encoding='utf-8'))
            if (evidence['status'] != 'passed' or evidence['signature'] != config['signature'] or
                    evidence['validation_script_sha256'] != sha256(__file__)):
                raise ValueError('Existing model RNG evidence does not match the current validation')
            all_models[model] = dict(status='passed', summary=str(path.relative_to(ROOT)), summary_sha256=sha256(path))
    combined = dict(status='passed' if set(all_models) == set(MODELS) else 'partial',
                    tested_models=list(all_models), required_models=list(MODELS), models=all_models,
                    signature=config['signature'], validation_script_sha256=sha256(__file__), checked_at=utc_now())
    atomic_json(base / 'summary.json', combined)
    print(json.dumps(dict(model=args.model, status='passed', combined_status=combined['status'],
                          summary=str(folder / 'summary.json'))), flush=True)


def run(args):
    prepare(args)
    _, folder = location(args)
    for domain in ('point', 'gefcom'):
        for phase in ('continuous', 'prefix', 'resume'):
            command = [str(args.worker_python), '-B', str(Path(__file__).resolve()), 'worker',
                       '--model', args.model, '--domain', domain, '--phase', phase, '--name', args.name,
                       '--output-root', str(args.output_root), '--checkpoint-root', str(args.checkpoint_root),
                       '--input', str(args.input), '--manifest', str(args.manifest)]
            with (folder / f'{domain}_{phase}.log').open('x', encoding='utf-8') as log:
                subprocess.run(command, check=True, env=child_environment(42), stdout=log,
                               stderr=subprocess.STDOUT, timeout=args.worker_timeout)
    compare(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'worker', 'compare'), nargs='?', default='run')
    parser.add_argument('--model', choices=MODELS, default='moirai-small')
    parser.add_argument('--name', default='gpu_rng_v1')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--checkpoint-root', type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument('--input', type=Path, default=FULL / 'determinism/input.npz')
    parser.add_argument('--manifest', type=Path, default=FULL / 'input/manifest.json')
    parser.add_argument('--worker-python', type=Path, default=Path(sys.executable))
    parser.add_argument('--worker-timeout', type=int, default=600)
    parser.add_argument('--domain', choices=('point', 'gefcom'))
    parser.add_argument('--phase', choices=('continuous', 'prefix', 'resume'))
    args = parser.parse_args()
    if args.worker_timeout <= 0:
        parser.error('Worker timeout must be positive')
    if args.action == 'worker' and (not args.domain or not args.phase):
        parser.error('Workers require --domain and --phase')
    {'run': run, 'worker': worker, 'compare': compare}[args.action](args)


if __name__ == '__main__':
    main()
