#!/usr/bin/env python3
"""Persist and audit the original T09 TimesFM GPU workers, without changing inference.

Run only in the isolated GPU environment after dependencies and weights are prepared.
This wrapper sets no environment variable and no torch/backend/determinism setting.
Exit 0: completed and exact raw equality; 2: completed with observed differences;
1: incomplete/error. Existing run directories are never reused.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

SOURCE_SHA256 = 'ee63e919f2f3e32589e525ce58466279f919ed7e1a33cc804fd96b98c66389eb'
INPUT_SHA256 = '000a95c6bb801ede0e9aeb8d1ff7dd52870d2684fe832e8a23ceeb131f3ebf0c'
MODEL_ID = 'google/timesfm-2.5-200m-pytorch'
CONFIG = dict(max_context=192, max_horizon=64, normalize_inputs=False,
              use_continuous_quantile_head=False, force_flip_invariance=True,
              infer_is_positive=True, fix_quantile_crossing=True, per_core_batch_size=32)
PINNED_TIMESFM_COMMIT = '3dae50b20d7a724981e8ea36cda75578f80dd2dc'
PINNED_IMPLEMENTATION_SHA256 = '3a84b663db6dc163fe30370181397c6752b952d071811643e1bc06c423ab7b7a'
# This validates metadata only. Original FORECAST_CONFIG / worker remain unchanged.
# Official pinned timesfm_2p5_torch.py:45-46,401-408,419: output patch=128;
# compile rounds max_horizon up to its next patch multiple and saves the new fc.
EXPECTED_EFFECTIVE_CONFIG = dict(CONFIG, max_horizon=128)
EFFECTIVE_CONFIG_BASIS = dict(
    timesfm_commit=PINNED_TIMESFM_COMMIT,
    implementation_sha256=PINNED_IMPLEMENTATION_SHA256,
    source='https://github.com/google-research/timesfm/blob/' + PINNED_TIMESFM_COMMIT + '/src/timesfm/timesfm_2p5/timesfm_2p5_torch.py',
    rule='max_horizon=ceil(requested_max_horizon/output_patch_len)*output_patch_len',
    output_patch_len=128, requested_max_horizon=64, effective_max_horizon=128,
    note='Library-internal rounding; original requested forecast configuration and horizon=24 are unchanged.')
IDENTITY_KEYS = (
    'python', 'platform', 'numpy', 'torch', 'timesfm', 'timesfm_module_version',
    'timesfm_implementation_file', 'timesfm_implementation_sha256', 'timesfm_git_commit',
    'checkpoint_snapshot', 'checkpoint_sha256', 'cuda_runtime', 'cudnn', 'gpu_names',
    'gpu_compute_capabilities', 'visible_gpu_count', 'model_devices', 'cuda_visible_devices',
    'model_training', 'torch_compile', 'requested_forecast_config', 'effective_forecast_config',
    'deterministic_algorithms', 'cudnn_deterministic', 'cudnn_benchmark',
    'matmul_allow_tf32', 'cudnn_allow_tf32', 'float32_matmul_precision',
    'cublas_workspace_config')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8')
    os.replace(temp, path)


def checked_input(path):
    if sha(path) != INPUT_SHA256:
        raise ValueError('Supplied input CSV SHA256 differs from the frozen T09 input.')
    with path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    first = datetime(2023, 12, 25, tzinfo=timezone.utc)
    stamps = [datetime.fromisoformat(row['timestamp_utc']) for row in rows]
    if stamps != [first + timedelta(hours=i) for i in range(888)]:
        raise ValueError('Input must contain the original 888 consecutive UTC hours.')
    values = np.array([float(row['value_mw']) for row in rows])
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite input.')
    return [(datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)).isoformat()
            for i in range(30)]


def compare(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Cannot compare different shapes or nonfinite arrays.')
    delta = a.astype(np.float64) - b.astype(np.float64)
    return dict(shape=list(a.shape), dtype_seed42=str(a.dtype), dtype_seed1=str(b.dtype),
                array_equal=bool(np.array_equal(a, b)),
                bytewise_equal=bool(a.dtype == b.dtype and a.tobytes() == b.tobytes()),
                max_abs_diff=float(np.abs(delta).max()),
                unequal_elements=int(np.count_nonzero(a != b)))


def comparisons(a, b):
    output = {}
    for suffix, point_key, channel_key in (
        ('raw', 'point', 'all_channels'), ('clipped', 'benchmark_point', 'clipped_channels')):
        output['point_' + suffix] = compare(a[point_key], b[point_key])
        output['all_returned_channels_' + suffix] = compare(a[channel_key], b[channel_key])
        output['all_quantiles_' + suffix] = compare(a[channel_key][..., 1:], b[channel_key][..., 1:])
        output['auxiliary_channel0_' + suffix] = compare(a[channel_key][..., 0], b[channel_key][..., 0])
        output['per_quantile_' + suffix] = {
            f'{q / 10:.1f}': compare(a[channel_key][..., q], b[channel_key][..., q])
            for q in range(1, 10)}
    return output


def load_worker(folder, seed, origins):
    meta = json.loads((folder / f'seed{seed}.json').read_text('utf-8'))
    with np.load(folder / f'seed{seed}.npz', allow_pickle=False) as source:
        if set(source.files) != {'point', 'all_channels', 'benchmark_point'}:
            raise ValueError('Unexpected original-worker NPZ keys.')
        arrays = {key: source[key].copy() for key in source.files}
    for key, shape in [('point', (30, 24)), ('all_channels', (30, 24, 10)),
                       ('benchmark_point', (30, 24))]:
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f'Invalid seed {seed} {key} shape/values.')
    expected = np.maximum(arrays['point'].astype(np.float64), 0.0)
    if not compare(arrays['benchmark_point'], expected)['bytewise_equal']:
        raise ValueError('Worker benchmark_point differs from original float64 nonnegative rule.')
    if meta['seed'] != seed or meta['origins'] != origins:
        raise ValueError('Worker seed/origins mismatch.')
    if meta['requested_forecast_config'] != CONFIG:
        raise ValueError('Original forecast configuration changed.')
    effective = meta['effective_forecast_config']
    if not isinstance(effective, dict) or any(effective.get(k) != v for k, v in EXPECTED_EFFECTIVE_CONFIG.items()):
        raise ValueError('Effective config must preserve requested values except the pinned library max_horizon 64->128 rounding.')
    if meta.get('timesfm_git_commit') != PINNED_TIMESFM_COMMIT or meta.get('timesfm_implementation_sha256') != PINNED_IMPLEMENTATION_SHA256:
        raise ValueError('TimesFM implementation differs from the pinned source used to verify effective config.')
    if not meta['model_devices'] or any(not value.startswith('cuda') for value in meta['model_devices']):
        raise ValueError('Model parameters are not all CUDA.')
    n_gpu = meta['visible_gpu_count']
    if not isinstance(n_gpu, int) or n_gpu < 1 or len(meta['gpu_names']) != n_gpu:
        raise ValueError('Missing actual GPU identity.')
    if len(meta['gpu_compute_capabilities']) != n_gpu or not meta['cuda_runtime']:
        raise ValueError('Missing CUDA runtime/capabilities.')
    for key in ('checkpoint_sha256', 'timesfm_implementation_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', meta.get(key) or ''):
            raise ValueError(f'Missing valid {key}; equality cannot be established without identity.')
    arrays['clipped_channels'] = np.maximum(arrays['all_channels'].astype(np.float64), 0.0)
    return meta, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-root', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--source-script', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, default=Path('revision/results/T15/A/attempt_01'))
    parser.add_argument('--worker-timeout-seconds', type=float, default=3600)
    parser.add_argument('--check-input-only', action='store_true',
                        help='Validate frozen files/input; never start a worker or create run outputs.')
    args = parser.parse_args()
    root = args.workspace_root.resolve()
    source = args.source_script.resolve()
    input_path = args.input.resolve()
    if sha(source) != SOURCE_SHA256:
        parser.error('Original worker script SHA256 mismatch; do not change the frozen T09 source.')
    origins = checked_input(input_path)
    if args.check_input_only:
        print(json.dumps(dict(status='input_only_passed', source_sha256=sha(source),
                              input_sha256=sha(input_path), n_windows=30, input_rows=888,
                              first_origin=origins[0], last_origin=origins[-1]), indent=2))
        return 0
    run = (root / args.run_dir).resolve()
    allowed = (root / 'revision/results/T15').resolve()
    if not run.is_relative_to(allowed) or run == allowed:
        parser.error('--run-dir must be a new subdirectory of <workspace-root>/revision/results/T15.')
    if args.worker_timeout_seconds <= 0:
        parser.error('--worker-timeout-seconds must be positive.')
    run.mkdir(parents=True, exist_ok=False)
    folder = run / 'workers'
    folder.mkdir()
    started = time.perf_counter()
    result = dict(status='running', started_at_utc=utc(), model_id=MODEL_ID, seeds=[42, 1],
                  source_script_sha256=sha(source), wrapper_sha256=sha(__file__),
                  input_sha256=sha(input_path), input_rows=888, n_windows=30,
                  origins=origins, context_hours=168, horizon_hours=24, variant='raw',
                  forecast_config=CONFIG, expected_effective_config=EXPECTED_EFFECTIVE_CONFIG,
                  effective_config_basis=EFFECTIVE_CONFIG_BASIS, outer_batch_size=32, input_dtype='float32',
                  forced_determinism_settings=False, environment_overrides={},
                  scope='First 30 Elia offshore-wind 2024 origins; two fresh processes, same recorded GPU/software. No cross-device guarantee.',
                  channel_layout='Native channel 0: auxiliary point; channels 1..9: q0.1..q0.9.',
                  quantile_postprocess_note='Supplementary application of the archived point nonnegative rule: float64 then maximum(value,0). Archived point runner did not save quantiles.',
                  processes=[], runs={}, files={})
    save(run / 'runner_status.json', result)
    try:
        arrays = {}
        for seed in (42, 1):
            # Preserve the venv entrypoint: resolving its symlink selects base Python.
            command = [os.path.abspath(os.fspath(args.python)), '-B', str(source), '--input', str(input_path),
                       '--worker-seed', str(seed), '--worker-dir', str(folder)]
            launch = dict(seed=seed, command=command, started_at_utc=utc(),
                          source_script_sha256=sha(source), input_sha256=sha(input_path))
            result['processes'].append(launch)
            log = run / f'worker_seed{seed}.log'
            with log.open('wb') as stream:
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=root)
                launch['pid'] = process.pid
                save(run / 'runner_status.json', result)
                try:
                    code = process.wait(timeout=args.worker_timeout_seconds)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    launch.update(returncode=process.returncode, finished_at_utc=utc(), timed_out=True)
                    raise RuntimeError(f'Seed {seed} exceeded worker timeout; log and partial evidence retained.')
            launch.update(returncode=code, finished_at_utc=utc(), timed_out=False)
            if code != 0:
                raise RuntimeError(f'Seed {seed} exited {code}; see {log.name}.')
            if sha(source) != SOURCE_SHA256 or sha(input_path) != INPUT_SHA256:
                raise RuntimeError('Frozen script/input changed during worker execution.')
            result['runs'][str(seed)], arrays[seed] = load_worker(folder, seed, origins)
            np.savez_compressed(folder / f'seed{seed}_postprocessed.npz',
                                point=arrays[seed]['benchmark_point'],
                                all_channels=arrays[seed]['clipped_channels'],
                                quantiles=arrays[seed]['clipped_channels'][..., 1:],
                                levels=np.arange(1, 10, dtype=np.float64) / 10)
            save(run / 'runner_status.json', result)
        mismatches = [key for key in IDENTITY_KEYS
                      if result['runs']['42'][key] != result['runs']['1'][key]]
        if mismatches:
            raise RuntimeError(f'Software/weights/GPU/settings identity mismatch: {mismatches}')
        comp = comparisons(arrays[42], arrays[1])
        equal = comp['point_raw']['array_equal'] and comp['all_returned_channels_raw']['array_equal']
        bitwise = comp['point_raw']['bytewise_equal'] and comp['all_returned_channels_raw']['bytewise_equal']
        result.update(status='completed', comparisons=comp, identity_keys=list(IDENTITY_KEYS),
                      array_equal=equal, bytewise_equal=bitwise,
                      verdict='exactly_equal_for_tested_case' if bitwise else 'differences_observed')
    except Exception as exc:
        result.update(status='error', error_type=type(exc).__name__, error=str(exc), verdict='not_established')
    result.update(finished_at_utc=utc(), elapsed_seconds=time.perf_counter() - started)
    for path in sorted(run.rglob('*')):
        if path.is_file() and path.name not in ('runner_status.json', 'timesfm_gpu_supplementary.json'):
            result['files'][path.relative_to(run).as_posix()] = dict(bytes=path.stat().st_size, sha256=sha(path))
    save(run / 'runner_status.json', result)
    save(run / 'timesfm_gpu_supplementary.json', result)
    print(json.dumps(dict(status=result['status'], verdict=result['verdict'],
                          summary=str(run / 'timesfm_gpu_supplementary.json')), indent=2), flush=True)
    if result['status'] == 'error':
        return 1
    return 0 if result['bytewise_equal'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
