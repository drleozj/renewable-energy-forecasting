#!/usr/bin/env python3
"""Local, independent audit of returned T15 GPU workers and 720 archived point values.

No torch/model imports, network, model execution, or package changes. Scientific
differences are reported, never tolerated away. Exit 0 means evidence is valid;
the separate determinism and archive fields may still report differences.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys
import traceback

import numpy as np

SOURCE_SHA = 'ee63e919f2f3e32589e525ce58466279f919ed7e1a33cc804fd96b98c66389eb'
INPUT_SHA = '000a95c6bb801ede0e9aeb8d1ff7dd52870d2684fe832e8a23ceeb131f3ebf0c'
ARCHIVE_REL = 'IJEPES/orginal/code/data/results_extended/timesfm25_wind_2024_raw_ctx168.csv'
ORIGINAL_REL = 'IJEPES/orginal/code/experiments/tsfm_benchmark/run_timesfm_elia.py'
CONFIG = {'max_context': 192, 'max_horizon': 64, 'normalize_inputs': False,
          'use_continuous_quantile_head': False, 'force_flip_invariance': True,
          'infer_is_positive': True, 'fix_quantile_crossing': True, 'per_core_batch_size': 32}
PINNED_COMMIT = '3dae50b20d7a724981e8ea36cda75578f80dd2dc'
PINNED_SOURCE_SHA = '3a84b663db6dc163fe30370181397c6752b952d071811643e1bc06c423ab7b7a'
# Verified official pinned compile(): round to output_patch_len=128, retaining
# all other requested fields. This is metadata validation, not inference modification.
EXPECTED_EFFECTIVE = dict(CONFIG, max_horizon=128)
IDENTITY = ('python', 'platform', 'numpy', 'torch', 'timesfm', 'timesfm_module_version',
            'timesfm_implementation_file', 'timesfm_implementation_sha256', 'timesfm_git_commit',
            'checkpoint_snapshot', 'checkpoint_sha256', 'cuda_runtime', 'cudnn', 'gpu_names',
            'gpu_compute_capabilities', 'visible_gpu_count', 'model_devices', 'cuda_visible_devices',
            'model_training', 'torch_compile', 'requested_forecast_config', 'effective_forecast_config',
            'deterministic_algorithms', 'cudnn_deterministic', 'cudnn_benchmark',
            'matmul_allow_tf32', 'cudnn_allow_tf32', 'float32_matmul_precision', 'cublas_workspace_config')


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Naive origin is not an unambiguous UTC match.')
    return parsed.astimezone(timezone.utc)


def array_metrics(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite/different-shape comparison.')
    delta = np.subtract(a, b, dtype=np.float64)
    return {'shape': list(a.shape), 'dtype_seed42': str(a.dtype), 'dtype_seed1': str(b.dtype),
            'array_equal': bool(np.array_equal(a, b)),
            'bytewise_equal': bool(a.dtype == b.dtype and a.tobytes(order='C') == b.tobytes(order='C')),
            'max_abs_diff': float(np.max(np.abs(delta))),
            'unequal_elements': int(np.count_nonzero(a != b))}


def delta_distribution(candidate, archived):
    delta = np.subtract(candidate, archived, dtype=np.float64)
    absolute = np.abs(delta)
    # No rounding/tolerance is used to classify numerical equality.
    percentiles = np.quantile(absolute, [0, .25, .5, .75, .9, .95, .99, 1])
    return {'n_values': int(delta.size), 'candidate_dtype': str(candidate.dtype),
            'archive_parsed_dtype': str(archived.dtype),
            'numeric_array_equal': bool(np.array_equal(candidate, archived)),
            'native_bytewise_equal': bool(candidate.dtype == archived.dtype and
                                         candidate.tobytes() == archived.tobytes()),
            'float64_value_bytewise_equal': bool(candidate.astype(np.float64).tobytes() == archived.tobytes()),
            'unequal_elements': int(np.count_nonzero(delta)), 'exact_equal_elements': int(np.count_nonzero(delta == 0)),
            'max_abs_diff': float(absolute.max()), 'mean_abs_diff': float(absolute.mean()),
            'rmse_difference': float(np.sqrt(np.mean(np.square(delta)))),
            'mean_signed_diff': float(delta.mean()), 'min_signed_diff': float(delta.min()),
            'max_signed_diff': float(delta.max()),
            'absolute_diff_quantiles': dict(zip(['min', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99', 'max'],
                                               map(float, percentiles))),
            'difference_bin_counts': {
                'exact_zero': int(np.count_nonzero(absolute == 0)),
                '(0,1e-6]': int(np.count_nonzero((absolute > 0) & (absolute <= 1e-6))),
                '(1e-6,1e-3]': int(np.count_nonzero((absolute > 1e-6) & (absolute <= 1e-3))),
                '(1e-3,1]': int(np.count_nonzero((absolute > 1e-3) & (absolute <= 1))),
                '(1,10]': int(np.count_nonzero((absolute > 1) & (absolute <= 10))),
                '>10': int(np.count_nonzero(absolute > 10))}}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True, help='Returned, unchanged server run directory.')
    parser.add_argument('--output-dir', type=Path, default=Path('revision/results/T15/A/local_acceptance_v1'))
    parser.add_argument('--baseline', type=Path, default=Path('revision/results/T15/A/local_baseline.json'))
    parser.add_argument('--archive', type=Path, default=Path(ARCHIVE_REL))
    args = parser.parse_args()
    root = args.workspace_root.resolve()
    run = (root / args.run_dir).resolve()
    output = (root / args.output_dir).resolve()
    allowed = (root / 'revision/results/T15').resolve()
    if output == allowed or not output.is_relative_to(allowed) or output.is_relative_to(run):
        parser.error('Output must be a new directory under revision/results/T15, outside the returned run.')
    output.mkdir(parents=True, exist_ok=False)
    summary = {'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
               'validator_sha256': sha(__file__), 'python': sys.version, 'numpy': np.__version__,
               'platform': platform.platform(), 'checks': [], 'files': {},
               'scope': 'Independent local evidence/array audit and exact 720-value archive comparison; no model execution.'}

    def check(condition, name, detail=None):
        item = {'name': name, 'passed': bool(condition)}
        if detail is not None:
            item['detail'] = detail
        summary['checks'].append(item)
        if not condition:
            raise ValueError(name + (': ' + str(detail) if detail is not None else ''))

    try:
        report_path = run / 'timesfm_gpu_supplementary.json'
        report = read_json(report_path)
        check(report == read_json(run / 'runner_status.json'), 'Completed status equals final report')
        check(report['status'] == 'completed', 'Two-worker execution completed')
        check(report['seeds'] == [42, 1] and report['n_windows'] == 30, 'Original seeds and 30 windows')
        check(report['source_script_sha256'] == SOURCE_SHA, 'Frozen worker SHA')
        check(report['input_sha256'] == INPUT_SHA, 'Frozen input SHA')
        wrapper = Path(__file__).with_name('run_timesfm_gpu_check.py')
        check(report['wrapper_sha256'] == sha(wrapper), 'Local wrapper matches remote wrapper SHA')
        check(report['model_id'] == 'google/timesfm-2.5-200m-pytorch', 'Original model checkpoint id')
        check(report['forecast_config'] == CONFIG, 'Original forecast config')
        check(report['expected_effective_config'] == EXPECTED_EFFECTIVE,
              'Documented library internal horizon 64 to 128 adjustment')
        basis = report['effective_config_basis']
        check(basis['timesfm_commit'] == PINNED_COMMIT and basis['implementation_sha256'] == PINNED_SOURCE_SHA
              and basis['output_patch_len'] == 128 and basis['requested_max_horizon'] == 64
              and basis['effective_max_horizon'] == 128, 'Effective horizon rule bound to verified official source')
        check(report['context_hours'] == 168 and report['horizon_hours'] == 24 and
              report['outer_batch_size'] == 32 and report['input_dtype'] == 'float32' and
              report['variant'] == 'raw', 'Original context/horizon/batch/dtype/raw protocol')
        check(report['forced_determinism_settings'] is False and report['environment_overrides'] == {},
              'Wrapper records no forced backend or environment changes')
        baseline_path = (root / args.baseline).resolve()
        baseline = read_json(baseline_path)
        archive = (root / args.archive).resolve()
        frozen_paths = {'revision/gpu_check/timesfm_determinism_check.py': root / 'revision/gpu_check/timesfm_determinism_check.py',
                        'revision/gpu_check/input_elia_wind_2024_first30.csv': root / 'revision/gpu_check/input_elia_wind_2024_first30.csv',
                        ORIGINAL_REL: root / ORIGINAL_REL, ARCHIVE_REL: archive}
        for key, path in frozen_paths.items():
            check(sha(path) == baseline['files'][key], 'Local frozen baseline unchanged: ' + key)
        input_path = frozen_paths['revision/gpu_check/input_elia_wind_2024_first30.csv']
        check(sha(input_path) == INPUT_SHA, 'Local input exact hash')
        with input_path.open(newline='', encoding='utf-8') as stream:
            input_rows = list(csv.DictReader(stream))
        expected_stamps = [datetime(2023, 12, 25, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(888)]
        check([timestamp(row['timestamp_utc']) for row in input_rows] == expected_stamps, '888 consecutive input hours')
        check(np.isfinite([float(row['value_mw']) for row in input_rows]).all(), 'Finite original input')
        expected_origins = [(datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)).isoformat() for i in range(30)]
        check(report['origins'] == expected_origins and report['input_rows'] == 888, 'Exact 30 original forecast origins')
        expected_files = {f'workers/seed{seed}{suffix}' for seed in (42, 1)
                          for suffix in ('.npz', '.json', '_postprocessed.npz')}
        expected_files.update(f'worker_seed{seed}.log' for seed in (42, 1))
        check(set(report['files']) == expected_files, 'All persistent raw/post/metadata/log files present in receipt')
        for rel, receipt in report['files'].items():
            parts = PurePosixPath(rel)
            check(not parts.is_absolute() and '..' not in parts.parts and '\\' not in rel,
                  'Safe receipt member: ' + rel)
            path = (run / Path(*parts.parts)).resolve()
            check(path.is_relative_to(run) and path.is_file(), 'Receipt member exists inside run: ' + rel)
            check(path.stat().st_size == receipt['bytes'] and sha(path) == receipt['sha256'],
                  'Receipt member bytes/SHA: ' + rel)
        processes = report['processes']
        check(len(processes) == 2 and [p['seed'] for p in processes] == [42, 1], 'Two separate worker invocations')
        for process in processes:
            cmd = process['command']
            seed = process['seed']
            check(len(cmd) == 9 and cmd[1] == '-B' and cmd[3] == '--input' and
                  cmd[5:8] == ['--worker-seed', str(seed), '--worker-dir'], 'Unmodified worker command: seed ' + str(seed))
            check(process['returncode'] == 0 and not process['timed_out'] and process['pid'] > 0,
                  'Successful fresh process: seed ' + str(seed))
            check(process['source_script_sha256'] == SOURCE_SHA and process['input_sha256'] == INPUT_SHA,
                  'Per-launch frozen bytes: seed ' + str(seed))
            check(timestamp(process['finished_at_utc']) >= timestamp(process['started_at_utc']), 'Launch timestamp order')
        check(processes[0]['command'][0] == processes[1]['command'][0] and
              processes[0]['command'][2:5] == processes[1]['command'][2:5] and
              processes[0]['command'][8] == processes[1]['command'][8], 'Same executable/source/input/output directory')
        check(timestamp(processes[1]['started_at_utc']) >= timestamp(processes[0]['finished_at_utc']),
              'Worker runs were sequential independent processes')
        arrays, runs = {}, {}
        for seed in (42, 1):
            meta = read_json(run / f'workers/seed{seed}.json')
            check(meta == report['runs'][str(seed)], f'Seed {seed} metadata equals report')
            check(meta['seed'] == seed and meta['origins'] == expected_origins, f'Seed {seed} original origins')
            check(meta['requested_forecast_config'] == CONFIG and isinstance(meta['effective_forecast_config'], dict)
                  and all(meta['effective_forecast_config'].get(k) == v for k, v in EXPECTED_EFFECTIVE.items()), f'Seed {seed} requested/effective config with documented internal horizon rounding')
            check(meta.get('timesfm_git_commit') == PINNED_COMMIT and meta['timesfm_implementation_sha256'] == PINNED_SOURCE_SHA,
                  f'Seed {seed} implementation bound to verified pinned compile rule')
            check(meta['model_devices'] and all(re.fullmatch(r'cuda(?::\d+)?', d) for d in meta['model_devices']),
                  f'Seed {seed} actual model CUDA device')
            check(isinstance(meta['visible_gpu_count'], int) and meta['visible_gpu_count'] > 0 and
                  len(meta['gpu_names']) == len(meta['gpu_compute_capabilities']) == meta['visible_gpu_count'] and
                  all(isinstance(name, str) and name for name in meta['gpu_names']) and meta['cuda_runtime'],
                  f'Seed {seed} GPU names/count/capabilities/runtime')
            for key in ('checkpoint_sha256', 'timesfm_implementation_sha256'):
                check(re.fullmatch('[0-9a-f]{64}', meta.get(key) or ''), f'Seed {seed} nonempty {key}')
            for key in ('python', 'numpy', 'torch', 'timesfm', 'checkpoint_snapshot'):
                check(isinstance(meta[key], str) and bool(meta[key]) and meta[key] != 'distribution metadata unavailable',
                      f'Seed {seed} recorded identity: {key}')
            for key in ('deterministic_algorithms', 'cudnn_deterministic', 'cudnn_benchmark',
                        'matmul_allow_tf32', 'cudnn_allow_tf32', 'model_training'):
                check(type(meta[key]) is bool, f'Seed {seed} recorded boolean backend flag: {key}')
            check(meta['float32_matmul_precision'] in ('highest', 'high', 'medium'), f'Seed {seed} recorded matmul precision')
            for key in ('loading_and_compile_seconds', 'forecast_seconds'):
                check(np.isfinite(meta[key]) and meta[key] >= 0, f'Seed {seed} valid timing: {key}')
            with np.load(run / f'workers/seed{seed}.npz', allow_pickle=False) as data:
                check(set(data.files) == {'point', 'all_channels', 'benchmark_point'}, f'Seed {seed} original NPZ keys')
                values = {key: data[key].copy() for key in data.files}
            for key, shape in [('point', (30, 24)), ('all_channels', (30, 24, 10)), ('benchmark_point', (30, 24))]:
                check(values[key].shape == shape and values[key].dtype.kind == 'f' and np.isfinite(values[key]).all(),
                      f'Seed {seed} array shape/dtype/finite: {key}')
            clipped = np.maximum(values['point'].astype(np.float64), 0.0)
            check(array_metrics(clipped, values['benchmark_point'])['bytewise_equal'], f'Seed {seed} original point clipping exact')
            clipped_channels = np.maximum(values['all_channels'].astype(np.float64), 0.0)
            with np.load(run / f'workers/seed{seed}_postprocessed.npz', allow_pickle=False) as post:
                expected = {'point': clipped, 'all_channels': clipped_channels,
                            'quantiles': clipped_channels[..., 1:], 'levels': np.arange(1, 10, dtype=np.float64) / 10}
                check(set(post.files) == set(expected), f'Seed {seed} supplementary NPZ keys')
                for key, value in expected.items():
                    check(array_metrics(post[key], value)['bytewise_equal'], f'Seed {seed} independently reconstructed postprocessed {key}')
            values['clipped_channels'] = clipped_channels
            arrays[seed], runs[seed] = values, meta
        for key in IDENTITY:
            check(runs[42][key] == runs[1][key], 'Across-process identity: ' + key)
        comp = {}
        for suffix, point, channels in [('raw', 'point', 'all_channels'), ('clipped', 'benchmark_point', 'clipped_channels')]:
            a, b = arrays[42], arrays[1]
            comp['point_' + suffix] = array_metrics(a[point], b[point])
            comp['all_returned_channels_' + suffix] = array_metrics(a[channels], b[channels])
            comp['all_quantiles_' + suffix] = array_metrics(a[channels][..., 1:], b[channels][..., 1:])
            comp['auxiliary_channel0_' + suffix] = array_metrics(a[channels][..., 0], b[channels][..., 0])
            comp['per_quantile_' + suffix] = {f'{q / 10:.1f}': array_metrics(a[channels][..., q], b[channels][..., q])
                                            for q in range(1, 10)}
        check(comp == report['comparisons'], 'Independent raw/post point/all-channel/all-decile metrics match server')
        exact = comp['point_raw']['array_equal'] and comp['all_returned_channels_raw']['array_equal']
        bitwise = comp['point_raw']['bytewise_equal'] and comp['all_returned_channels_raw']['bytewise_equal']
        check(exact == report['array_equal'] and bitwise == report['bytewise_equal'], 'Server overall exact verdict')
        check(report['verdict'] == ('exactly_equal_for_tested_case' if bitwise else 'differences_observed'), 'Server scientific verdict label')
        with archive.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            check(reader.fieldnames == ['origin'] + [f'h{i}' for i in range(24)], 'Original archive schema')
            archive_rows = list(reader)
        archive_lookup = {}
        for row in archive_rows:
            origin = timestamp(row['origin'])
            check(origin not in archive_lookup, 'Unique archive origin: ' + origin.isoformat())
            archive_lookup[origin] = [float(row[f'h{i}']) for i in range(24)]
        check(all(timestamp(origin) in archive_lookup for origin in expected_origins), 'All 30 exact origins in archive')
        reference = np.array([archive_lookup[timestamp(origin)] for origin in expected_origins], dtype=np.float64)
        check(reference.shape == (30, 24) and np.isfinite(reference).all(), '720 finite aligned archive values')
        raw = arrays[42]['point']
        clipped = arrays[42]['benchmark_point']
        raw_diff = raw.astype(np.float64) - reference
        clipped_diff = clipped - reference
        value_rows = []
        for i, origin in enumerate(expected_origins):
            for h in range(24):
                value_rows.append({'origin': origin, 'horizon_index': h,
                                   'archived_point_mw': float(reference[i, h]), 'seed42_raw_point_mw': float(raw[i, h]),
                                   'seed42_clipped_point_mw': float(clipped[i, h]),
                                   'raw_signed_difference_mw': float(raw_diff[i, h]),
                                   'clipped_signed_difference_mw': float(clipped_diff[i, h]),
                                   'raw_absolute_difference_mw': float(abs(raw_diff[i, h])),
                                   'clipped_absolute_difference_mw': float(abs(clipped_diff[i, h]))})
        write_csv(output / 'archive_720_values.csv', value_rows)
        groups = [('archive_by_origin.csv', [(origin, raw_diff[i], clipped_diff[i]) for i, origin in enumerate(expected_origins)], 'origin'),
                  ('archive_by_horizon.csv', [(h, raw_diff[:, h], clipped_diff[:, h]) for h in range(24)], 'horizon_index')]
        for filename, slices, label in groups:
            rows = []
            for index, delta_raw, delta_clipped in slices:
                rows.append({label: index, 'n_values': int(delta_raw.size),
                             'raw_unequal_values': int(np.count_nonzero(delta_raw)),
                             'clipped_unequal_values': int(np.count_nonzero(delta_clipped)),
                             'raw_max_abs_diff_mw': float(np.abs(delta_raw).max()),
                             'clipped_max_abs_diff_mw': float(np.abs(delta_clipped).max()),
                             'raw_mean_abs_diff_mw': float(np.abs(delta_raw).mean()),
                             'clipped_mean_abs_diff_mw': float(np.abs(delta_clipped).mean())})
            write_csv(output / filename, rows)
        archive_comparison = {'n_windows': 30, 'n_values': 720, 'archive_rows': len(archive_rows),
                              'archive_sha256': sha(archive), 'archive_relative_path': ARCHIVE_REL,
                              'archive_is_postprocessed_point_forecast': True,
                              'raw_vs_archive': delta_distribution(raw, reference),
                              'clipped_vs_archive': delta_distribution(clipped, reference),
                              'negative_raw_values': int(np.count_nonzero(raw < 0)),
                              'raw_disagreements_removed_by_clipping': int(np.count_nonzero((raw_diff != 0) & (clipped_diff == 0))),
                              'interpretation': 'CSV contains original nonnegative point forecasts. Raw-to-archive comparison includes clipping effects. Native bytewise comparison also requires equal dtype; the float64-value field explicitly casts the candidate. No cross-environment equality is assumed.',
                              'limitations': 'Original TimesFM package commit/version was not preserved. Any discrepancy is measured and may reflect implementation/environment differences; this audit does not identify a unique cause.'}
        summary.update(status='passed', evidence_checks_passed=len(summary['checks']),
                       determinism_array_equal=exact, determinism_bytewise_equal=bitwise,
                       comparisons=comp, archive_comparison=archive_comparison,
                       identities={key: runs[42][key] for key in IDENTITY},
                       effective_config_basis=basis,
                       source_report_sha256=sha(report_path), baseline_sha256=sha(baseline_path),
                       input_sha256=INPUT_SHA, n_windows=30, n_seed_runs=2,
                       archived_comparison_values=720)
    except Exception as exc:
        summary.update(status='failed', error_type=type(exc).__name__, error=str(exc),
                       traceback=traceback.format_exc())
    summary['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    summary['evidence_checks_passed'] = sum(item['passed'] for item in summary['checks'])
    summary['evidence_checks_failed'] = sum(not item['passed'] for item in summary['checks'])
    for path in sorted(output.iterdir()):
        if path.is_file():
            summary['files'][path.name] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    write_json(output / 'summary.json', summary)
    print(json.dumps({key: summary[key] for key in ('status', 'evidence_checks_passed', 'evidence_checks_failed')}, indent=2))
    print(output / 'summary.json')
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
