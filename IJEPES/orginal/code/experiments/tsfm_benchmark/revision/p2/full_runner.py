"""T13 full inference: immutable per-window commits, RNG-exact resume, original CSV schemas.

Only prepared frozen inputs are consumed. Both quantile-head determinism checks must
pass before any full inference. No packages are installed and no manuscript is edited.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback
import uuid

import numpy as np

from full_model_adapter import (FullModelAdapter, LEVELS, MODEL_IDS, Q99, ROOT,
                                capture_rng, postprocess, restore_rng, seed_all, sha256)

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
FULL = ROOT / 'revision/results/p2/full'
sys.path.insert(0, str(BENCH))
from common import dm_test, mae, rmse, skill
from run_gefcom_tsfm import pinball


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_replace(temp, path, timeout_seconds=30.0, retry_seconds=0.05):
    """Retry transient Windows sharing failures without removing the old target."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            Path(temp).replace(path)
            return
        except OSError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f'Atomic replace remained blocked for {timeout_seconds}s: '
                    f'{temp} -> {path}; last WinError {exc.winerror}; '
                    'existing target and temporary file preserved'
                ) from exc
            time.sleep(min(retry_seconds, remaining))


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as writer:
        json.dump(value, writer, sort_keys=True, indent=2, allow_nan=False)
        writer.write('\n'); writer.flush(); os.fsync(writer.fileno())
    atomic_replace(temp, path)


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('wb') as writer:
        np.savez_compressed(writer, **arrays)
        writer.flush(); os.fsync(writer.fileno())
    atomic_replace(temp, path)


def atomic_csv(path, rows, fields):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as writer:
        out = csv.DictWriter(writer, fieldnames=fields)
        out.writeheader(); out.writerows(rows)
        writer.flush(); os.fsync(writer.fileno())
    atomic_replace(temp, path)


class ProcessLock:
    """OS-backed lock: crashes release it; a stale PID never authorizes a second writer."""
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.path.open('xb') as writer:
                writer.write(b'0')
        except FileExistsError:
            pass
        self.handle = self.path.open('r+b')
        try:
            if os.name == 'nt':
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise RuntimeError(f'Existing writer holds {self.path}') from exc
        return self

    def __exit__(self, *args):
        self.handle.close()


def checked_output_root(path):
    path = Path(path).resolve()
    if path != FULL.resolve() and FULL.resolve() not in path.parents:
        raise ValueError('All outputs must remain inside revision/results/p2/full')
    return path


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    jobs = manifest['jobs']
    if not jobs or len({j['id'] for j in jobs}) != len(jobs):
        raise ValueError('Empty or duplicate job manifest')
    for job in jobs:
        if job['domain'] not in ('point', 'gefcom') or job['n_windows'] <= 0:
            raise ValueError(f'Invalid job metadata: {job}')
        if Path(job['id']).name != job['id'] or '/' in job['id'] or '\\' in job['id']:
            raise ValueError('Job ids must be plain names')
    gef = [j for j in jobs if j['domain'] == 'gefcom']
    seen_tracks = set()
    previous_track = None
    previous_zone = 0
    for job in gef:
        if job['series'] != previous_track:
            if job['series'] in seen_tracks:
                raise ValueError('GEFCom tracks must remain contiguous')
            seen_tracks.add(job['series'])
            previous_track, previous_zone = job['series'], 0
        if int(job['zone']) <= previous_zone:
            raise ValueError('GEFCom zones must follow the original ascending order')
        previous_zone = int(job['zone'])
    return manifest, jobs


def load_inputs(job):
    path = (ROOT / job['npz']).resolve()
    if FULL.resolve() not in path.parents:
        raise ValueError('Prepared inputs must reside in the declared full output scope')
    if sha256(path) != job['sha256']:
        raise ValueError(f'Prepared input checksum changed: {job["id"]}')
    with np.load(path, allow_pickle=False) as source:
        values = {key: source[key].copy() for key in source.files}
    n = job['n_windows']
    if values['contexts'].shape != (n, 168) or values['targets'].shape != (n, 24):
        raise ValueError('Prepared context/target shape mismatch')
    for key in ('contexts', 'targets'):
        if not np.isfinite(values[key]).all():
            raise ValueError(f'Nonfinite {key}')
    for key in ('origins', 'window_ids', 'source_indices'):
        if values[key].shape != (n,):
            raise ValueError(f'Prepared {key} shape mismatch')
    if len(set(values['window_ids'].tolist())) != n:
        raise ValueError('Duplicate window ids')
    if job['domain'] == 'point':
        if values['persistence'].shape != (n, 24) or not np.array_equal(values['persistence'], values['contexts'][:, -24:]):
            raise ValueError('Persistence must match the original un-clipped last-24-hours baseline')
    else:
        if values['baseline_deciles'].shape != (n, 9, 24) or not np.isfinite(values['baseline_deciles']).all():
            raise ValueError('Invalid original GEFCom baseline')
    return values


def check_gate(path, device=None, threads=None):
    gate = json.loads(Path(path).read_text(encoding='utf-8'))
    if gate.get('status') != 'passed' or set(gate.get('models', [])) != {'chronos2', 'tirex'}:
        raise RuntimeError('Both quantile-head determinism checks must pass first')
    if gate.get('seeds') != [42, 1] or gate.get('windows_per_seed') != 30:
        raise RuntimeError('The required 30-window/two-seed gate is missing')
    if gate.get('adapter_sha256') != sha256(HERE / 'full_model_adapter.py'):
        raise RuntimeError('The adapter differs from the one used for determinism checks')
    for model in ('chronos2', 'tirex'):
        result = gate.get('results', {}).get(model, {})
        if result.get('status') != 'passed' or result.get('all_bytewise_equal') is not True:
            raise RuntimeError(f'Incomplete deterministic evidence: {model}')
    if device is not None and gate.get('device') != device:
        raise RuntimeError('Determinism gate device does not match this run')
    if threads is not None and gate.get('threads') != threads:
        raise RuntimeError('Determinism gate thread count does not match this run')
    return gate


def protocol_for(adapter, seed, manifest_path, gate_path):
    metadata = dict(adapter.metadata); metadata.pop('load_seconds', None)
    files = [HERE / 'full_model_adapter.py', Path(__file__), BENCH / 'common.py',
             BENCH / 'run_chronos_elia.py', BENCH / 'run_gefcom_tsfm.py']
    return dict(schema=1, adapter=metadata, seed=seed, python=sys.version, platform=platform.platform(),
                context=168, horizon=24, batch_size=1, univariate=True, covariates=False, fine_tuning=False,
                point_samples=20 if adapter.label.startswith('moirai') else 0,
                probability_samples=500 if adapter.label.startswith('moirai') else 0,
                seed_reset='after_model_initialization; point each series/year; GEF each track, continuous across zones',
                input_manifest=str(Path(manifest_path).resolve().relative_to(ROOT)),
                input_manifest_sha256=sha256(manifest_path),
                determinism_gate_sha256=sha256(gate_path),
                code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in files})


def freeze_protocol(path, protocol):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != protocol:
            raise RuntimeError(f'Run input/config/code changed: preserve existing artifacts before a new run ({path})')
    else:
        atomic_json(path, protocol)
    return sha256(path)


def validate_window(path, index, inputs, protocol_hash):
    with np.load(path, allow_pickle=False) as data:
        if int(data['index']) != index or str(data['protocol_sha256']) != protocol_hash:
            raise ValueError(f'Window checkpoint identity mismatch: {path}')
        if str(data['window_id']) != str(inputs['window_ids'][index]) or str(data['origin']) != str(inputs['origins'][index]):
            raise ValueError('Window checkpoint alignment mismatch')
        if not np.array_equal(data['target'], inputs['targets'][index]):
            raise ValueError('Window checkpoint target mismatch')
        expected = hashlib.sha256(np.ascontiguousarray(inputs['contexts'][index]).tobytes()).hexdigest()
        if str(data['context_sha256']) != expected:
            raise ValueError('Window checkpoint context mismatch')
        if data['point'].shape != (24,) or data['quantiles'].shape != (9, 24):
            raise ValueError('Window checkpoint forecast shape mismatch')
        for key in ('point', 'point_raw', 'quantiles', 'quantiles_raw', 'samples', 'quantiles99', 'quantiles99_raw'):
            if key in data.files and not np.isfinite(data[key]).all():
                raise ValueError(f'Nonfinite checkpoint values: {path}')
        restore_rng(data)


def finish_job(job, folder, inputs, model, seed, protocol_hash, protocol_file, export_root):
    n = job['n_windows']
    collected = {}
    elapsed = []
    for index in range(n):
        path = folder / 'windows' / f'{index:06d}.npz'
        validate_window(path, index, inputs, protocol_hash)
        with np.load(path, allow_pickle=False) as values:
            for key in ('point', 'point_raw', 'quantiles', 'quantiles_raw', 'samples', 'quantiles99', 'quantiles99_raw'):
                if key in values.files:
                    collected.setdefault(key, []).append(values[key].copy())
            elapsed.append(float(values['seconds']))
    arrays = {key: np.stack(values) for key, values in collected.items()}
    arrays.update(predictions=arrays['point'].copy(), targets=inputs['targets'], origins=inputs['origins'],
                  window_ids=inputs['window_ids'], source_indices=inputs['source_indices'],
                  levels=LEVELS, seconds=np.asarray(elapsed), complete=np.array(True),
                  model=np.array(model), seed=np.array(seed), domain=np.array(job['domain']),
                  series=np.array(job['series']), year=np.array(job['year']), zone=np.array(job['zone']),
                  protocol_sha256=np.array(protocol_hash), input_sha256=np.array(job['sha256']))
    if 'quantiles99' in arrays:
        arrays['levels99'] = Q99
    if job['domain'] == 'point':
        arrays['persistence'] = inputs['persistence']
    else:
        arrays['baseline_dec'] = inputs['baseline_deciles']
    artifact = folder / 'artifact.npz'
    atomic_npz(artifact, **arrays)
    if job['domain'] == 'point':
        tag = f'{model}_{job["series"]}_{job["year"]}_raw'
        errors = arrays['point'] - inputs['targets']
        baseline_errors = inputs['persistence'] - inputs['targets']
        statistic, probability = dm_test(errors, baseline_errors)
        metrics = dict(tag=tag, n_days=n, rmse=rmse(errors), mae=mae(errors),
                       pers_rmse=rmse(baseline_errors), skill=skill(rmse(errors), rmse(baseline_errors)),
                       dm_stat=statistic, dm_p=probability, sec_per_window=float(np.mean(elapsed)))
        fields = ['origin'] + [f'h{i}' for i in range(24)]
        csv_file = export_root / f'{tag}.csv'
        rows = [dict(origin=str(origin), **{f'h{h}': float(pred[h]) for h in range(24)})
                for origin, pred in zip(inputs['origins'], arrays['point'])]
        atomic_csv(csv_file, rows, fields)
    else:
        pb = pinball(inputs['targets'], arrays['quantiles'], LEVELS)
        baseline_pb = pinball(inputs['targets'], inputs['baseline_deciles'], LEVELS)
        metrics = dict(model=model, track=job['series'], zone=job['zone'], n_days=n,
                       pinball_dec=pb, pinball_dec_baseline=baseline_pb,
                       pinball_skill=1 - pb / baseline_pb, sec_per_window=float(np.mean(elapsed)))
        if 'quantiles99' in arrays:
            metrics['pinball_99'] = pinball(inputs['targets'], arrays['quantiles99'], Q99)
        # The original runner exposes its nominal 500-path parameter also for native heads.
        metrics['num_samples'] = 500
        csv_file = None
    atomic_json(folder / 'metrics.json', metrics)
    receipt = dict(status='completed', model=model, seed=seed, job_id=job['id'],
                   n_windows=n, domain=job['domain'], series=job['series'], year=job['year'], zone=job['zone'],
                   artifact=str(artifact.relative_to(ROOT)), artifact_sha256=sha256(artifact),
                   input_sha256=job['sha256'], protocol_file=str(protocol_file.relative_to(ROOT)),
                   protocol_sha256=protocol_hash, metrics_sha256=sha256(folder / 'metrics.json'),
                   inference_seconds=float(sum(elapsed)), completed_at=utc_now())
    if csv_file is not None:
        receipt.update(csv=str(csv_file.relative_to(ROOT)), csv_sha256=sha256(csv_file))
    atomic_json(folder / 'receipt.json', receipt)
    return receipt


def existing_receipt(folder, job, inputs, protocol_hash):
    receipt_path = folder / 'receipt.json'
    if not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if (receipt['status'] != 'completed' or receipt['n_windows'] != job['n_windows'] or
            receipt['input_sha256'] != job['sha256'] or receipt['protocol_sha256'] != protocol_hash):
        raise ValueError('Existing completion receipt does not match the frozen job')
    if sha256(folder / 'artifact.npz') != receipt['artifact_sha256']:
        raise ValueError('Completed artifact hash mismatch')
    if sha256(folder / 'metrics.json') != receipt['metrics_sha256']:
        raise ValueError('Completed metrics hash mismatch')
    if 'csv' in receipt and sha256(ROOT / receipt['csv']) != receipt['csv_sha256']:
        raise ValueError('Completed original-format CSV hash mismatch')
    with np.load(folder / 'artifact.npz', allow_pickle=False) as artifact:
        if not bool(artifact['complete']) or not np.array_equal(artifact['window_ids'], inputs['window_ids']):
            raise ValueError('Completed artifact alignment mismatch')
    # The final RNG is restored even for a completed zone so the next zone is exact.
    validate_window(folder / 'windows' / f'{job["n_windows"]-1:06d}.npz', job['n_windows'] - 1, inputs, protocol_hash)
    return receipt


def refresh_original_summaries(all_jobs, seed_root, export_root, model):
    point_by_year, gef_rows = {}, []
    gef_jobs = [j for j in all_jobs if j['domain'] == 'gefcom']
    for job in all_jobs:
        folder = seed_root / job['id']
        if not (folder / 'receipt.json').exists():
            continue
        metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        if job['domain'] == 'point':
            point_by_year.setdefault(job['year'], []).append(metrics)
        else:
            gef_rows.append(metrics)
    for year, rows in point_by_year.items():
        expected = sum(j['domain'] == 'point' and j['year'] == year for j in all_jobs)
        if len(rows) == expected:
            atomic_csv(export_root / f'summary_{model}_{year}.csv', rows, list(rows[0]))
    if gef_jobs and len(gef_rows) == len(gef_jobs):
        atomic_csv(export_root / f'gefcom_{model}.csv', gef_rows, list(gef_rows[0]))


def execute(args):
    output = checked_output_root(args.output_root)
    # Acquire before writing status or loading weights. Independent invocations of
    # the same model cannot clobber one another even when their seed lists differ.
    with ProcessLock(output / 'locks' / f'{args.model}.lock'):
        return execute_locked(args)


def execute_locked(args):
    output = checked_output_root(args.output_root)
    manifest_path, gate_path = Path(args.manifest).resolve(), Path(args.gate).resolve()
    _, all_jobs = load_manifest(manifest_path)
    check_gate(gate_path, args.device, args.threads)
    seeds = args.seeds if args.seeds is not None else ([42, 1, 2, 3, 4] if args.model.startswith('moirai') else [42])
    if len(seeds) != len(set(seeds)) or any(s not in (42, 1, 2, 3, 4) for s in seeds):
        raise ValueError('Invalid seeds')
    if not args.model.startswith('moirai') and seeds != [42]:
        raise ValueError('Full quantile-head runs use seed 42 after the separate two-seed check')
    jobs = [j for j in all_jobs if args.domain == 'all' or j['domain'] == args.domain]
    if args.jobs:
        if set(args.jobs) - {j['id'] for j in jobs}:
            raise ValueError('Unknown selected jobs')
        jobs = [j for j in jobs if j['id'] in args.jobs]
    for track in {j['series'] for j in jobs if j['domain'] == 'gefcom'}:
        expected = {j['id'] for j in all_jobs if j['domain'] == 'gefcom' and j['series'] == track}
        selected = {j['id'] for j in jobs if j['domain'] == 'gefcom' and j['series'] == track}
        if expected != selected:
            raise ValueError('GEFCom zone selections must contain a complete track to preserve RNG order')
    job_order = {j['id']: i for i, j in enumerate(all_jobs)}
    jobs.sort(key=lambda j: job_order[j['id']])
    if not jobs:
        raise ValueError('No jobs selected')
    run_id = f'{args.model}_seeds' + '-'.join(map(str, seeds))
    status_path = output / 'status' / f'{run_id}.json'
    start = time.perf_counter()
    state = dict(status='loading', run_id=run_id, model=args.model, seeds=seeds,
                 pid=os.getpid(), started_at=utc_now(), device=args.device, threads=args.threads,
                 selected_jobs=len(jobs) * len(seeds), total_windows=sum(j['n_windows'] for j in jobs) * len(seeds),
                 newly_computed_windows=0, completed_windows=0, completed_jobs=0, reused_jobs=0)
    atomic_json(status_path, state)

    def hard_timeout():
        atomic_json(output / 'status' / f'{run_id}_timeout.json',
                    dict(status='timeout', pid=os.getpid(), max_seconds=args.max_seconds, timestamp=utc_now()))
        print(f'HARD TIMEOUT after {args.max_seconds} seconds; last atomic checkpoint preserved.', flush=True)
        os._exit(124)

    timer = threading.Timer(args.max_seconds, hard_timeout); timer.daemon = True; timer.start()
    try:
        adapter = FullModelAdapter(args.model, device=args.device, threads=args.threads)
        state.update(status='running', model_metadata=adapter.metadata)
        atomic_json(status_path, state)
        for seed in seeds:
            seed_root = output / 'predictions' / args.model / f'seed_{seed}'
            export_root = output / 'results_extended' / args.model / f'seed_{seed}'
            with ProcessLock(seed_root / 'writer.lock'):
                protocol_file = seed_root / 'protocol.json'
                protocol_hash = freeze_protocol(protocol_file, protocol_for(adapter, seed, manifest_path, gate_path))
                current_track = None
                for job in jobs:
                    if job['domain'] == 'point' or current_track != job['series']:
                        seed_all(seed)
                    current_track = job['series'] if job['domain'] == 'gefcom' else None
                    inputs = load_inputs(job)
                    folder = seed_root / job['id']; windows = folder / 'windows'
                    windows.mkdir(parents=True, exist_ok=True)
                    if existing_receipt(folder, job, inputs, protocol_hash) is not None:
                        state['completed_jobs'] += 1; state['reused_jobs'] += 1
                        state['completed_windows'] += job['n_windows']
                        state.update(seed=seed, job_id=job['id'], completed_in_job=job['n_windows'])
                        atomic_json(status_path, state)
                        continue
                    existing = sorted(windows.glob('*.npz'))
                    expected_names = [f'{i:06d}.npz' for i in range(len(existing))]
                    if [p.name for p in existing] != expected_names or len(existing) > job['n_windows']:
                        raise ValueError(f'Noncontiguous window commits: {job["id"]}')
                    for index, path in enumerate(existing):
                        validate_window(path, index, inputs, protocol_hash)
                    state['completed_windows'] += len(existing)
                    for index in range(len(existing), job['n_windows']):
                        if Path(args.stop_file).exists() or (args.stop_after is not None and state['newly_computed_windows'] >= args.stop_after):
                            state.update(status='paused_at_checkpoint', stopped_at=utc_now(), elapsed_seconds=time.perf_counter()-start)
                            atomic_json(status_path, state)
                            print(json.dumps({k:v for k,v in state.items() if k!='model_metadata'}), flush=True)
                            return 0
                        tick = time.perf_counter()
                        raw = adapter.predict(inputs['contexts'][index], job['domain'])
                        forecasts = postprocess(raw, inputs['contexts'][index], job['series'])
                        elapsed = time.perf_counter() - tick
                        payload = dict(**forecasts, **capture_rng(), index=np.array(index),
                                       origin=np.array(str(inputs['origins'][index])),
                                       window_id=np.array(str(inputs['window_ids'][index])),
                                       target=inputs['targets'][index], seconds=np.array(elapsed),
                                       context_sha256=np.array(hashlib.sha256(np.ascontiguousarray(inputs['contexts'][index]).tobytes()).hexdigest()),
                                       protocol_sha256=np.array(protocol_hash))
                        atomic_npz(windows / f'{index:06d}.npz', **payload)
                        state['newly_computed_windows'] += 1
                        state['completed_windows'] += 1
                        state.update(seed=seed, job_id=job['id'], completed_in_job=index+1,
                                     total_in_job=job['n_windows'], last_window=str(inputs['window_ids'][index]),
                                     last_seconds=elapsed, updated_at=utc_now(), elapsed_seconds=time.perf_counter()-start)
                        atomic_json(status_path, state)
                        if (index+1) % 25 == 0 or index+1 == job['n_windows']:
                            print(json.dumps({k:v for k,v in state.items() if k!='model_metadata'}), flush=True)
                    finish_job(job, folder, inputs, args.model, seed, protocol_hash, protocol_file, export_root)
                    state['completed_jobs'] += 1
                    refresh_original_summaries(all_jobs, seed_root, export_root, args.model)
                    atomic_json(status_path, state)
                # A crash after receipt commit but before summary commit must be
                # repairable by a resume with no new model inference.
                refresh_original_summaries(all_jobs, seed_root, export_root, args.model)
        state.update(status='completed', finished_at=utc_now(), elapsed_seconds=time.perf_counter()-start)
        atomic_json(status_path, state)
        print(json.dumps({k:v for k,v in state.items() if k!='model_metadata'}), flush=True)
        return 0
    except BaseException as exc:
        state.update(status='failed', failed_at=utc_now(), error_type=type(exc).__name__,
                     error=str(exc), traceback=traceback.format_exc())
        atomic_json(status_path, state)
        raise
    finally:
        timer.cancel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=MODEL_IDS)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--domain', choices=['all', 'point', 'gefcom'], default='all')
    parser.add_argument('--jobs', nargs='+')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--manifest', type=Path, default=FULL / 'input/manifest.json')
    parser.add_argument('--gate', type=Path, default=FULL / 'determinism/summary.json')
    parser.add_argument('--output-root', type=Path, default=FULL)
    parser.add_argument('--stop-file', type=Path, default=FULL / 'STOP')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--max-seconds', type=int, default=24*3600)
    args = parser.parse_args()
    if args.threads <= 0 or args.max_seconds <= 0 or (args.stop_after is not None and args.stop_after <= 0):
        parser.error('Threads, timeout and stop-after must be positive')
    raise SystemExit(execute(args))


if __name__ == '__main__':
    main()
