"""POSIX GPU supervisor: seed gate, measured timing, then 12 isolated full jobs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
import uuid
import zipfile

from gpu_runtime import (DEFAULT_CHECKPOINTS, DEFAULT_OUTPUT, FULL, HERE, MODELS, ROOT,
                         child_environment, code_signature, output_scope, sha256,
                         signature, utc_now)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


@contextmanager
def supervisor_lock(path):
    if os.name != 'posix':
        raise RuntimeError('GPU supervision is intended for the authorized POSIX GPU server')
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class StopRequested(Exception):
    pass


def terminate_group(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def verify_config(output, model, seed, manifest):
    seed_root = output / 'predictions' / model / f'seed_{seed}'
    protocol_file = seed_root / 'protocol.json'
    protocol = json.loads(protocol_file.read_text(encoding='utf-8'))
    if protocol.get('execution_family') != 'gpu_separate_full_rerun' or protocol['adapter']['device'] != 'cuda':
        raise ValueError('Only separate GPU receipts can complete a GPU configuration')
    for name, expected in code_signature().items():
        key = str((HERE / name).relative_to(ROOT))
        if protocol['code_sha256'].get(key) != expected:
            raise ValueError(f'GPU source hash mismatch in protocol: {name}')
    records = []
    for job in manifest['jobs']:
        folder = seed_root / job['id']
        receipt_path = folder / 'receipt.json'
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        if (receipt['status'] != 'completed' or receipt['model'] != model or receipt['seed'] != seed or
                receipt['job_id'] != job['id'] or receipt['n_windows'] != job['n_windows'] or
                receipt['input_sha256'] != job['sha256'] or receipt['protocol_sha256'] != sha256(protocol_file)):
            raise ValueError(f'Incomplete or mismatched receipt: {model}/{seed}/{job["id"]}')
        artifact = folder / 'artifact.npz'
        if ((ROOT / receipt['artifact']).resolve() != artifact.resolve() or
                sha256(artifact) != receipt['artifact_sha256'] or
                sha256(folder / 'metrics.json') != receipt['metrics_sha256'] or
                sha256(ROOT / job['npz']) != job['sha256']):
            raise ValueError('GPU receipt content hash or input mismatch')
        if 'csv' in receipt and sha256(ROOT / receipt['csv']) != receipt['csv_sha256']:
            raise ValueError('Original-format point CSV checksum differs')
        commits = list((folder / 'windows').glob('*.npz'))
        if sorted(p.name for p in commits) != [f'{i:06d}.npz' for i in range(job['n_windows'])]:
            raise ValueError('GPU window commit coverage differs')
        with zipfile.ZipFile(artifact) as archive:
            if archive.testzip() is not None:
                raise ValueError('GPU artifact ZIP CRC validation failed')
        records.append(dict(job_id=job['id'], n_windows=job['n_windows'], receipt_sha256=sha256(receipt_path)))
    status = json.loads((output / 'status' / f'{model}_seeds{seed}.json').read_text(encoding='utf-8'))
    total = sum(j['n_windows'] for j in manifest['jobs'])
    if (status['status'] != 'completed' or status['completed_jobs'] != len(records) or
            status['completed_windows'] != total or status['total_windows'] != total):
        raise ValueError('Exit zero alone is insufficient: complete GPU status and all receipts are required')
    return dict(model=model, seed=seed, status='completed', jobs=len(records), windows=total,
                protocol_sha256=sha256(protocol_file), receipts=records)


def measure_estimate(output, manifest, expected_signature):
    counts = {domain: sum(j['n_windows'] for j in manifest['jobs'] if j['domain'] == domain)
              for domain in ('point', 'gefcom')}
    rows = []
    for model in MODELS:
        folder = output / 'timing' / model
        state = json.loads((folder / 'seed_42.json').read_text(encoding='utf-8'))
        if (state['status'] != 'completed' or state['completed_windows'] != 30 or
                state['signature'] != expected_signature or state['output_sha256'] != sha256(folder / 'seed_42.npz')):
            raise ValueError('Missing or altered 30-window GPU timing receipt')
        per_seed = sum(counts[d] * state['domain_seconds'][d]['mean'] for d in counts)
        repetitions = 5 if model.startswith('moirai') else 1
        rows.append(dict(model=model, measured_windows=30, seeds=repetitions,
                         domain_seconds=state['domain_seconds'], estimated_inference_seconds_per_seed=per_seed,
                         estimated_inference_seconds_all_seeds=per_seed*repetitions,
                         model_load_seconds=state['metadata']['load_seconds']))
    result = dict(status='measured', created_at=utc_now(), input_signature=expected_signature,
                  window_counts=counts, models=rows,
                  estimated_forecast_only_seconds=sum(r['estimated_inference_seconds_all_seeds'] for r in rows),
                  limitations='Excludes transfers, environment setup, per-window commit I/O, final analysis and unexpected retries; this is a 30-window extrapolation, not a completion-time guarantee.')
    path = output / 'timing/estimate.json'
    if not path.exists():
        save(path, result)
    print(json.dumps(result), flush=True)
    return result


def run(args):
    output = output_scope(args.output_root)
    expected_signature = signature(args.input, args.manifest)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    pythons = {'chronos2': args.chronos2_python, 'tirex': args.tirex_python,
               'moirai-small': args.moirai_python, 'moirai-base': args.moirai_python}
    configs = [(model, seed) for model in MODELS for seed in ([42, 1, 2, 3, 4] if model.startswith('moirai') else [42])]
    common = ['--output-root', str(output), '--checkpoint-root', str(args.checkpoint_root),
              '--input', str(args.input), '--manifest', str(args.manifest)]
    check_command = [str(args.chronos2_python), '-B', str(HERE / 'gpu_determinism.py'), 'run',
                     '--chronos2-python', str(args.chronos2_python), '--tirex-python', str(args.tirex_python),
                     '--worker-timeout', str(args.check_timeout)] + common
    timing_commands = [[str(pythons[m]), '-B', str(HERE / 'gpu_determinism.py'), 'worker',
                        '--phase', 'timing', '--model', m, '--seed', '42'] + common for m in MODELS]
    full_commands = [[str(pythons[m]), '-B', str(HERE / 'gpu_runner.py'), '--model', m, '--seed', str(s),
                      '--output-root', str(output), '--checkpoint-root', str(args.checkpoint_root),
                      '--determinism-input', str(args.input), '--manifest', str(args.manifest),
                      '--max-seconds', str(args.config_timeout)] for m, s in configs]
    if args.dry_run:
        print(json.dumps(dict(stage=args.stage, input_signature=expected_signature,
                              check=check_command, timing=timing_commands, full=full_commands), indent=2))
        return 0
    for python in set(pythons.values()):
        if not python.is_file():
            raise ValueError(f'Configured environment Python does not exist: {python}')
    with supervisor_lock(output / 'locks/gpu_supervisor.lock'):
        status_path = output / 'supervisor/status.json'
        started = time.monotonic()
        state = dict(status='running', started_at=utc_now(), pid=os.getpid(), stage=args.stage,
                     input_signature=expected_signature, configured_pythons={k: str(v) for k, v in pythons.items()},
                     completed_configs=[], total_configs=len(configs))
        save(status_path, state)

        def launch(command, label, timeout, seed=42):
            if (output / 'STOP').exists():
                raise StopRequested('GPU STOP marker exists')
            log_path = output / 'logs' / f'{label}.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            begin = time.monotonic()
            with log_path.open('a', encoding='utf-8') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           env=child_environment(seed), start_new_session=True)
                state.update(current_step=label, child_pid=process.pid, step_started_at=utc_now(), command=command)
                save(status_path, state)
                try:
                    while process.poll() is None:
                        if (output / 'STOP').exists():
                            # Full workers also check this marker between atomic commits.
                            if label.startswith('full_'):
                                try:
                                    process.wait(timeout=30)
                                except subprocess.TimeoutExpired:
                                    terminate_group(process)
                            else:
                                terminate_group(process)
                            raise StopRequested('GPU STOP marker requested a checkpoint pause')
                        if time.monotonic()-begin > timeout or time.monotonic()-started > args.total_timeout:
                            terminate_group(process)
                            raise TimeoutError(f'GPU step or total timeout: {label}')
                        time.sleep(1)
                except BaseException:
                    terminate_group(process)
                    raise
            state.update(child_returncode=process.returncode, updated_at=utc_now())
            save(status_path, state)
            if process.returncode != 0:
                raise RuntimeError(f'{label} exited {process.returncode}; inspect {log_path}')

        try:
            if args.stage in ('all', 'check'):
                launch(check_command, 'determinism', args.check_timeout*5)
            if args.stage == 'check':
                state.update(status='checks_completed', finished_at=utc_now())
                save(status_path, state)
                return 0
            gate = json.loads((output / 'determinism/summary.json').read_text(encoding='utf-8'))
            if gate.get('status') != 'passed' or any(gate.get(k) != v for k, v in expected_signature.items()):
                raise RuntimeError('Matching passed GPU determinism gate required before timing/full runs')
            if args.stage in ('all', 'timing'):
                for model, command in zip(MODELS, timing_commands):
                    launch(command, f'timing_{model}', args.check_timeout)
            estimate = measure_estimate(output, manifest, expected_signature)
            state['forecast_only_estimate_seconds'] = estimate['estimated_forecast_only_seconds']
            if args.stage == 'timing':
                state.update(status='timing_completed', finished_at=utc_now())
                save(status_path, state)
                return 0
            for (model, seed), command in zip(configs, full_commands):
                launch(command, f'full_{model}_seed{seed}', args.config_timeout+120, seed)
                verified = verify_config(output, model, seed, manifest)
                save(output / 'supervisor/receipts' / f'{model}_seed{seed}.json', verified)
                state['completed_configs'].append(dict(model=model, seed=seed, jobs=verified['jobs'], windows=verified['windows']))
                save(status_path, state)
            state.update(status='completed', finished_at=utc_now(), elapsed_seconds=time.monotonic()-started)
            save(status_path, state)
            return 0
        except StopRequested as exc:
            state.update(status='paused', error=str(exc), finished_at=utc_now())
            save(status_path, state)
            return 75
        except BaseException as exc:
            state.update(status='failed', error=str(exc), traceback=traceback.format_exc(), finished_at=utc_now())
            save(status_path, state)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chronos2-python', type=Path, required=True)
    parser.add_argument('--tirex-python', type=Path, required=True)
    parser.add_argument('--moirai-python', type=Path, required=True)
    parser.add_argument('--stage', choices=('all', 'check', 'timing', 'full'), default='all')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--checkpoint-root', type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument('--input', type=Path, default=FULL / 'determinism/input.npz')
    parser.add_argument('--manifest', type=Path, default=FULL / 'input/manifest.json')
    parser.add_argument('--check-timeout', type=int, default=1800)
    parser.add_argument('--config-timeout', type=int, default=10800)
    parser.add_argument('--total-timeout', type=int, default=86400)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.check_timeout, args.config_timeout, args.total_timeout) <= 0:
        parser.error('All timeout values must be positive')
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
