"""Independent numerical acceptance of received T13 GPU results and final tables.

No inference/analysis functions are imported. NumPy formulas below use archived
point/quantile predictions; MOIRAI empirical quantiles are NEVER recomputed here.
Run only after the archive receiver and full_analysis have both completed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[7]
P2 = ROOT / 'revision/results/p2'
FULL = P2 / 'full'
FINAL = P2 / 'final_acceptance'
OLD = ('chronos-small', 'chronos-base', 'bolt-small', 'bolt-base', 'timesfm25')
NEW = ('chronos2', 'moirai-small', 'moirai-base', 'tirex')
MODELS = OLD + NEW
SAMPLING = {'chronos-small', 'chronos-base', 'moirai-small', 'moirai-base'}
OUTSIDE = {'timesfm25', 'tirex', 'moirai-small', 'moirai-base'}
SEEDS = (42, 1, 2, 3, 4)
ZONES = {'wind': tuple(range(1, 11)), 'solar': (1, 2, 3), 'load': (1,), 'price': (1,)}
POINT_METRICS = ('rmse', 'mae', 'skill')
PROB_METRICS = ('pinball_dec', 'pinball_dec_baseline', 'pinball_skill', 'pinball_99')
RTOL, ATOL = 1e-12, 1e-12


def seed_set(model):
    return SEEDS if model in SAMPLING else (42,)


def numeric(value):
    if value is None or str(value).strip().casefold() in ('', 'nan', 'none'):
        return float('nan')
    return float(value)


def integer(value):
    result = numeric(value)
    if not math.isfinite(result) or int(result) != result:
        raise ValueError(f'Not an integer: {value}')
    return int(result)


def boolean(value):
    if value is True or str(value).casefold() == 'true':
        return True
    if value is False or str(value).casefold() == 'false':
        return False
    raise ValueError(f'Not a Boolean: {value}')


def average(values, allow_all_missing=False):
    array = np.asarray(values, dtype=np.float64)
    if allow_all_missing and np.isnan(array).all():
        return float('nan')
    if not len(array) or not np.isfinite(array).all():
        raise ValueError('Missing/invalid members in a numerical aggregation')
    return float(np.sum(array, dtype=np.float64) / len(array))


def sample_sd(values):
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1 or np.isnan(array).all():
        return float('nan')
    mean = average(array)
    return float(np.sqrt(np.sum((array - mean) ** 2, dtype=np.float64) / (len(array)-1)))


def point_formula(prediction, target, persistence):
    error = prediction.astype(np.float64) - target.astype(np.float64)
    baseline = persistence.astype(np.float64) - target.astype(np.float64)
    rmse = float(np.sqrt(np.sum(error * error, dtype=np.float64) / error.size))
    pers = float(np.sqrt(np.sum(baseline * baseline, dtype=np.float64) / baseline.size))
    if pers <= 0:
        raise ValueError('Undefined persistence skill')
    return dict(rmse=rmse, mae=float(np.sum(np.abs(error), dtype=np.float64) / error.size),
                pers_rmse=pers, skill=1-rmse/pers)


def pinball_formula(target, quantiles, levels):
    residual = target.astype(np.float64)[:, None, :] - quantiles.astype(np.float64)
    tau = np.asarray(levels, dtype=np.float64)[None, :, None]
    loss = np.where(residual >= 0, tau * residual, (tau-1) * residual)
    return float(np.sum(loss, dtype=np.float64) / loss.size)


class Audit:
    def __init__(self, args):
        self.args = args
        self.comparisons, self.hashes, self.outputs = [], {}, {}
        self.structural_checks = 0
        self.delivery_files = {}
        self.counts = {}

    def ensure(self, condition, description):
        self.structural_checks += 1
        if not condition:
            raise ValueError(description)

    def path(self, relative):
        parsed = PurePosixPath(relative)
        self.ensure(not parsed.is_absolute() and '..' not in parsed.parts and '\\' not in relative,
                    'Unsafe recorded source path')
        path = (ROOT / relative).resolve()
        self.ensure(ROOT in path.parents, 'Source escaped the research workspace')
        return path

    def hash(self, path):
        path = Path(path).resolve()
        before = path.stat()
        key = path.relative_to(ROOT).as_posix() if ROOT in path.parents else str(path)
        if key in self.hashes:
            old = self.hashes[key]
            self.ensure(old['bytes'] == before.st_size and old['mtime_ns'] == before.st_mtime_ns,
                        'A previously checked source changed during acceptance')
            return old['sha256']
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4*1024*1024), b''):
                value.update(block)
        after = path.stat()
        self.ensure((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Source changed while hashing')
        self.hashes[key] = dict(sha256=value.hexdigest(), bytes=before.st_size, mtime_ns=before.st_mtime_ns)
        return value.hexdigest()

    def json(self, path):
        self.hash(path)
        with Path(path).open('r', encoding='utf-8') as source:
            return json.load(source)

    def delivered(self, path):
        path = Path(path).resolve()
        key = path.relative_to(ROOT).as_posix()
        self.ensure(key in self.delivery_files, 'Scientific source is absent from the received manifest: ' + key)
        entry = self.delivery_files[key]
        self.ensure(path.stat().st_size == entry['bytes'] and self.hash(path) == entry['sha256'],
                    'Received scientific source differs from its archive manifest: ' + key)

    def number(self, table, metric, reported, expected, **labels):
        value = numeric(reported)
        if math.isnan(expected):
            passed, error, tolerance = math.isnan(value), None, None
        else:
            tolerance = ATOL + RTOL*abs(expected)
            error = abs(value-expected) if math.isfinite(value) else None
            passed = math.isfinite(value) and error <= tolerance
        self.comparisons.append(dict(table=table, metric=metric, **labels, reported=value,
                                     recomputed=expected, absolute_error=error, allowed_error=tolerance, passed=passed))
        self.ensure(passed, f'Numeric mismatch: {table}/{labels}/{metric}: reported={value}, recomputed={expected}')

    def table(self, name, keys):
        path = self.args.analysis_dir / name
        self.ensure(path.relative_to(ROOT).as_posix() in self.analysis_manifest['output_sha256'], 'Table is absent from analysis manifest')
        self.ensure(self.hash(path) == self.analysis_manifest['output_sha256'][path.relative_to(ROOT).as_posix()],
                    'Analysis table checksum differs: ' + name)
        with path.open('r', encoding='utf-8-sig', newline='') as source:
            rows = list(csv.DictReader(source))
        indexed = {}
        for row in rows:
            key = tuple(integer(row[k]) if k in ('seed', 'year', 'zone') else row[k] for k in keys)
            self.ensure(key not in indexed, 'Duplicate key in ' + name)
            indexed[key] = row
        return rows, indexed

    def prepare(self):
        received = self.json(self.args.receive_receipt)
        package = self.json(self.args.receive_receipt.with_name('archive_receipt.json'))
        self.ensure(received['status'] == 'verified_complete' and package['status'] == 'packaged_verified', 'Delivery is not verified complete')
        for field in ('archive_sha256', 'archive_bytes', 'manifest_sha256', 'manifest_member', 'completion', 'delivery_id'):
            self.ensure(received[field] == package[field], 'Receiver/package receipt disagreement: ' + field)
        self.ensure(received['receiver_sha256'] == self.hash(Path(__file__).with_name('gpu_receive_results.py')),
                    'Receiver source differs from the verified delivery receipt')
        manifest_path = self.path(package['manifest_member'])
        self.ensure(manifest_path.stat().st_size == package['manifest_bytes'] and
                    self.hash(manifest_path) == package['manifest_sha256'], 'Delivered file manifest checksum or byte count differs')
        manifest = self.json(manifest_path)
        self.ensure(manifest['completion'] == package['completion'] and manifest['delivery_id'] == package['delivery_id'],
                    'Delivery manifest identity differs')
        self.ensure(len(manifest['files']) == package['file_count'] == received['verified_payload_files'], 'Delivery file counts differ')
        self.ensure(received['archive_members'] == package['file_count']+1, 'Delivery member count excludes or duplicates its manifest')
        self.ensure(sum(f['bytes'] for f in manifest['files']) == package['total_payload_bytes'] == received['verified_payload_bytes'],
                    'Delivery payload byte counts differ')
        self.delivery_files = {item['path']: item for item in manifest['files']}
        self.ensure(len(self.delivery_files) == len(manifest['files']), 'Duplicate delivery file entries')
        if self.args.archive is not None:
            self.ensure(self.args.archive.stat().st_size == package['archive_bytes'] and self.hash(self.args.archive) == package['archive_sha256'],
                        'Optional local archive rehash differs')
        completion = received['completion']
        for key, value in dict(pipeline_exit=0, pipeline_stage='gpu_inference_and_producer_audit_complete',
                               completed_configs=12, full_jobs=312, full_windows=53472, moirai_audited_jobs=260).items():
            self.ensure(completion[key] == value, 'Incomplete final delivery: ' + key)
        input_path = FULL / 'input/manifest.json'
        self.ensure(completion['input_manifest_sha256'] == self.hash(input_path), 'Input manifest differs from received GPU cohort')
        self.jobs = self.json(input_path)['jobs']
        self.point_jobs = [j for j in self.jobs if j['domain'] == 'point']
        self.gef_jobs = [j for j in self.jobs if j['domain'] == 'gefcom']
        self.ensure(len(self.jobs) == 26 and len(self.point_jobs) == 11 and len(self.gef_jobs) == 15, 'Input job grid differs')
        self.ensure(sum(j['n_windows'] for j in self.point_jobs) == 4016 and sum(j['n_windows'] for j in self.gef_jobs) == 440,
                    'Frozen point or GEF window count differs')
        self.inputs = {}
        for job in self.jobs:
            path = self.path(job['npz'])
            self.ensure(self.hash(path) == job['sha256'], 'Frozen numerical input differs')
            with np.load(path, allow_pickle=False) as source:
                fields = ['contexts', 'targets', 'origins', 'window_ids', 'source_indices',
                          'persistence' if job['domain'] == 'point' else 'baseline_deciles']
                self.inputs[job['id']] = {k: source[k].copy() for k in fields}
            self.ensure(np.isfinite(self.inputs[job['id']]['targets']).all() and
                        np.isfinite(self.inputs[job['id']]['contexts']).all(), 'Nonfinite frozen context or target')
        expected_windows = set()
        for model in NEW:
            for seed in seed_set(model):
                for job in self.jobs:
                    prefix = self.args.prediction_root.relative_to(ROOT).as_posix() + f'/{model}/seed_{seed}/{job["id"]}/windows/'
                    expected_windows.update(prefix + f'{i:06d}.npz' for i in range(job['n_windows']))
        listed_windows = {key for key in self.delivery_files if key.startswith(self.args.prediction_root.relative_to(ROOT).as_posix() + '/') and '/windows/' in key and key.endswith('.npz')}
        self.ensure(listed_windows == expected_windows and len(listed_windows) == 53472, 'Received RNG checkpoint manifest coverage differs')
        audit_path = self.args.analysis_dir / 'moirai_samplecheck.json'
        self.delivered(audit_path)
        producer = self.json(audit_path)
        self.ensure(producer['status'] == 'passed_complete' and not producer['fixture'] and
                    producer['verified_jobs'] == producer['expected_jobs'] == 260, 'Remote MOIRAI audit is incomplete')
        self.ensure(producer['input_manifest_sha256'] == self.hash(input_path) and
                    producer['prediction_root'] == self.args.prediction_root.relative_to(ROOT).as_posix(), 'Remote audit refers to a different cohort')
        self.ensure(producer['audit_script_sha256'] == self.hash(Path(__file__).with_name('full_analysis_samplecheck.py')),
                    'Remote producer audit source checksum differs')
        self.producer = producer
        self.producer_rows = {(r['model'], r['seed'], r['job_id']): r for r in producer['records']}
        expected_audit = {(m, s, j['id']) for m in ('moirai-small', 'moirai-base') for s in SEEDS for j in self.jobs}
        self.ensure(len(producer['records']) == 260 and set(self.producer_rows) == expected_audit, 'Remote audit job grid differs')
        self.analysis_manifest = self.json(self.args.analysis_dir / 'analysis_manifest.json')
        self.ensure(self.analysis_manifest['status'] == 'complete' and self.analysis_manifest['point_seed_rows'] == 275 and
                    self.analysis_manifest['probability_seed_zone_rows'] == 375 and
                    self.analysis_manifest['prediction_root'] == self.args.prediction_root.relative_to(ROOT).as_posix(), 'Final analysis has not completed for this GPU cohort')
        self.counts.update(receiver_manifest_files=len(self.delivery_files), received_rng_window_commits=len(listed_windows))

    def artifact(self, model, seed, job):
        folder = self.args.prediction_root / model / f'seed_{seed}' / job['id']
        path, receipt_path = folder / 'artifact.npz', folder / 'receipt.json'
        protocol_path, metrics_path = folder.parent / 'protocol.json', folder / 'metrics.json'
        for source in (path, receipt_path, protocol_path, metrics_path):
            self.delivered(source)
        receipt, protocol = self.json(receipt_path), self.json(protocol_path)
        self.ensure(receipt['status'] == 'completed' and receipt['model'] == model and receipt['seed'] == seed and
                    receipt['job_id'] == job['id'] and receipt['n_windows'] == job['n_windows'], 'Artifact receipt identity differs')
        self.ensure(receipt['artifact_sha256'] == self.hash(path) and receipt['metrics_sha256'] == self.hash(metrics_path) and
                    receipt['protocol_sha256'] == self.hash(protocol_path) and receipt['input_sha256'] == job['sha256'], 'Artifact receipt hashes differ')
        self.ensure(str(protocol['adapter']['device']).startswith('cuda') and protocol['seed'] == seed and
                    protocol['point_samples'] == (20 if model.startswith('moirai') else 0) and
                    protocol['probability_samples'] == (500 if model.startswith('moirai') else 0), 'Wrong device or sampling budget')
        if model.startswith('moirai'):
            row = self.producer_rows[model, seed, job['id']]
            self.ensure(row['status'] == 'passed' and row['all_bytewise_equal'] is True and row['n_windows'] == job['n_windows'] and
                        row['receipt_sha256'] == self.hash(receipt_path) and row['artifact'] == path.relative_to(ROOT).as_posix(), 'Remote numerical audit is stale')
            for field in ('artifact_sha256', 'input_sha256', 'protocol_sha256', 'metrics_sha256'):
                self.ensure(row[field] == receipt[field], 'Remote audit hash binding differs: ' + field)
            for package in ('numpy', 'scipy'):
                self.ensure(self.producer[package] == protocol['adapter']['versions'][package], 'Producer audit environment differs')
        values = self.inputs[job['id']]
        with np.load(path, allow_pickle=False) as archive:
            self.ensure(bool(archive['complete']) and int(archive['seed']) == seed and str(archive['model']) == model, 'NPZ identity differs')
            for key in ('targets', 'origins', 'window_ids', 'source_indices'):
                self.ensure(np.array_equal(archive[key], values[key]), 'NPZ numerical window alignment differs: ' + key)
            keys = ('point', 'persistence') if job['domain'] == 'point' else ('quantiles', 'levels', 'baseline_dec')
            loaded = {k: archive[k].copy() for k in keys}
            if job['domain'] == 'gefcom' and model.startswith('moirai'):
                loaded.update(quantiles99=archive['quantiles99'].copy(), levels99=archive['levels99'].copy())
        self.ensure(all(np.isfinite(v).all() for v in loaded.values()), 'Nonfinite scientific prediction array')
        return loaded, path

    def points(self):
        rows, indexed = self.table('point_seed.csv', ('model', 'seed', 'series', 'year'))
        expected = {(m, s, j['series'], j['year']) for m in MODELS for s in seed_set(m) for j in self.point_jobs}
        self.ensure(len(rows) == 275 and set(indexed) == expected, 'Combined 275-row point seed grid differs')
        recomputed, new_values = [], {}
        for model in NEW:
            for seed in seed_set(model):
                for job in self.point_jobs:
                    data, path = self.artifact(model, seed, job)
                    inputs = self.inputs[job['id']]
                    self.ensure(data['point'].shape == inputs['targets'].shape == (job['n_windows'], 24), 'Point shape differs')
                    self.ensure(np.array_equal(data['persistence'], inputs['contexts'][:, -24:]) and
                                np.array_equal(data['persistence'], inputs['persistence']), 'Persistence is not the original unclipped last-24-hour baseline')
                    metrics = point_formula(data['point'], inputs['targets'], data['persistence'])
                    labels = dict(model=model, seed=seed, series=job['series'], year=job['year'])
                    key = (model, seed, job['series'], job['year'])
                    reported = indexed[key]
                    self.ensure(integer(reported['n_days']) == job['n_windows'] and reported['source'] == path.relative_to(ROOT).as_posix(),
                                'Point table source or denominator differs')
                    for metric, value in metrics.items():
                        self.number('point_seed.csv', metric, reported[metric], value, **labels)
                    new_values[key] = metrics
                    recomputed.append(dict(labels, n_days=job['n_windows'], **metrics))
        summaries, summary_index = self.table('point_summary.csv', ('model', 'series', 'year'))
        expected_summary = {(m, j['series'], j['year']) for m in MODELS for j in self.point_jobs}
        self.ensure(len(summaries) == 99 and set(summary_index) == expected_summary, 'Combined 99-cell point grid differs')
        aggregate_rows = []
        for model, series, year in sorted(expected_summary):
            reported = summary_index[model, series, year]
            self.ensure(integer(reported['n_seeds']) == len(seed_set(model)) and
                        {int(s) for s in reported['seeds'].split(';')} == set(seed_set(model)), 'Point aggregation seed set differs')
            record = dict(model=model, series=series, year=year, n_seeds=len(seed_set(model)))
            for metric in POINT_METRICS:
                values = [new_values[(model, seed, series, year)][metric] if model in NEW else numeric(indexed[model, seed, series, year][metric])
                          for seed in seed_set(model)]
                for suffix, value in (('mean', average(values)), ('sd', sample_sd(values))):
                    name = metric + '_' + suffix
                    self.number('point_summary.csv', name, reported[name], value, model=model, series=series, year=year)
                    record[name] = value
            aggregate_rows.append(record)
        self.outputs['new_point_seed_recomputed.csv'] = recomputed
        self.outputs['point_summary_recomputed.csv'] = aggregate_rows
        self.counts.update(new_point_artifacts_recomputed=len(recomputed), new_point_summary_cells=sum(r['model'] in NEW for r in aggregate_rows),
                           combined_point_seed_rows=len(rows), combined_point_summary_cells=len(summaries))
        self.ensure(self.counts['new_point_artifacts_recomputed'] == 132 and self.counts['new_point_summary_cells'] == 44,
                    'New point recomputation grid differs')

    def probabilities(self):
        rows, indexed = self.table('gefcom_zone_seed.csv', ('model', 'seed', 'track', 'zone'))
        expected = {(m, s, t, z) for m in MODELS for s in seed_set(m) for t, zones in ZONES.items() for z in zones}
        self.ensure(len(rows) == 375 and set(indexed) == expected, 'Combined 375-row GEF seed-zone grid differs')
        numerical, recomputed = {}, []
        for model in NEW:
            for seed in seed_set(model):
                for job in self.gef_jobs:
                    data, path = self.artifact(model, seed, job)
                    target = self.inputs[job['id']]['targets']
                    self.ensure(data['quantiles'].shape == (len(target), 9, 24) and
                                np.array_equal(data['levels'], np.arange(1, 10, dtype=float)/10), 'Nine-decile forecast grid differs')
                    self.ensure(np.array_equal(data['baseline_dec'], self.inputs[job['id']]['baseline_deciles']), 'GEF climatology baseline differs')
                    loss = pinball_formula(target, data['quantiles'], data['levels'])
                    baseline = pinball_formula(target, data['baseline_dec'], data['levels'])
                    self.ensure(baseline > 0, 'Nonpositive probabilistic baseline loss')
                    metrics = dict(pinball_dec=loss, pinball_dec_baseline=baseline, pinball_skill=1-loss/baseline, pinball_99=float('nan'))
                    if model.startswith('moirai'):
                        self.ensure(data['quantiles99'].shape == (len(target), 99, 24) and
                                    np.array_equal(data['levels99'], np.arange(1, 100, dtype=float)/100), '99-quantile forecast grid differs')
                        metrics['pinball_99'] = pinball_formula(target, data['quantiles99'], data['levels99'])
                    key = (model, seed, job['series'], job['zone'])
                    labels = dict(model=model, seed=seed, track=job['series'], zone=job['zone'])
                    reported = indexed[key]
                    self.ensure(integer(reported['n_days']) == len(target) and integer(reported['n_hours']) == target.size and
                                reported['source'] == path.relative_to(ROOT).as_posix(), 'GEF table source or denominator differs')
                    for metric, value in metrics.items():
                        self.number('gefcom_zone_seed.csv', metric, reported[metric], value, **labels)
                    numerical[key] = metrics
                    recomputed.append(dict(labels, n_days=len(target), n_hours=target.size, **metrics))
        tracks, track_index = self.table('gefcom_track_seed.csv', ('model', 'seed', 'track'))
        expected_tracks = {(m, s, t) for m in MODELS for s in seed_set(m) for t in ZONES}
        self.ensure(len(tracks) == 100 and set(track_index) == expected_tracks, 'GEF track-seed grid differs')
        track_values, track_output = {}, []
        for model, seed, track in sorted(expected_tracks):
            reported = track_index[model, seed, track]
            selected = [indexed[model, seed, track, zone] for zone in ZONES[track]]
            self.ensure(integer(reported['n_zones']) == integer(reported['n_expected_zones']) == len(ZONES[track]),
                        'GEF track has missing zones, including the required ten wind zones')
            self.ensure(integer(reported['n_days']) == sum(integer(r['n_days']) for r in selected) and
                        integer(reported['n_hours']) == sum(integer(r['n_hours']) for r in selected), 'GEF track denominator differs')
            record = dict(model=model, seed=seed, track=track, n_zones=len(ZONES[track]))
            for metric in PROB_METRICS:
                values = [numerical[model, seed, track, zone][metric] if model in NEW else numeric(indexed[model, seed, track, zone][metric])
                          for zone in ZONES[track]]
                value = average(values, allow_all_missing=metric == 'pinball_99')
                self.number('gefcom_track_seed.csv', metric, reported[metric], value, model=model, seed=seed, track=track)
                record[metric] = value
            track_values[model, seed, track] = record
            track_output.append(record)
        summary, summary_index = self.table('gefcom_track_summary.csv', ('model', 'track'))
        expected_summary = {(m, t) for m in MODELS for t in ZONES}
        self.ensure(len(summary) == 36 and set(summary_index) == expected_summary, 'GEF 36-cell checkpoint-track grid differs')
        self.track_summary, output = {}, []
        for model, track in sorted(expected_summary):
            reported = summary_index[model, track]
            self.ensure(integer(reported['n_seeds']) == len(seed_set(model)) and
                        {int(s) for s in reported['seeds'].split(';')} == set(seed_set(model)), 'GEF seed aggregation denominator differs')
            record = dict(model=model, track=track, n_seeds=len(seed_set(model)))
            for metric in PROB_METRICS:
                values = [track_values[model, seed, track][metric] for seed in seed_set(model)]
                for suffix, value in (('mean', average(values, allow_all_missing=metric == 'pinball_99')), ('sd', sample_sd(values))):
                    name = metric + '_' + suffix
                    self.number('gefcom_track_summary.csv', name, reported[name], value, model=model, track=track)
                    record[name] = value
            self.track_summary[model, track] = record
            output.append(record)
        self.outputs['new_gefcom_zone_seed_recomputed.csv'] = recomputed
        self.outputs['gefcom_track_seed_recomputed.csv'] = track_output
        self.outputs['gefcom_track_summary_recomputed.csv'] = output
        self.counts.update(new_gefcom_seed_zone_artifacts_recomputed=len(recomputed), combined_gefcom_seed_zone_rows=len(rows),
                           combined_gefcom_track_seed_rows=len(tracks), combined_gefcom_summary_cells=len(summary),
                           remote_moirai_audit_records_hash_bound=len(self.producer_rows))
        self.ensure(len(recomputed) == 180, 'New GEF 180-row artifact grid differs')

    def mechanisms(self, exclude_load):
        prefix = 'mechanism_exclude_load' if exclude_load else 'mechanism'
        tracks = [track for track in ZONES if not (exclude_load and track == 'load')]
        scope_label = 'exclude_load_sensitivity' if exclude_load else 'primary_all_four_tracks'
        checkpoints, checkpoint_index = self.table(prefix + '_checkpoint_track.csv', ('model', 'track'))
        self.ensure(set(checkpoint_index) == {(m, t) for m in MODELS for t in tracks}, 'Mechanism checkpoint-track grid differs')
        for model, track in checkpoint_index:
            row = checkpoint_index[model, track]
            mechanism = 'sampling' if model in SAMPLING else 'quantile_head'
            distribution = ('parametric_distribution_mixture_samples' if model.startswith('moirai') else
                            'autoregressive_token_samples' if model.startswith('chronos-') else 'not_applicable')
            self.ensure(row['mechanism'] == mechanism and row['sampling_distribution'] == distribution and
                        boolean(row['outside_chronos']) == (model in OUTSIDE) and row['track_scope'] == scope_label,
                        'Declared mechanism classification differs')
            self.ensure(integer(row['n_seeds']) == len(seed_set(model)), 'Mechanism repeated-seed count differs')
            for metric in ('pinball_skill_mean', 'pinball_skill_sd'):
                self.number(prefix + '_checkpoint_track.csv', metric, row[metric], self.track_summary[model, track][metric], model=model, track=track)
        pairs, pair_index = self.table(prefix + '_pair_contrasts.csv', ('scope', 'track', 'quantile_head', 'sampling'))
        patterns, pattern_index = self.table(prefix + '_pattern_status.csv', ('scope',))
        scopes = {'all_nine_checkpoints': set(MODELS), 'outside_Chronos_family': OUTSIDE}
        self.ensure(set(pattern_index) == {(scope,) for scope in scopes}, 'Mechanism pattern scope grid differs')
        expected_pairs, recalculated, classifications = set(), [], []
        for scope, allowed in scopes.items():
            heads, samples = sorted(allowed-SAMPLING), sorted(allowed & SAMPLING)
            all_deltas, track_deltas = [], []
            for track in tracks:
                head_mean = average([self.track_summary[m, track]['pinball_skill_mean'] for m in heads])
                sample_mean = average([self.track_summary[m, track]['pinball_skill_mean'] for m in samples])
                group_delta = head_mean-sample_mean
                track_deltas.append(group_delta)
                for head in heads:
                    for sample in samples:
                        key = (scope, track, head, sample)
                        expected_pairs.add(key)
                        self.ensure(key in pair_index, 'A requested mechanism pair-track comparison is missing')
                        row = pair_index[key]
                        self.ensure(row['track_scope'] == scope_label, 'Mechanism comparison track scope differs')
                        delta = self.track_summary[head, track]['pinball_skill_mean']-self.track_summary[sample, track]['pinball_skill_mean']
                        values = dict(delta_skill_head_minus_sampling=delta, heads_group_mean=head_mean,
                                      sampling_group_mean=sample_mean, group_delta=group_delta)
                        labels = dict(scope=scope, track=track, quantile_head=head, sampling=sample)
                        for name, value in values.items():
                            self.number(prefix + '_pair_contrasts.csv', name, row[name], value, **labels)
                        all_deltas.append(delta)
                        recalculated.append(dict(labels, track_scope=scope_label, **values))
            positive = sum(value > 0 for value in all_deltas)
            macro = average(track_deltas)
            label = 'supported' if positive == len(all_deltas) else 'partially_supported' if macro > 0 else 'not_supported'
            reported = pattern_index[scope,]
            self.ensure(reported['status'] == label and reported['track_scope'] == scope_label, 'Declared macro mechanism conclusion differs')
            for field, value in dict(positive_pair_track_contrasts=positive, total_pair_track_contrasts=len(all_deltas),
                                     positive_group_tracks=sum(d > 0 for d in track_deltas), total_tracks=len(tracks)).items():
                self.ensure(integer(reported[field]) == value, 'Mechanism support count differs: ' + field)
            self.number(prefix + '_pattern_status.csv', 'equal_track_mean_group_delta', reported['equal_track_mean_group_delta'], macro, scope=scope)
            expected_count = (60 if exclude_load else 80) if scope == 'all_nine_checkpoints' else (12 if exclude_load else 16)
            self.ensure(len(all_deltas) == expected_count, 'Mechanism pair-track denominator differs')
            self.counts[prefix + '_' + scope + '_pair_track_contrasts'] = len(all_deltas)
            classifications.append(dict(scope=scope, track_scope=scope_label, status=label,
                                         positive_pair_track_contrasts=positive, total_pair_track_contrasts=len(all_deltas),
                                         positive_group_tracks=sum(d > 0 for d in track_deltas), total_tracks=len(tracks),
                                         equal_track_mean_group_delta=macro))
        self.ensure(set(pair_index) == expected_pairs and len(pairs) == len(expected_pairs), 'Unexpected or duplicate mechanism comparisons')
        self.outputs[prefix + '_pair_contrasts_recomputed.csv'] = recalculated
        self.outputs[prefix + '_pattern_status_recomputed.csv'] = classifications
        self.counts[prefix + '_pair_track_contrasts'] = len(pairs)
        return classifications


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--receive-receipt', type=Path, default=P2 / 'gpu_delivery/gpu_final_20261206/receive_receipt.json')
    parser.add_argument('--analysis-dir', type=Path, default=P2 / 'analysis')
    parser.add_argument('--prediction-root', type=Path, default=FULL / 'gpu/predictions')
    parser.add_argument('--archive', type=Path, help='Optional independent rehash of the downloaded compressed archive')
    parser.add_argument('--output-dir', type=Path, default=FINAL)
    args = parser.parse_args()
    for name in ('receive_receipt', 'analysis_dir', 'prediction_root', 'output_dir'):
        setattr(args, name, getattr(args, name).resolve())
    if args.output_dir != FINAL.resolve() and FINAL.resolve() not in args.output_dir.parents:
        parser.error('Acceptance output must remain within revision/results/p2/final_acceptance')
    if args.prediction_root != (FULL / 'gpu/predictions').resolve():
        parser.error('Only the final complete GPU prediction cohort is eligible')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Preserve existing acceptance evidence; choose a fresh subdirectory for another run')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = Audit(args)
    result = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                  checker_sha256=audit.hash(Path(__file__)), python=sys.version, numpy=np.__version__,
                  numeric_tolerance=dict(relative=RTOL, absolute=ATOL),
                  sample_sd='sqrt(sum((seed_value-seed_mean)^2)/(n_seeds-1)); missing for a single seed',
                  probability_aggregation='equal complete-zone weights within each seed, then equal seed weights; no pooling by hours or zones across tracks',
                  boundaries=dict(model_inference=False, local_MOIRAI_empirical_quantile_recomputation=False,
                                  old_five_raw_predictions_recomputed=False, old_aggregate_inputs='combined published seed tables, hash-bound to analysis_manifest',
                                  DM_calibration_PIT_postrelease_and_E4_statistics_recomputed=False,
                                  repeated_hash_scan_of_all_individual_RNG_files=False,
                                  individual_RNG_coverage='all 53472 names checked against the received manifest; the receiver already verified their bytes',
                                  optional_archive_rehash=args.archive is not None))
    error = None
    try:
        audit.prepare()
        audit.points()
        audit.probabilities()
        result['mechanism_classifications'] = audit.mechanisms(False) + audit.mechanisms(True)
        result['status'] = 'passed'
    except Exception as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        error = exc
    finally:
        result.update(finished_at=datetime.now(timezone.utc).isoformat(), counts=audit.counts,
                      structural_checks=audit.structural_checks, numeric_comparisons=len(audit.comparisons),
                      numeric_comparisons_passed=sum(row['passed'] for row in audit.comparisons), source_sha256=audit.hashes)
        finite_errors = [r['absolute_error'] for r in audit.comparisons if r['absolute_error'] is not None]
        result['maximum_absolute_numeric_difference'] = max(finite_errors, default=0)
        for name, rows in audit.outputs.items():
            write_csv(args.output_dir / name, rows)
        write_csv(args.output_dir / 'numeric_comparisons.csv', audit.comparisons)
        with (args.output_dir / 'summary.json').open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'counts', 'numeric_comparisons', 'maximum_absolute_numeric_difference')}, indent=2))
    if error is not None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
