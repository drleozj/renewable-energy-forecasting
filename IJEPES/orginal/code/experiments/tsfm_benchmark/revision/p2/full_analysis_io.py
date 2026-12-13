"""Strict, read-only inputs for T13 P2 derived analyses; no model imports/inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
ROOT = HERE.parents[6]
REV = ROOT / "revision/results"
FULL = REV / "p2/full"
OUT = REV / "p2/analysis"
sys.path[:0] = [str(BENCH), str(BENCH / "revision")]
from common import daily_windows, load_series, persistence_forecast, rmse, mae, skill
from e3_contamination import files_for, safe_dm
from e2b_decomposition import expected_zone, zone_metrics, nine_deciles, METRICS, parse_inputs
from run_gefcom_tsfm import DECILES, ZONES, pinball

SEEDS = (42, 1, 2, 3, 4)
OLD = ("chronos-small", "chronos-base", "bolt-small", "bolt-base", "timesfm25")
NEW = ("chronos2", "moirai-small", "moirai-base", "tirex")
MODELS = OLD + NEW
SAMPLING = {"chronos-small", "chronos-base", "moirai-small", "moirai-base"}
TASKS = ("solar", "wind", "wind_total", "load")
HORIZONS = [f"h{i}" for i in range(24)]


def seeds(model):
    return SEEDS if model in SAMPLING else (42,)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_prediction(path, origins, hashes):
    hashes[relative(path)] = sha256(path)
    frame = pd.read_csv(path)
    frame["origin"] = pd.to_datetime(frame.origin, utc=True)
    dates = pd.DatetimeIndex(pd.to_datetime(origins, utc=True))
    require(not frame.origin.duplicated().any(), f"Duplicate origins: {path}")
    require(set(frame.origin) == set(dates), f"Window set differs: {path}")
    values = frame.set_index("origin").loc[dates, HORIZONS].to_numpy(dtype=float)
    require(np.isfinite(values).all(), f"Nonfinite predictions: {path}")
    return values


def checked_prediction_root(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    require(path.is_relative_to((REV / "p2/full").resolve()) and path.name == "predictions",
            "Prediction root must be a predictions directory within workspace revision/results/p2/full")
    return path


def run_sample_audit(fixture=False, fixture_root=None, prediction_root=None):
    """One batch read-only audit in the already existing MOIRAI environment."""
    python = Path("D:/soft/anaconda3/envs/paper1-moirai/python.exe")
    require(python.is_file(), "Existing producer MOIRAI Python is required; do not install packages")
    command = [str(python), "-B", str(HERE / "full_analysis_samplecheck.py")]
    if fixture:
        command.append("--fixture")
        if fixture_root is not None:
            command += ["--fixture-root", str(fixture_root)]
    if prediction_root is not None:
        command += ["--prediction-root", str(checked_prediction_root(prediction_root))]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    require(result.returncode == 0, "Producer-environment sample audit failed:\n" + result.stdout + result.stderr)
    return OUT / ("moirai_fixture_samplecheck.json" if fixture else "moirai_samplecheck.json")


def archived_protocol_sha256(protocol, public_sha256):
    """Match the frozen array to the original protocol and the sanitized public copy."""
    path = relative(protocol)
    if not path.startswith("revision/results/p2/full/gpu/predictions/"):
        return public_sha256
    link = ROOT / "provenance/protocol_digests.json"
    require(sha256(link) == "5bb09c254ded51eaed3ae6802a63a7dcae2ca25b27b30fb89339c1b47c7c936e", "Protocol provenance index changed")
    pair = json.loads(link.read_text(encoding="utf-8"))[path]
    require(pair["published"] == public_sha256, "Unexpected metadata digest in public receipt")
    return pair["original"]


class Inputs:
    def __init__(self):
        path = FULL / "input/manifest.json"
        self.manifest = json.loads(path.read_text(encoding="utf-8"))
        self.manifest_sha256 = sha256(path)
        self.hashes = {relative(path): sha256(path)}
        self.jobs = self.manifest["jobs"]
        self.arrays = {}
        self.artifacts = {}
        self.errors = {}
        self.archive_errors = {}
        self.baselines = {}
        self.point_sources = {}
        self.inventory = []
        require(len(self.jobs) == 26, "Expected 11 point cells + 15 GEFCom zones")
        require(len({j["id"] for j in self.jobs}) == 26, "Duplicate job IDs")
        expected = {f"point__{s}__{y}" for s in (*TASKS, "aemo_wind", "dkasc_solar")
                    for y in ((2025,) if s == "dkasc_solar" else (2024, 2025))}
        expected |= {f"gefcom__{t}__zone{z}" for t, zones in ZONES.items() for z in zones}
        require({j["id"] for j in self.jobs} == expected, "Input job grid differs")
        for name, digest in self.manifest["source_sha256"].items():
            require(sha256(ROOT / name) == digest, f"Frozen source changed: {name}")
            self.hashes[name] = digest
        for j in self.jobs:
            path = ROOT / j["npz"]
            require(sha256(path) == j["sha256"], f"Frozen input hash differs: {path}")
            self.hashes[relative(path)] = j["sha256"]
            with np.load(path, allow_pickle=False) as z:
                a = {k: z[k].copy() for k in z.files}
            n = j["n_windows"]
            require(a["contexts"].shape == (n, 168), j["id"] + " context shape")
            require(a["targets"].shape == (n, 24), j["id"] + " target shape")
            require(len(set(a["window_ids"])) == n, j["id"] + " window IDs not unique")
            require(np.isfinite(a["contexts"]).all() and np.isfinite(a["targets"]).all(), "Nonfinite input")
            if j["domain"] == "point":
                wins = list(daily_windows(load_series(j["series"]), j["year"], 168))
                np.testing.assert_array_equal(a["contexts"], np.stack([w[1] for w in wins]))
                np.testing.assert_array_equal(a["targets"], np.stack([w[2] for w in wins]))
                np.testing.assert_array_equal(a["persistence"], np.stack([persistence_forecast(w[1]) for w in wins]))
                np.testing.assert_array_equal(pd.to_datetime(a["origins"], utc=True), pd.DatetimeIndex([w[0] for w in wins]))
            else:
                y, base, _, _ = expected_zone(j["series"], j["zone"])
                np.testing.assert_array_equal(a["targets"], y)
                np.testing.assert_array_equal(a["baseline_deciles"], base)
            self.arrays[j["id"]] = a
        require(sum(j["n_windows"] for j in self.jobs if j["domain"] == "point") == 4016, "Point denominator")
        require(sum(j["n_windows"] for j in self.jobs if j["domain"] == "gefcom") == 440, "GEF denominator")

    def load_old_point(self):
        for j in self.jobs:
            if j["domain"] != "point":
                continue
            a = self.arrays[j["id"]]
            archive = files_for(j["series"], j["year"])
            self.baselines[j["id"]] = {"persistence_unclipped": a["persistence"] - a["targets"]}
            for label in ("mstl-autoarima", "persistence"):
                if label in archive:
                    self.baselines[j["id"]][label] = read_prediction(archive[label], a["origins"], self.hashes) - a["targets"]
            for model in OLD:
                self.archive_errors[(model, j["id"])] = read_prediction(archive[model], a["origins"], self.hashes) - a["targets"]
                for seed in seeds(model):
                    path = (REV / "point_predictions" / f"{model}_seed{seed}_{j['series']}_{j['year']}_raw.csv"
                            if model in SAMPLING else archive[model])
                    key = (model, seed, j["id"])
                    self.errors[key] = read_prediction(path, a["origins"], self.hashes) - a["targets"]
                    self.point_sources[key] = relative(path)
        require(len(self.errors) == 143, "Old point grid must contain 13 runs x 11 cells")

    def load_new(self, metadata_only=False, sample_audit=None, prediction_root=None):
        """Read only completed receipts; never regard a file's existence as completion."""
        prediction_root = checked_prediction_root(prediction_root or FULL / "predictions")
        audit_records, audit = {}, None
        if sample_audit is not None:
            audit = json.loads(Path(sample_audit).read_text(encoding="utf-8"))
            require(audit["audit_script_sha256"] == sha256(HERE / "full_analysis_samplecheck.py"), "Stale native sample audit code")
            require(audit["common_sha256"] == sha256(BENCH / "common.py"), "Stale native sample audit metrics code")
            require(audit["input_manifest_sha256"] == self.manifest_sha256, "Native sample audit input manifest differs")
            require(audit["prediction_root"] == relative(prediction_root), "Native sample audit prediction cohort differs")
            require(audit["status"] in ("passed_complete", "passed_available_pending_remaining"), "Native audit did not pass")
            audit_records = {(r["model"], r["seed"], r["job_id"]): r for r in audit["records"]}
            require(len(audit_records) == len(audit["records"]), "Duplicated native audit records")
            self.hashes[relative(sample_audit)] = sha256(sample_audit)
        for model in NEW:
            for seed in seeds(model):
                for j in self.jobs:
                    folder = prediction_root / model / f"seed_{seed}" / j["id"]
                    path, receipt = folder / "artifact.npz", folder / "receipt.json"
                    row = dict(model=model, seed=seed, job_id=j["id"], domain=j["domain"],
                               series=j["series"], year=j["year"], zone=j["zone"], n_expected=j["n_windows"])
                    if not receipt.exists() or not path.exists():
                        self.inventory.append({**row, "status": "pending", "complete": False})
                        continue
                    r = json.loads(receipt.read_text(encoding="utf-8"))
                    require(r["status"] == "completed", f"Receipt not completed: {receipt}")
                    require(r["n_windows"] == j["n_windows"], f"Receipt window denominator: {receipt}")
                    require(r["input_sha256"] == j["sha256"], f"Receipt input provenance: {receipt}")
                    require(r.get("protocol_sha256"), f"Missing protocol provenance: {receipt}")
                    protocol = ROOT / r["protocol_file"]
                    require(protocol.resolve() == (folder.parent / "protocol.json").resolve(), f"Wrong protocol path: {receipt}")
                    require(sha256(protocol) == r["protocol_sha256"], f"Protocol hash mismatch: {receipt}")
                    self.hashes[relative(protocol)] = r["protocol_sha256"]
                    configuration = json.loads(protocol.read_text(encoding="utf-8"))
                    require(configuration["input_manifest_sha256"] == self.manifest_sha256, "Protocol input manifest differs")
                    for k, expected in (("seed", seed), ("context", 168), ("horizon", 24), ("batch_size", 1),
                                        ("univariate", True), ("covariates", False), ("fine_tuning", False)):
                        require(configuration[k] == expected, f"Frozen protocol {k} differs")
                    require(configuration["point_samples"] == (20 if model in SAMPLING else 0), "Protocol point sampling budget")
                    require(configuration["probability_samples"] == (500 if model in SAMPLING else 0), "Protocol probability sampling budget")
                    for name, digest in configuration["code_sha256"].items():
                        require(sha256(ROOT / name) == digest, f"Inference source changed after frozen protocol: {name}")
                        self.hashes[relative(ROOT / name)] = digest
                    for key, value in (("model", model), ("seed", seed), ("job_id", j["id"])):
                        require(r[key] == value, f"Wrong receipt {key}: {receipt}")
                    require(r["artifact_sha256"] == sha256(path), f"Artifact hash differs: {path}")
                    self.hashes[relative(path)] = r["artifact_sha256"]
                    self.hashes[relative(receipt)] = sha256(receipt)
                    metrics_path = folder / "metrics.json"
                    require(sha256(metrics_path) == r["metrics_sha256"], f"Metrics hash mismatch: {receipt}")
                    self.hashes[relative(metrics_path)] = r["metrics_sha256"]
                    reported = json.loads(metrics_path.read_text(encoding="utf-8"))
                    producer_record = None
                    if model in SAMPLING:
                        producer_record = audit_records.get((model, seed, j["id"]))
                        if producer_record is None and metadata_only:
                            self.inventory.append({**row, "status": "pending_producer_audit_next_preflight", "complete": False})
                            continue
                        require(producer_record is not None, "Missing producer-environment exact sample audit: " + str(path))
                        require(producer_record["all_bytewise_equal"] and producer_record["status"] == "passed", "Native raw/quantile checks failed")
                        require(audit["numpy"] == configuration["adapter"]["versions"]["numpy"] and audit["scipy"] == configuration["adapter"]["versions"]["scipy"], "Native audit environment differs")
                        for k in ("artifact_sha256", "input_sha256", "protocol_sha256", "metrics_sha256"):
                            require(producer_record[k] == r[k], f"Native audit stale {k}")
                        require(producer_record["receipt_sha256"] == sha256(receipt), "Native audit completion receipt changed")
                        require(producer_record["artifact"] == relative(path), "Native audit artifact comes from a different cohort")
                    metric_differences = {}

                    def check_metric(key, expected):
                        if producer_record is not None:
                            # Exact producer verification is hash-bound above. Main tables
                            # use the uniform analysis environment, never these JSON scalars.
                            np.testing.assert_array_equal(reported[key], producer_record["reproduced_metrics"][key], err_msg=f"Producer reported {key}")
                        # JSON scalar recomputation can differ by ULPs across
                        # Linux/Windows SciPy/NumPy builds; NPZ arrays remain exact.
                        metric_differences[key] = float(expected - reported[key])
                        np.testing.assert_allclose(reported[key], expected, rtol=1e-12, atol=1e-12,
                                                   err_msg=f"Cross-environment metric discrepancy: {key}")
                    a = self.arrays[j["id"]]
                    with np.load(path, allow_pickle=False) as z:
                        require(bool(z["complete"]) and int(z["seed"]) == seed and str(z["model"]) == model, f"Wrong artifact identity: {path}")
                        require(str(z["protocol_sha256"]) == archived_protocol_sha256(protocol, r["protocol_sha256"]) and str(z["input_sha256"]) == j["sha256"], "NPZ provenance differs from receipt")
                        for k in ("domain", "series", "year", "zone"):
                            require(str(z[k]) == str(j[k]), f"Wrong artifact {k}: {path}")
                        for k in ("origins", "window_ids", "source_indices", "targets"):
                            np.testing.assert_array_equal(z[k], a[k], err_msg=f"{path}: {k}")
                        require(z["point"].shape == (j["n_windows"], 24), f"Point dimensions: {path}")
                        np.testing.assert_array_equal(z["point"], z["predictions"])
                        require(np.isfinite(z["point"]).all(), f"Nonfinite point: {path}")
                        q = nine_deciles(z["quantiles"], z["levels"])
                        require(q.shape == (j["n_windows"], 9, 24) and np.isfinite(q).all(), f"Quantile dimensions: {path}")
                        if model in SAMPLING:
                            samples = z["samples"]
                            count = 20 if j["domain"] == "point" else 500
                            require(samples.shape == (j["n_windows"], count, 24) and np.isfinite(samples).all(), "MOIRAI sample count/nonfinite")
                            # Empirical quantiles were independently reproduced byte for
                            # byte by the batch producer-environment audit (hash-bound).
                            np.testing.assert_array_equal(z["point_raw"], z["quantiles_raw"][:, 4, :], err_msg="MOIRAI raw median/decile consistency")
                        else:
                            np.testing.assert_array_equal(z["point_raw"], z["quantiles_raw"][:, 4, :], err_msg="Quantile-head point must equal raw q0.5")
                        np.testing.assert_array_equal(z["point"], q[:, 4, :], err_msg="Postprocessed point must equal q0.5")
                        pairs = [("point", "point_raw"), ("quantiles", "quantiles_raw")]
                        if j["domain"] == "gefcom" and model in SAMPLING:
                            pairs.append(("quantiles99", "quantiles99_raw"))
                        for post, raw in pairs:
                            original = z[raw]
                            require(np.isfinite(original).all(), f"Nonfinite raw prediction: {path}")
                            processed = np.maximum(original.astype(np.float64), 0.)
                            if "solar" in j["series"]:
                                night = (a["contexts"].reshape(-1, 7, 24) == 0).all(axis=1)
                                processed = np.where(night[:, None, :] if original.ndim == 3 else night, 0., processed)
                            np.testing.assert_array_equal(processed, z[post], err_msg=f"Original postprocess differs: {path}/{post}")
                        require(z["seconds"].shape == (j["n_windows"],) and np.isfinite(z["seconds"]).all() and (z["seconds"] >= 0).all(), "Timing dimensions/nonfinite/negative")
                        item = {"point": z["point"].copy(), "quantiles": q.copy(), "source": relative(path),
                                "sec_per_window": float(z["seconds"].mean())}
                        require(reported["n_days"] == j["n_windows"], "Reported metric denominator")
                        check_metric("sec_per_window", item["sec_per_window"])
                        # Producer Python 3.12 and local Python 3.10 sum native
                        # floats differently; this tolerance applies only to time.
                        total_seconds = float(sum([float(v) for v in z["seconds"]]))
                        metric_differences["inference_seconds"] = total_seconds - float(r["inference_seconds"])
                        np.testing.assert_allclose(r["inference_seconds"], total_seconds, rtol=1e-12, atol=1e-12,
                                                   err_msg="Receipt inference seconds")
                        if j["domain"] == "gefcom":
                            np.testing.assert_array_equal(z["baseline_dec"], a["baseline_deciles"])
                            pb = pinball(a["targets"], q, z["levels"])
                            baseline_pb = pinball(a["targets"], a["baseline_deciles"], z["levels"])
                            for key, expected in (("pinball_dec", pb), ("pinball_dec_baseline", baseline_pb), ("pinball_skill", 1-pb/baseline_pb)):
                                check_metric(key, expected)
                            if model in SAMPLING:
                                q99, levels99 = z["quantiles99"], z["levels99"]
                                require(q99.shape == (j["n_windows"], 99, 24) and np.isfinite(q99).all(), "Missing 99 quantiles")
                                np.testing.assert_allclose(levels99, np.arange(1, 100)/100, atol=1e-10, rtol=0)
                                item["pinball_99"] = pinball(a["targets"], q99, levels99)
                                check_metric("pinball_99", item["pinball_99"])
                        if j["domain"] == "point":
                            np.testing.assert_array_equal(z["persistence"], a["persistence"])
                            error, pers_error = z["point"]-a["targets"], a["persistence"]-a["targets"]
                            stat, p = safe_dm(error, pers_error)
                            for key, expected in (("rmse", rmse(error)), ("mae", mae(error)), ("pers_rmse", rmse(pers_error)),
                                                  ("skill", skill(rmse(error), rmse(pers_error))), ("dm_stat", stat), ("dm_p", p)):
                                check_metric(key, expected)
                            csv_path = ROOT / r["csv"]
                            require(sha256(csv_path) == r["csv_sha256"], f"Export CSV hash mismatch: {receipt}")
                            np.testing.assert_allclose(read_prediction(csv_path, a["origins"], self.hashes), z["point"], rtol=1e-14, atol=1e-12)
                    key = (model, seed, j["id"])
                    if not metadata_only:
                        self.artifacts[key] = item
                        if j["domain"] == "point":
                            self.errors[key] = item["point"] - a["targets"]
                            self.point_sources[key] = relative(path)
                    self.inventory.append({**row, "status": "verified_complete", "complete": True,
                                           "protocol_sha256": r["protocol_sha256"], "source": relative(path),
                                           "device": configuration["adapter"]["device"], "prediction_root": relative(prediction_root),
                                           "producer_sample_audit": "bytewise_passed" if producer_record else "native_head_median_verified",
                                           "cross_environment_metric_differences": json.dumps(metric_differences, sort_keys=True)})
        return all(r["complete"] for r in self.inventory)

    def load_old_probability(self):
        zones, histograms, inventory, hashes = parse_inputs()
        require(len(inventory) == 180 and bool(inventory.complete.all()), "Old GEF quantile archives incomplete")
        require(len(zones) == 195, "Old GEF effective runs x 15 zones must be 195")
        self.hashes.update(hashes)
        raw = pd.read_csv(REV / "gefcom_multiseed_raw.csv")
        self.hashes[relative(REV / "gefcom_multiseed_raw.csv")] = sha256(REV / "gefcom_multiseed_raw.csv")
        if "pinball_99" in raw:
            v = raw[["model", "seed", "track", "zone", "pinball_99"]]
            require(not v.duplicated(["model", "seed", "track", "zone"]).any(), "Duplicate original probability metrics")
            zones = zones.merge(v, on=["model", "seed", "track", "zone"], how="left", validate="one_to_one")
        return zones, histograms


def atomic_csv(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(value, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
