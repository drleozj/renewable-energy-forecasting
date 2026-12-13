"""Batch exact MOIRAI archive audit in its existing producer NumPy environment.

Read-only with respect to inputs/predictions. No model is imported or executed.
Only the audit receipt under revision/results/p2/analysis is written.
NumPy 1.26 and 2.x differ in float32 quantile interpolation; use the recorded
producer versions instead of relaxing exact sample-to-quantile verification.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
ROOT = HERE.parents[6]
FULL = ROOT / "revision/results/p2/full"
OUT = ROOT / "revision/results/p2/analysis"
sys.path.insert(0, str(BENCH))
from common import rmse, mae, skill, dm_test
from run_gefcom_tsfm import pinball


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def exact(actual, expected, label):
    a, e = np.asarray(actual), np.asarray(expected)
    np.testing.assert_array_equal(a, e, err_msg=label)
    require(a.dtype == e.dtype and a.tobytes() == e.tobytes(), f"Not bytewise equal: {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--fixture-root", type=Path)
    parser.add_argument("--prediction-root", type=Path)
    args = parser.parse_args()
    require(args.fixture or args.fixture_root is None, "--fixture-root requires --fixture")
    folder = (args.fixture_root or FULL / "runner_validation/moirai_small_restart_v2").resolve() if args.fixture else FULL
    if args.fixture:
        folder.relative_to((FULL / "runner_validation").resolve())
    output = folder / "resumed" if args.fixture else FULL
    prediction_root = args.prediction_root or output / "predictions"
    if not prediction_root.is_absolute():
        prediction_root = ROOT / prediction_root
    prediction_root = prediction_root.resolve()
    require(prediction_root.is_relative_to(FULL.resolve()) and prediction_root.name == "predictions", "Prediction root must be within workspace full/")
    destination = OUT / ("moirai_fixture_samplecheck.json" if args.fixture else "moirai_samplecheck.json")
    manifest_path = folder / "input/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    for model in ("moirai-small", "moirai-base"):
        for seed in (42, 1, 2, 3, 4):
            for job in manifest["jobs"]:
                base = prediction_root / model / f"seed_{seed}" / job["id"]
                receipt, path = base / "receipt.json", base / "artifact.npz"
                if not receipt.exists():
                    continue
                r = json.loads(receipt.read_text(encoding="utf-8"))
                require(r["status"] == "completed" and r["model"] == model and r["seed"] == seed and r["job_id"] == job["id"], "Wrong completion identity")
                require(sha(path) == r["artifact_sha256"], "Artifact SHA mismatch")
                protocol_path = ROOT / r["protocol_file"]
                require(sha(protocol_path) == r["protocol_sha256"], "Protocol SHA mismatch")
                protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
                versions = protocol["adapter"]["versions"]
                require(versions["numpy"] == np.__version__ and versions["scipy"] == scipy.__version__, "Audit must use producer NumPy and SciPy versions")
                require(protocol["input_manifest_sha256"] == sha(manifest_path), "Wrong input manifest")
                input_path = ROOT / job["npz"]
                require(sha(input_path) == job["sha256"] == r["input_sha256"], "Input SHA mismatch")
                metrics_path = base / "metrics.json"
                require(sha(metrics_path) == r["metrics_sha256"], "Metrics SHA mismatch")
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                with np.load(input_path, allow_pickle=False) as a, np.load(path, allow_pickle=False) as z:
                    n = job["n_windows"]
                    require(bool(z["complete"]) and r["n_windows"] == n and metrics["n_days"] == n, "Wrong completion denominator")
                    exact(z["targets"], a["targets"], "targets")
                    samples = z["samples"]
                    require(samples.shape == (n, 20 if job["domain"] == "point" else 500, 24) and np.isfinite(samples).all(), "Sample budget/nonfinite")
                    exact(z["levels"], np.arange(1, 10, dtype=np.float64)/10, "decile levels")
                    raw = dict(point=np.stack([np.quantile(s, .5, axis=0) for s in samples]),
                               quantiles=np.stack([np.quantile(s, z["levels"], axis=0) for s in samples]))
                    if job["domain"] == "gefcom":
                        exact(z["levels99"], np.arange(1, 100, dtype=np.float64)/100, "99 levels")
                        raw["quantiles99"] = np.stack([np.quantile(s, z["levels99"], axis=0) for s in samples])
                    for name, expected in raw.items():
                        exact(z[name + "_raw"], expected, name + " raw empirical quantiles")
                        post = np.maximum(expected.astype(np.float64), 0.)
                        if "solar" in job["series"]:
                            night = (a["contexts"].reshape(-1, 7, 24) == 0.).all(axis=1)
                            post = np.where(night[:, None, :] if expected.ndim == 3 else night, 0., post)
                        exact(z[name], post, name + " original postprocess")
                    exact(z["point"], z["quantiles"][:, 4, :], "point is q0.5")
                    expected_metrics = {"sec_per_window": float(np.mean(z["seconds"]))}
                    # Match finish_job's list[Python float] input to sum exactly;
                    # Python 3.12 uses a different path for NumPy scalar iterables.
                    exact(r["inference_seconds"], float(sum([float(v) for v in z["seconds"]])), "inference seconds")
                    if job["domain"] == "point":
                        exact(z["persistence"], a["persistence"], "persistence")
                        e, pe = z["point"]-a["targets"], a["persistence"]-a["targets"]
                        stat, probability = dm_test(e, pe)
                        expected_metrics.update(rmse=rmse(e), mae=mae(e), pers_rmse=rmse(pe), skill=skill(rmse(e), rmse(pe)), dm_stat=stat, dm_p=probability)
                    else:
                        exact(z["baseline_dec"], a["baseline_deciles"], "GEF baseline")
                        pb = pinball(a["targets"], z["quantiles"], z["levels"])
                        bp = pinball(a["targets"], z["baseline_dec"], z["levels"])
                        expected_metrics.update(pinball_dec=pb, pinball_dec_baseline=bp, pinball_skill=1-pb/bp,
                                                pinball_99=pinball(a["targets"], z["quantiles99"], z["levels99"]))
                    for key, expected in expected_metrics.items():
                        exact(metrics[key], expected, key + " reported metric")
                records.append(dict(model=model, seed=seed, job_id=job["id"], n_windows=n,
                                    artifact=rel(path), artifact_sha256=r["artifact_sha256"], receipt_sha256=sha(receipt),
                                    input_sha256=r["input_sha256"], protocol_sha256=r["protocol_sha256"], metrics_sha256=r["metrics_sha256"],
                                    status="passed", all_bytewise_equal=True, reproduced_metrics=expected_metrics))
    expected = 10 * len(manifest["jobs"])
    result = dict(status="passed_complete" if len(records) == expected else "passed_available_pending_remaining",
                  fixture=args.fixture, expected_jobs=expected, verified_jobs=len(records),
                  numpy=np.__version__, scipy=scipy.__version__, python=sys.executable,
                  checked_at=datetime.now(timezone.utc).isoformat(), input_manifest_sha256=sha(manifest_path),
                  input_manifest=rel(manifest_path), prediction_root=rel(prediction_root),
                  audit_script_sha256=sha(Path(__file__)), common_sha256=sha(BENCH/"common.py"),
                  meaning="producer-environment exact empirical quantiles, postprocess and scalar metrics; no inference",
                  cross_version_note="NumPy 1.26/2.x float32 quantile interpolation may differ; this is not model nondeterminism",
                  records=records)
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({k: result[k] for k in ("status", "fixture", "verified_jobs", "expected_jobs", "numpy", "scipy")}, indent=2))


if __name__ == "__main__":
    main()
