"""Validate one completed formal Chronos-2 point job, without partial summaries."""
import argparse
from datetime import datetime, timezone
import json

import full_analysis_io as io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default="point__solar__2024")
    args = parser.parse_args()
    manifest_path = io.FULL / "input/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs = [j for j in manifest["jobs"] if j["id"] == args.job_id and j["domain"] == "point"]
    io.require(len(jobs) == 1, "Select one formal frozen point job")
    job = jobs[0]
    artifact = io.FULL / "predictions/chronos2/seed_42" / job["id"] / "artifact.npz"
    io.require((artifact.parent / "receipt.json").exists(), "Formal Chronos-2 job is not yet complete")
    inputs = io.Inputs.__new__(io.Inputs)
    inputs.manifest = manifest
    inputs.manifest_sha256 = io.sha256(manifest_path)
    inputs.hashes = {io.relative(manifest_path): inputs.manifest_sha256}
    inputs.jobs = jobs
    inputs.arrays, inputs.artifacts, inputs.errors, inputs.point_sources = {}, {}, {}, {}
    inputs.inventory = []
    path = io.ROOT / job["npz"]
    io.require(io.sha256(path) == job["sha256"], "Input digest")
    with io.np.load(path, allow_pickle=False) as z:
        a = {k: z[k].copy() for k in z.files}
    wins = list(io.daily_windows(io.load_series(job["series"]), job["year"], 168))
    io.np.testing.assert_array_equal(a["contexts"], io.np.stack([w[1] for w in wins]))
    io.np.testing.assert_array_equal(a["targets"], io.np.stack([w[2] for w in wins]))
    io.np.testing.assert_array_equal(a["persistence"], io.np.stack([io.persistence_forecast(w[1]) for w in wins]))
    io.np.testing.assert_array_equal(io.pd.to_datetime(a["origins"], utc=True), io.pd.DatetimeIndex([w[0] for w in wins]))
    inputs.arrays[job["id"]] = a
    complete = inputs.load_new()
    checked = [r for r in inputs.inventory if r["complete"] and r["model"] == "chronos2"]
    io.require(len(checked) == 1 and len(a["targets"]) == job["n_windows"], "Formal point audit denominator")
    result = dict(status="passed", timestamp=datetime.now(timezone.utc).isoformat(), scope="one formal completed Chronos-2 point job; no partial benchmark summary",
                  job_id=job["id"], n_windows=job["n_windows"], artifact=io.relative(artifact), artifact_sha256=io.sha256(artifact),
                  full_analysis_complete=False, benchmark_statistics_published=False,
                  checks=["original common.py contexts/targets/origins/unclipped persistence reproduced exactly", "receipt/input/protocol/code/artifact hashes",
                          "head point equals q0.5", "original nonnegative/solar-night postprocess exact",
                          "RMSE/MAE/persistence RMSE/skill/DM/p and mean/total timing exact", "original-format exported CSV roundtrip within rtol1e-14/atol1e-12"],
                  source_sha256=inputs.hashes, analysis_io_sha256=io.sha256(io.HERE / "full_analysis_io.py"))
    io.atomic_json(result, "chronos2_first_point_check.json")
    print(json.dumps({k: v for k, v in result.items() if k != "source_sha256"}, indent=2))


if __name__ == "__main__":
    main()
