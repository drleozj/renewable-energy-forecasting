"""Read-only schema validation against the runner's real, three-window restart test.

This bypasses only the formal 26-job constructor for a deliberately small fixture.
The full artifact/receipt/protocol/alignment/metric checks are unchanged, and the
fixture is never included in experimental summary tables.
"""
from datetime import datetime, timezone
import argparse
import json

import full_analysis_io as io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-root", type=io.Path)
    args = parser.parse_args()
    folder = (args.fixture_root or io.FULL / "runner_validation/moirai_small_restart_v2").resolve()
    folder.relative_to((io.FULL / "runner_validation").resolve())
    manifest_path = folder / "input/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs = io.Inputs.__new__(io.Inputs)
    inputs.manifest = manifest
    inputs.manifest_sha256 = io.sha256(manifest_path)
    inputs.hashes = {io.relative(manifest_path): inputs.manifest_sha256}
    inputs.jobs = manifest["jobs"]
    inputs.arrays, inputs.artifacts, inputs.errors, inputs.point_sources = {}, {}, {}, {}
    inputs.inventory = []
    for job in inputs.jobs:
        path = io.ROOT / job["npz"]
        io.require(io.sha256(path) == job["sha256"], "Fixture input hash")
        with io.np.load(path, allow_pickle=False) as archive:
            inputs.arrays[job["id"]] = {k: archive[k].copy() for k in archive.files}
    io.FULL = folder / "resumed"
    audit_path = io.run_sample_audit(fixture=True, fixture_root=folder)
    complete = inputs.load_new(sample_audit=audit_path)
    valid = [r for r in inputs.inventory if r["complete"]]
    io.require(not complete and len(valid) == 2 and sum(r["n_expected"] for r in valid) == 3,
               "Fixture must verify only two zones/three windows and must not pass full-grid completion")
    result = dict(status="passed", timestamp=datetime.now(timezone.utc).isoformat(),
                  scope="actual MOIRAI-small restart fixture; not full experimental result",
                  verified_jobs=len(valid), verified_windows=3, full_analysis_complete=False,
                  checks=["artifact/protocol/input/code SHA-256", "target/origin/window-ID/source-index alignment",
                          "raw/postprocess equality", "finite point/decile/99-quantile arrays", "500 raw samples reproduce median/9/99 quantiles exactly",
                          "pinball/baseline/skill/pinball99/mean-timing and total inference seconds exactly reproduce runner metrics"],
                  source_sha256=inputs.hashes,
                  analysis_io_sha256=io.sha256(io.HERE / "full_analysis_io.py"))
    io.atomic_json(result, "fixture_schema_check.json")
    print(json.dumps({k: v for k, v in result.items() if k != "source_sha256"}, indent=2))


if __name__ == "__main__":
    main()
