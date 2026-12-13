"""Materialize reviewed T14 date configurations; no forecast statistics."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[7]
OUT = ROOT / "revision/results/p2/analysis"
REPORT = "revision/reports/T14_report.md"
CORPORA = "revision/reports/T14/pretraining_corpora_p2.md"
EXPECTED = {REPORT: "524b8e48a7937a7135eac20fedff44a2aef18bd8e7f3fed660a80cbc6dc31a6f",
            CORPORA: "43627135a4d84670d3aabb7799db4035d01abbe6c41b6962d540194d81949d4d"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(value, filename):
    path = OUT / filename
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main():
    for name, digest in EXPECTED.items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"T14 changed since review; review the source before refreshing configuration: {name}")
    files = ["release_dates_T14_chronos2_blog.json", "release_dates_T14_tirex_hf.json", "release_dates_T14_chronos2_paper.json"]
    primary = dict(schema_version=2, status="verified_by_T14", config_id="primary_conservative", analysis_role="primary",
                   t14_report=REPORT, t14_report_sha256=EXPECTED[REPORT],
                   t14_corpora_report=CORPORA, t14_corpora_report_sha256=EXPECTED[CORPORA],
                   dates={"chronos2": "2025-10-30", "moirai-small": "2024-06-14", "moirai-base": "2024-06-14", "tirex": "2025-05-29"},
                   sources={"chronos2": ["https://huggingface.co/amazon/chronos-2/commits/main"],
                            "moirai-small": ["https://huggingface.co/Salesforce/moirai-1.1-R-small/commits/main"],
                            "moirai-base": ["https://huggingface.co/Salesforce/moirai-1.1-R-base/commits/main"],
                            "tirex": ["https://huggingface.co/NX-AI/TiRex/commits/main", "https://arxiv.org/abs/2505.23719"]},
                   cutoff_event={"chronos2": "HF model weights/config upload, commit 95a9710e25, 14:58:57 UTC",
                                 "moirai-small": "HF weights upload, commit a30b979702, 09:53:32 UTC",
                                 "moirai-base": "HF weights upload, commit bac1454713, 09:58:15 UTC",
                                 "tirex": "official paper/library release, metadata commit 4bc47e3235, 07:10:08 UTC"},
                   selection="T14-recommended conservative primary boundaries, adopted under the current task authorization",
                   strict_window_rule="UTC origin calendar date strictly later than release date; boundary day excluded",
                   interpretation="Public release/upload dates are not exact training cutoffs and do not establish absence of all contamination",
                   expected_prediction_cohort="all four new checkpoints rerun on GPU, no CPU/GPU seed mixing",
                   sensitivity_config_files=[f"revision/results/p2/analysis/{name}" for name in files])
    primary_path = write(primary, "release_dates_T14_primary.json")
    variants = [(files[0], "chronos2_blog_20251020", "chronos2", "2025-10-20", "official Amazon Science launch blog",
                 "https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting"),
                (files[1], "tirex_hf_20250526", "tirex", "2025-05-26", "first HF model.ckpt upload, commit d76a39c9fc, 07:15:46 UTC",
                 "https://huggingface.co/NX-AI/TiRex/commits/main"),
                (files[2], "chronos2_paper_20251017", "chronos2", "2025-10-17", "arXiv v1 submission (paper-release sensitivity)",
                 "https://arxiv.org/abs/2510.15821")]
    for filename, identifier, model, date, event, source in variants:
        value = copy.deepcopy(primary)
        value.pop("sensitivity_config_files")
        value.update(config_id=identifier, analysis_role="sensitivity", changed_models=[model],
                     primary_config_file=primary_path.relative_to(ROOT).as_posix(), primary_config_sha256=sha(primary_path),
                     selection="One-model release-boundary sensitivity; every other primary boundary is unchanged")
        value["dates"][model] = date
        value["cutoff_event"][model] = event
        value["sources"][model] = list(dict.fromkeys([source, *value["sources"][model]]))
        write(value, filename)
    print(json.dumps({"status": "T14_configurations_written_no_statistics", "primary": primary["dates"], "sensitivity_files": files}, indent=2))


if __name__ == "__main__":
    main()
