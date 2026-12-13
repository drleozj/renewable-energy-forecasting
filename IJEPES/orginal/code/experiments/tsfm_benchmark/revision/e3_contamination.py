"""T01 E3: archived-forecast post-release and between-year sensitivity audit.

No model inference, training, or writes to the submitted data/code are performed.
Metrics, windows, and HLN-DM come from common.py. Day-block bootstrap follows
compute_bootstrap_ci.py: resample whole days, retain all 24 horizons, and recompute
the persistence-normalized skill on the same days for each compared model.
Between years, bootstrap draws are independent; within a year, they are paired.

Example (PowerShell, from the paper root):
  $env:PYTHONDONTWRITEBYTECODE='1'
  & 'D:\\soft\\anaconda3\\envs\\energy-data\\python.exe' -B <this script>
  # Replace the provisional date only after T02 supplies evidence:
  ... --release-dates-json <T02 JSON file>

Release JSON schema: {"TimesFM-2.5": "YYYY-MM-DD", "Chronos-Bolt": null,
"Chronos-T5": null, "status": "verified_by_T02", "sources": ["..."]}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ROOT = HERE.parents[5]
OUT = ROOT / "revision" / "results"
sys.path.insert(0, str(BENCH))
from common import (RESULTS, daily_windows, dm_test, load_series, mae,
                    persistence_forecast, rmse, skill)
from aggregate_results import TAG_RE

RELEASE_DATES = {
    "TimesFM-2.5": "2025-09-15",
    "Chronos-Bolt": None,
    "Chronos-T5": None,
    "status": "provisional_T01_instruction_waiting_for_T02",
    "sources": ["revision/tasks/T01_Astra_补充实验与数值审计.md:E3.1"],
}
SERIES = ("solar", "wind", "wind_total", "load", "aemo_wind", "dkasc_solar")
CHRONOS = ("chronos-small", "chronos-base", "bolt-small", "bolt-base")
HORIZONS = [f"h{i}" for i in range(24)]
SUMMARY_ONLY = ("cnn_lstm", "lstm_attn", "cnn_lstm_oracle", "lstm_attn_oracle")


def relative(p):
    return str(p.resolve().relative_to(ROOT)).replace("\\", "/")


def model_role(model):
    if model in ("timesfm25", *CHRONOS):
        return "zero_shot_tsfm"
    if model == "tso-da6pm":
        return "operational_reference_different_information_set"
    if model == "physics-ghi":
        return "oracle_reference_realized_test_time_GHI"
    if model == "univarlstm":
        return "locally_trained_univariate"
    return "statistical_baseline"


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files_for(series, year):
    """Select the original ctx168/raw protocol, not smoke/context/issuance scans."""
    found = {}
    for p in sorted(RESULTS.glob("*.csv")):
        match = TAG_RE.fullmatch(p.stem)
        if not match:
            continue
        tag = match.groupdict()
        if (tag["task"] != series or int(tag["year"]) != year or
                (tag["variant"] or "raw") != "raw" or int(tag["ctx"] or 168) != 168):
            continue
        if tag["model"] in found:
            raise ValueError(f"Duplicate primary model artifact: {series}/{year}/{tag['model']}")
        found[tag["model"]] = p
    return found


def load_cell(series, year, input_hashes):
    """Return common dates and errors for every archived primary forecast model."""
    windows = {d: (c, t) for d, c, t in daily_windows(load_series(series), year)}
    processed = BENCH.parents[1] / "data" / "processed"
    source = processed / f"elia_{series}_hourly.csv"
    if not source.exists():
        source = processed / f"{series}_hourly.csv"
    input_hashes[relative(source)] = sha256(source)
    preds, provenance, counts = {}, {}, {}
    for model, p in files_for(series, year).items():
        fc = pd.read_csv(p)
        fc["origin"] = pd.to_datetime(fc["origin"], utc=True)
        if fc["origin"].duplicated().any():
            raise ValueError(f"Duplicate origin in {p}")
        if not np.isfinite(fc[HORIZONS].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite forecast in {p}")
        fc = fc.set_index("origin")[HORIZONS].sort_index()
        missing_truth = fc.index.difference(pd.DatetimeIndex(windows))
        if len(missing_truth):
            raise ValueError(f"Forecast dates have no common.py window: {p}: {missing_truth.tolist()}")
        preds[model] = fc
        provenance[model] = relative(p)
        counts[model] = len(fc)
        input_hashes[relative(p)] = sha256(p)
    if not preds:
        return None
    dates = pd.DatetimeIndex(sorted(windows))
    for pred in preds.values():
        dates = dates.intersection(pred.index)
    truth = np.stack([windows[d][1] for d in dates])
    pers_prediction = np.stack([persistence_forecast(windows[d][0]) for d in dates])
    if "persistence" in preds:
        # The archived baseline runner clips predictions, while common.py's
        # persistence denominator deliberately uses the unmodified previous day.
        # Negative measured wind hours make this distinction nonzero; preserve it.
        archived_prediction = np.maximum(pers_prediction, 0.0)
        if "solar" in series:
            for i, d in enumerate(dates):
                night = (windows[d][0].reshape(-1, 24) == 0.0).all(axis=0)
                archived_prediction[i, night] = 0.0
        np.testing.assert_allclose(preds["persistence"].loc[dates], archived_prediction,
                                   rtol=1e-12, atol=1e-10)
    errs = {m: p.loc[dates].to_numpy(dtype=float) - truth for m, p in preds.items()}
    # AEMO 2024 has no stored persistence forecast; the specified baseline is exact.
    errs.setdefault("persistence", pers_prediction - truth)
    provenance.setdefault("persistence", "common.persistence_forecast(ctx) from processed series")
    counts.setdefault("persistence", len(windows))
    return dict(dates=dates, errors=errs, persistence_errors=pers_prediction - truth,
                provenance=provenance, raw_counts=counts,
                valid_truth_windows=len(windows))


def safe_dm(a, b):
    if np.array_equal(a, b):
        return 0.0, 1.0
    stat, p = dm_test(a, b)
    if not np.isfinite([stat, p]).all():
        raise ValueError("Non-finite HLN-DM result")
    return stat, p


def metrics(cell, mask):
    errors = {m: e[mask] for m, e in cell["errors"].items()}
    baseline = cell["persistence_errors"][mask]
    pers_rmse = rmse(baseline)
    if pers_rmse <= 0:
        raise ValueError("Zero persistence RMSE")
    result = {}
    for model, e in errors.items():
        stat, p = safe_dm(errors["timesfm25"], e)
        result[model] = {"rmse": rmse(e), "mae": mae(e),
                         "skill": skill(rmse(e), pers_rmse), "pers_rmse": pers_rmse,
                         "timesfm_minus_model_rmse": rmse(errors["timesfm25"]) - rmse(e),
                         "timesfm_minus_model_dm_stat": stat,
                         "timesfm_minus_model_dm_p": p}
    frame = pd.DataFrame.from_dict(result, orient="index")
    frame["rmse_rank"] = frame["rmse"].rank(method="average", ascending=True)
    return frame


def postrelease(cells, cutoff, status):
    rows, ranking = [], []
    for series in SERIES:
        cell = cells[(series, 2025)]
        dates = cell["dates"]
        # Strictly after the release calendar day; no unknown release-time claim.
        post_mask = np.asarray(dates.normalize() > cutoff)
        full = metrics(cell, np.ones(len(dates), dtype=bool))
        post = metrics(cell, post_mask)
        rho = float(spearmanr(full["rmse_rank"], post.loc[full.index, "rmse_rank"]).statistic)
        tsfm_names = ["timesfm25", *CHRONOS]
        rho_tsfm = float(spearmanr(full.loc[tsfm_names, "rmse"],
                                  post.loc[tsfm_names, "rmse"]).statistic)
        for model in full.index:
            f, p = full.loc[model], post.loc[model]
            rows.append({
                "series": series, "year": 2025, "model": model, "model_role": model_role(model),
                "release_date": cutoff.date().isoformat(), "release_date_status": status,
                "selection": "origin_utc_date_strictly_after_release_date",
                "n_days_full": len(dates), "n_days_postrelease": int(post_mask.sum()),
                "postrelease_first_origin": dates[post_mask][0].isoformat(),
                "postrelease_last_origin": dates[post_mask][-1].isoformat(),
                "n_forecast_rows_original": cell["raw_counts"][model],
                "n_dropped_to_common_dates": cell["raw_counts"][model] - len(dates),
                **{f"{k}_full": v for k, v in f.items()},
                **{f"{k}_postrelease": v for k, v in p.items()},
                "timesfm_relative_rmse_sign_flipped": bool(
                    f["timesfm_minus_model_rmse"] * p["timesfm_minus_model_rmse"] < 0),
                "rank_spearman_all_available_models": rho,
                "rank_spearman_five_tsfms": rho_tsfm,
                "source_forecast": cell["provenance"][model],
                "comparison_note": "Negative TimesFM-minus-model values favor TimesFM; p is two-sided, unadjusted",
            })
        flips = [m for m in full.index if full.loc[m, "timesfm_minus_model_rmse"] *
                 post.loc[m, "timesfm_minus_model_rmse"] < 0]
        ranking.append({"series": series, "n_models_with_forecasts": len(full),
                        "n_days_full": len(dates), "n_days_postrelease": int(post_mask.sum()),
                        "spearman_all_available": rho, "spearman_five_tsfms": rho_tsfm,
                        "full_order": " > ".join(full.sort_values("rmse").index),
                        "postrelease_order": " > ".join(post.sort_values("rmse").index),
                        "timesfm_sign_flips": ";".join(flips),
                        "release_date_status": status})
    return pd.DataFrame(rows), pd.DataFrame(ranking)


def ci(values):
    return np.percentile(values, [2.5, 97.5])


def did(cells, n_bootstrap, bootstrap_seed):
    """DID=(skill_T,2024-skill_T,2025)-(skill_C,2024-skill_C,2025)."""
    rng = np.random.default_rng(bootstrap_seed)
    rows = []
    for series in SERIES:
        if (series, 2024) not in cells or cells[(series, 2024)] is None:
            for comparator in CHRONOS:
                rows.append({"series": series, "comparator": comparator,
                             "status": "not_estimable_no_2024_forecasts",
                             "reason": "DKASC 2024 is the fitting year; only 2025 is held out"})
            continue
        by_year, boots = {}, {}
        for year in (2024, 2025):
            cell = cells[(series, year)]
            n = len(cell["dates"])
            idx = rng.integers(0, n, size=(n_bootstrap, n))
            daily_mse = {m: (e ** 2).mean(axis=1) for m, e in cell["errors"].items()}
            pers = (cell["persistence_errors"] ** 2).mean(axis=1)
            by_year[year] = {m: skill(rmse(cell["errors"][m]), rmse(cell["persistence_errors"]))
                             for m in ("timesfm25", *CHRONOS)}
            # Exactly the original bootstrap skill expression, paired across models.
            boots[year] = {m: 1 - np.sqrt(daily_mse[m][idx].mean(axis=1) /
                                         pers[idx].mean(axis=1))
                           for m in ("timesfm25", *CHRONOS)}
        for comparator in CHRONOS:
            td = by_year[2024]["timesfm25"] - by_year[2025]["timesfm25"]
            cd = by_year[2024][comparator] - by_year[2025][comparator]
            tb = boots[2024]["timesfm25"] - boots[2025]["timesfm25"]
            cb = boots[2024][comparator] - boots[2025][comparator]
            lo, hi = ci(tb - cb)
            tlo, thi = ci(tb)
            clo, chi = ci(cb)
            rows.append({
                "series": series, "comparator": comparator, "status": "computed",
                "n_days_2024": len(cells[(series, 2024)]["dates"]),
                "n_days_2025": len(cells[(series, 2025)]["dates"]),
                "timesfm_skill_2024": by_year[2024]["timesfm25"],
                "timesfm_skill_2025": by_year[2025]["timesfm25"],
                "comparator_skill_2024": by_year[2024][comparator],
                "comparator_skill_2025": by_year[2025][comparator],
                "timesfm_skill_2024_minus_2025": td, "timesfm_difference_ci_lo": tlo,
                "timesfm_difference_ci_hi": thi,
                "comparator_skill_2024_minus_2025": cd, "comparator_difference_ci_lo": clo,
                "comparator_difference_ci_hi": chi,
                "did_skill": td - cd, "did_ci_lo": lo, "did_ci_hi": hi,
                "did_ci_excludes_zero_positive": bool(lo > 0),
                "did_ci_excludes_zero_negative": bool(hi < 0),
                "bootstrap_replicates": n_bootstrap, "bootstrap_seed": bootstrap_seed,
                "bootstrap_unit": "whole_day_24_horizons_paired_models_independent_years",
                "ci_method": "percentile_95_percent_unadjusted",
                "reason": "Descriptive year interaction; weather/distribution shifts confound a memorization interpretation",
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dates-json", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dates = RELEASE_DATES.copy()
    input_hashes = {}
    if args.release_dates_json:
        dates.update(json.loads(args.release_dates_json.read_text(encoding="utf-8-sig")))
        input_hashes[relative(args.release_dates_json)] = sha256(args.release_dates_json)
    cutoff = pd.Timestamp(dates["TimesFM-2.5"], tz="UTC").normalize()
    if cutoff.year != 2025:
        raise ValueError("The post-release analysis requires a cutoff within the 2025 test year")
    if args.bootstrap < 2000:
        raise ValueError("Use at least the original 2000 bootstrap replicates")
    OUT.mkdir(parents=True, exist_ok=True)
    for source in (BENCH / "common.py", BENCH / "compute_bootstrap_ci.py",
                   BENCH / "aggregate_results.py", Path(__file__)):
        input_hashes[relative(source)] = sha256(source)
    cells = {}
    for series in SERIES:
        for year in (2024, 2025):
            if series == "dkasc_solar" and year == 2024:
                continue
            cells[(series, year)] = load_cell(series, year, input_hashes)
    post, ranking = postrelease(cells, cutoff, dates["status"])
    did_table = did(cells, args.bootstrap, args.seed)
    post.to_csv(OUT / "contamination_postrelease.csv", index=False)
    ranking.to_csv(OUT / "contamination_rank_comparison.csv", index=False)
    did_table.to_csv(OUT / "contamination_did.csv", index=False)
    missing = []
    for series in SERIES[:4]:
        for model in SUMMARY_ONLY:
            summary = RESULTS / f"summary_{model}.csv"
            missing.append({"series": series, "model": model,
                            "status": "not_computable_from_annual_summary",
                            "available_source": relative(summary),
                            "missing": "per_window_forecasts_for_postrelease_metrics_and_pairwise_DM"})
            input_hashes[relative(summary)] = sha256(summary)
    pd.DataFrame(missing).to_csv(OUT / "contamination_unavailable_models.csv", index=False)
    # Verify reconstructed primary model metrics against archived aggregation.
    master_path = RESULTS / "master_deterministic.csv"
    master = pd.read_csv(master_path)
    input_hashes[relative(master_path)] = sha256(master_path)
    checked, max_difference = 0, 0.0
    for _, row in post.iterrows():
        expected = master[(master["task"] == row.series) & (master["year"] == 2025) &
                          (master["model"] == row.model) & (master["variant"] == "raw") &
                          (master["ctx"] == 168)]
        if len(expected) == 1:
            delta = abs(float(expected.iloc[0]["rmse"]) - row.rmse_full)
            max_difference = max(max_difference, delta)
            np.testing.assert_allclose(row.rmse_full, expected.iloc[0]["rmse"], rtol=1e-12, atol=1e-9)
            np.testing.assert_allclose(row.skill_full, expected.iloc[0]["skill"], rtol=1e-12, atol=1e-12)
            checked += 1
    # Input immutability and internal closure checks, using independent identities.
    for path, before in input_hashes.items():
        if sha256(ROOT / path) != before:
            raise RuntimeError(f"An input changed during this audit: {path}")
    computed = did_table[did_table.status == "computed"]
    np.testing.assert_allclose(computed.did_skill,
                               computed.timesfm_skill_2024_minus_2025 -
                               computed.comparator_skill_2024_minus_2025,
                               rtol=0, atol=1e-15)
    assert not post.duplicated(["series", "model"]).any()
    assert len(computed) == 20 and len(post[post.model == "timesfm25"]) == 6
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "release_dates": dates,
        "selection_rule": "origin_utc_date > release_date; release day excluded",
        "bootstrap_replicates": args.bootstrap, "bootstrap_seed": args.seed,
        "metric_implementation": "common.py rmse/mae/skill/dm_test; aggregate_results.TAG_RE for artifact selection",
        "bootstrap_basis": "compute_bootstrap_ci.py whole-day resampling; paired models, independent years",
        "forecast_protocol": "archived raw ctx168, non-smoke; original seed only",
        "comparison_basis": "common dates across available primary-protocol model forecast files per series-year",
        "missing_models": list(SUMMARY_ONLY),
        "caveats": ["Provisional release date until T02 provides first-public-availability evidence",
                    "No inference of absence or presence of pretraining contamination",
                    "Release date does not identify the training cutoff of the downloaded checkpoint",
                    "Post-release subsets contain 106 or 107 days; DM power is limited",
                    "DM uses unchanged original daily-HAC/HLN implementation with h=24",
                    "Multiple pairwise DM tests and DID intervals are unadjusted exploratory diagnostics",
                    "Day-block bootstrap preserves within-day dependence, not serial dependence between days",
                    "Year effects also reflect weather, drift, persistence denominator, and model differences",
                    "DKASC has no held-out 2024 forecasts for DID; four local DL models lack per-window files"],
        "validation": {"matching_master_rows": checked, "max_abs_rmse_difference": max_difference,
                       "input_hashes_unchanged": True, "did_arithmetic_identity": True,
                       "postrelease_model_series_rows": len(post), "did_computed_rows": len(computed)},
        "input_sha256": input_hashes,
    }
    (OUT / "contamination_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(ranking.to_string(index=False))
    print(computed[["series", "comparator", "did_skill", "did_ci_lo", "did_ci_hi"]].to_string(index=False))
    print(json.dumps(manifest["validation"]))


if __name__ == "__main__":
    main()
