"""Independent E2b numeric acceptance; no inference and no production-file edits.

Does not import e2b_decomposition or reuse its coverage/interpolation/PIT helpers.
Intervals are constructed directly from the nine level columns; PIT is computed
with ordered-knot searches; active-hour masks come independently from processed
GEFCom history. Existing CSV snapshots and newly completed archives are reported
separately so a stale partial snapshot never constitutes full acceptance.

Run with the required energy-data Python and -B. Default output is JSON on stdout.
--require-complete returns 2 until all 180 quantile archives and their current
195-row decomposition are complete. --json-out optionally saves the verdict to
a caller-selected JSON path. Figures are explicitly outside this numeric audit.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
ROOT = CODE.parents[2]
OUT = ROOT / "revision" / "results"
GEF = CODE / "data" / "processed" / "gefcom"
Q = np.arange(1, 10, dtype=float) / 10
EDGES = np.linspace(0, 1, 11)
MODEL_SEEDS = {"chronos-small": (42, 1, 2, 3, 4), "chronos-base": (42, 1, 2, 3, 4),
               "bolt-small": (42,), "bolt-base": (42,)}
TRACK_ZONES = {"wind": tuple(range(1, 11)), "solar": (1, 2, 3), "load": (1,), "price": (1,)}
NPZ_NAME = re.compile(r"(chronos-small|chronos-base|bolt-small|bolt-base)_seed(\d+)_(wind|solar|load|price)_zone(\d+)\.npz")
KEY = ["model", "seed", "track", "zone"]
METRIC_NAMES = [
    "coverage50", "coverage80", "width50_raw_signed", "width80_raw_signed",
    "interval50_inversion_fraction", "interval80_inversion_fraction", "quantile_crossing_fraction",
    "median_bias", "median_mae", "coverage50_rearranged", "coverage80_rearranged",
    "width50_rearranged", "width80_rearranged", "median_bias_rearranged",
    "pit_lower_tail_fraction", "pit_upper_tail_fraction", "pit_exact_quantile_fraction",
    "zero_target_fraction", "active_hours_coverage50", "active_hours_coverage80", "active_hours_median_bias",
    "active_hours_coverage50_rearranged", "active_hours_coverage80_rearranged",
    "active_hours_width50_rearranged", "active_hours_width80_rearranged",
]
# Pinball itself is already independently validated by t01_final_acceptance.py;
# check its zone/seed aggregation here without introducing a replacement metric.
AGGREGATE_NAMES = ["pinball_dec", "pinball_dec_baseline", "pinball_skill", "pinball_dec_rearranged", *METRIC_NAMES]
FILE_NAMES = ["gefcom_prob_decomposition.csv", "gefcom_prob_decomposition_seed.csv",
              "gefcom_prob_decomposition_summary.csv", "gefcom_prob_decomposition_inventory.csv",
              "gefcom_pit_approx_histogram.csv", "gefcom_prob_decomposition_manifest.json"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def equal_number(observed, expected, label, *, absolute=1e-10):
    """Tight numeric tolerance for decimal CSV round-tripping, never for counts."""
    if pd.isna(observed) and pd.isna(expected):
        return
    if not np.isfinite([observed, expected]).all():
        raise AssertionError(f"{label}: nonfinite mismatch {observed!r} != {expected!r}")
    if not math.isclose(float(observed), float(expected), rel_tol=1e-10, abs_tol=absolute):
        raise AssertionError(f"{label}: observed={observed:.17g}, independently computed={expected:.17g}")


def exact_integer(observed, expected, label):
    if pd.isna(observed) or float(observed) != int(expected):
        raise AssertionError(f"{label}: count {observed!r} != {expected}")


def truth(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).lower() == "true":
        return True
    if str(value).lower() == "false":
        return False
    raise AssertionError(f"Unrecognized Boolean: {value!r}")


@lru_cache(maxsize=None)
def history_windows(track, zone):
    metadata = json.loads((GEF / "gefcom_meta.json").read_text())
    m = metadata[f"{track}_zone{zone}"]
    values = pd.read_csv(GEF / f"{track}_zone{zone}.csv")["value"].to_numpy(dtype=float)
    indices, targets, active = [], [], []
    for day in range(int(m["n_test_days"])):
        origin = int(m["test_start"]) + day * 24
        context, target = values[origin-168:origin], values[origin:origin+24]
        if len(context) != 168 or len(target) != 24:
            raise AssertionError(f"Truncated input window: {track} zone {zone} day {day}")
        if np.isnan(context).any() or np.isnan(target).any():
            continue
        indices.append(day)
        targets.extend(target)
        if track == "solar":
            # Independently reconstruct per-hour activity from seven context days.
            active.extend([any(context[h + 24*d] != 0.0 for d in range(7)) for h in range(24)])
        else:
            active.extend([True] * 24)
    return np.asarray(indices), np.asarray(targets), np.asarray(active, dtype=bool)


def independent_pit(targets, ordered):
    """Search distinct knots directly; no np.unique/bincount/interp reuse."""
    output = np.empty(len(targets), dtype=float)
    for i, (target, knots) in enumerate(zip(targets, ordered)):
        if target < knots[0]:
            output[i] = 0.05
            continue
        if target > knots[-1]:
            output[i] = 0.95
            continue
        first = bisect_left(knots, target)
        last = bisect_right(knots, target)
        if last > first:
            output[i] = sum(float(x) for x in Q[first:last]) / (last-first)
            continue
        lower_value, upper_value = knots[first-1], knots[first]
        low_first = bisect_left(knots, lower_value)
        high_last = bisect_right(knots, upper_value)
        low_p = sum(float(x) for x in Q[low_first:first]) / (first-low_first)
        high_p = sum(float(x) for x in Q[first:high_last]) / (high_last-first)
        output[i] = low_p + (float(target)-float(lower_value)) * (high_p-low_p) / (float(upper_value)-float(lower_value))
    # Count in [left,right) bins, including 1 in the final bin, independently.
    counts = np.array([np.count_nonzero((output >= a) & (output < b if j < 9 else output <= b))
                       for j, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:]))], dtype=int)
    if int(counts.sum()) != len(targets):
        raise AssertionError("PIT histogram does not cover all targets")
    return output, counts


def recompute_archive(path, key):
    model, seed, track, zone = key
    data = path.read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        if not bool(z["complete"]):
            return None
        exact_integer(z["seed"], seed, f"{key} seed")
        levels = np.asarray(z["levels"], dtype=float)
        expected_levels = np.arange(1, 100) / 100 if model.startswith("chronos") else Q
        np.testing.assert_allclose(levels, expected_levels, rtol=0, atol=1e-15, err_msg=f"{key}: levels")
        columns = []
        for level in Q:
            found = np.flatnonzero(np.abs(levels - level) < 1e-14)
            if len(found) != 1:
                raise AssertionError(f"{key}: missing or duplicate decile {level}")
            columns.append(int(found[0]))
        indices, y, active = history_windows(track, zone)
        np.testing.assert_array_equal(z["window_index"], indices, err_msg=f"{key}: windows")
        np.testing.assert_array_equal(z["targets"].ravel(), y, err_msg=f"{key}: truth")
        if z["quantiles"].shape != (len(indices), len(levels), 24):
            raise AssertionError(f"{key}: forecast shape")
        raw = z["quantiles"][:, columns, :].transpose(0, 2, 1).reshape(-1, 9)
    if not np.isfinite(raw).all() or not np.isfinite(y).all():
        raise AssertionError(f"{key}: nonfinite source")
    if not active.any():
        raise AssertionError(f"{key}: empty active-hour mask")
    ordered = np.sort(raw, axis=1)
    raw_med = raw[:, 4] - y
    sorted_med = ordered[:, 4] - y
    cross = (raw[:, :-1] > raw[:, 1:]).any(axis=1)
    metrics = {
        "median_bias": float(np.mean(raw_med)), "median_mae": float(np.mean(np.abs(raw_med))),
        "median_bias_rearranged": float(np.mean(sorted_med)),
        "quantile_crossing_fraction": float(np.count_nonzero(cross) / len(y)),
        "n_hours_with_quantile_crossing": int(np.count_nonzero(cross)),
        "max_adjacent_quantile_inversion": float(max(0, np.max(raw[:, :-1]-raw[:, 1:]))),
        "zero_target_fraction": float(np.count_nonzero(y == 0) / len(y)),
        "active_hours_median_bias": float(np.mean(raw_med[active])),
        "n_days": len(indices), "n_hours": len(y), "n_active_hours": int(active.sum()),
    }
    for nominal in (50, 80):
        if nominal == 50:
            # q.25 and q.75 are midpoints of their two adjacent deciles.
            # Interpolation coefficients in the production protocol are float64;
            # promote knots before arithmetic rather than rounding a float32 sum.
            raw64, ordered64 = raw.astype(np.float64), ordered.astype(np.float64)
            low, high = (raw64[:, 1]+raw64[:, 2]) / 2, (raw64[:, 6]+raw64[:, 7]) / 2
            low_r, high_r = (ordered64[:, 1]+ordered64[:, 2]) / 2, (ordered64[:, 6]+ordered64[:, 7]) / 2
        else:
            low, high, low_r, high_r = raw[:, 0], raw[:, 8], ordered[:, 0], ordered[:, 8]
        raw_in = (low <= y) & (y <= high)
        sorted_in = (low_r <= y) & (y <= high_r)
        metrics.update({
            f"coverage{nominal}": float(np.count_nonzero(raw_in)/len(y)),
            f"width{nominal}_raw_signed": float(np.mean(high-low)),
            f"interval{nominal}_inversion_fraction": float(np.count_nonzero(low > high)/len(y)),
            f"active_hours_coverage{nominal}": float(np.count_nonzero(raw_in & active)/active.sum()),
            f"coverage{nominal}_rearranged": float(np.count_nonzero(sorted_in)/len(y)),
            f"width{nominal}_rearranged": float(np.mean(high_r-low_r)),
            f"active_hours_coverage{nominal}_rearranged": float(np.count_nonzero(sorted_in & active)/active.sum()),
            f"active_hours_width{nominal}_rearranged": float(np.mean((high_r-low_r)[active])),
        })
    pits, counts = independent_pit(y, ordered)
    metrics.update({"pit_lower_tail_fraction": float(np.count_nonzero(y < ordered[:, 0])/len(y)),
                    "pit_upper_tail_fraction": float(np.count_nonzero(y > ordered[:, -1])/len(y)),
                    "pit_exact_quantile_fraction": float(np.count_nonzero((y[:, None] == ordered).any(axis=1))/len(y))})
    if not (0 <= metrics["coverage50_rearranged"] <= metrics["coverage80_rearranged"] <= 1):
        raise AssertionError(f"{key}: nested interval coverage invariant")
    if not (0 <= metrics["width50_rearranged"] <= metrics["width80_rearranged"]):
        raise AssertionError(f"{key}: nested interval width invariant")
    if not np.all((0 <= pits) & (pits <= 1)):
        raise AssertionError(f"{key}: invalid approximate PIT range")
    return dict(metrics=metrics, pit_counts=counts, sha256=sha(data), path=path)


def expected_keys():
    return {(model, seed, track, zone) for model, seeds in MODEL_SEEDS.items() for seed in seeds
            for track, zones in TRACK_ZONES.items() for zone in zones}


def dict_rows(frame, columns):
    if frame.duplicated(columns).any():
        raise AssertionError(f"Duplicate output key: {columns}")
    return {tuple(row[c] for c in columns): row for _, row in frame.iterrows()}


def independent_average(values):
    finite = [float(v) for v in values if not pd.isna(v)]
    return math.fsum(finite)/len(finite) if finite else np.nan


def independent_sd(values):
    finite = [float(v) for v in values if not pd.isna(v)]
    if len(finite) < 2:
        return np.nan
    mean = independent_average(finite)
    return math.sqrt(math.fsum((v-mean)**2 for v in finite)/(len(finite)-1))


def audit():
    blobs = {name: (OUT/name).read_bytes() for name in FILE_NAMES}
    tables = {name: pd.read_csv(io.BytesIO(blob), dtype={"seeds": str})
              for name, blob in blobs.items() if name.endswith(".csv")}
    manifest = json.loads(blobs["gefcom_prob_decomposition_manifest.json"])
    zone = tables["gefcom_prob_decomposition.csv"]
    seed = tables["gefcom_prob_decomposition_seed.csv"]
    summary = tables["gefcom_prob_decomposition_summary.csv"]
    inventory = tables["gefcom_prob_decomposition_inventory.csv"]
    histogram = tables["gefcom_pit_approx_histogram.csv"]
    zone_map, seed_map = dict_rows(zone, KEY), dict_rows(seed, KEY[:-1])
    summary_map = dict_rows(summary, ["model", "track"])
    inv_map = dict_rows(inventory, KEY)
    if set(inv_map) != expected_keys():
        raise AssertionError("Inventory does not cover exactly 180 requested archives")
    for key, inv in inv_map.items():
        n_expected = len(history_windows(key[2], key[3])[0])
        exact_integer(inv.n_expected_days, n_expected, f"{key}/inventory expected days")
        if inv.n_saved_days < 0 or inv.n_saved_days > n_expected or inv.n_saved_days != int(inv.n_saved_days):
            raise AssertionError(f"{key}: impossible saved-window count")
        if truth(inv.complete):
            exact_integer(inv.n_saved_days, n_expected, f"{key}/complete inventory days")
    live = {}
    for path in sorted((OUT/"gefcom_quantiles").glob("*.npz")):
        match = NPZ_NAME.fullmatch(path.name)
        if not match:
            continue
        model, seed_id, track, zone_id = match.groups()
        key = model, int(seed_id), track, int(zone_id)
        if key not in expected_keys():
            raise AssertionError(f"Unexpected archive key: {key}")
        recomputed = recompute_archive(path, key)
        if recomputed is not None:
            live[key] = recomputed
    quantile_rows = {key: row for key, row in zone_map.items() if truth(row.quantiles_available)}
    if not set(quantile_rows) <= set(live):
        raise AssertionError("A quantitative CSV row has no complete source archive")
    hist_keys = set(tuple(v) for v in histogram[KEY].itertuples(index=False, name=None))
    if hist_keys != set(quantile_rows):
        raise AssertionError("PIT histogram model/seed/zone coverage does not match the numeric table")
    max_deltas, comparison_count = {}, 0
    for key, row in quantile_rows.items():
        expected = live[key]
        for metric, value in expected["metrics"].items():
            if metric in ("n_days", "n_hours", "n_active_hours", "n_hours_with_quantile_crossing"):
                exact_integer(row[metric], value, f"{key}/{metric}")
            else:
                equal_number(row[metric], value, f"{key}/{metric}")
                max_deltas[metric] = max(max_deltas.get(metric, 0.0), abs(float(row[metric])-value))
            comparison_count += 1
        mask = np.ones(len(histogram), dtype=bool)
        for col, value in zip(KEY, key):
            mask &= histogram[col].eq(value).to_numpy()
        h = histogram[mask].sort_values("bin_left")
        exact_integer(len(h), 10, f"{key}/PIT bins")
        np.testing.assert_allclose(h.bin_left.to_numpy(), EDGES[:-1], rtol=0, atol=1e-15)
        np.testing.assert_allclose(h.bin_right.to_numpy(), EDGES[1:], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(h["count"].to_numpy(), expected["pit_counts"], err_msg=f"{key}: independent PIT bin counts")
        for count, fraction in zip(expected["pit_counts"], h.fraction):
            equal_number(fraction, count/expected["metrics"]["n_hours"], f"{key}/PIT bin fraction")
        if not h.n_hours.eq(expected["metrics"]["n_hours"]).all():
            raise AssertionError(f"{key}: PIT denominator mismatch")
        if set(h.pit_method) != {"monotone_rearranged_nine_decile_inverse_interpolation_midrank_ties_tail_midpoints"}:
            raise AssertionError(f"{key}: PIT method label")
        if not truth(inv_map[key].complete) or inv_map[key].status != "verified_complete":
            raise AssertionError(f"{key}: table/inventory completeness disagreement")
        source = expected["path"].relative_to(ROOT).as_posix()
        if manifest["input_sha256"].get(source) != expected["sha256"]:
            raise AssertionError(f"{key}: source does not match snapshot provenance")
    complete_inventory = {key for key, row in inv_map.items() if truth(row.complete)}
    if complete_inventory != set(quantile_rows):
        raise AssertionError("Inventory complete rows differ from output quantile rows")
    tfm = zone[zone.model.eq("timesfm25")]
    if len(tfm) != 15 or tfm.quantiles_available.map(truth).any():
        raise AssertionError("TimesFM must have exactly 15 summary-only rows")
    if set(zip(tfm.track, tfm.zone)) != {(t, z) for t, zs in TRACK_ZONES.items() for z in zs} or not tfm.seed.eq(42).all():
        raise AssertionError("TimesFM summary track/zone/seed identity mismatch")
    for metric in METRIC_NAMES + ["n_active_hours", "n_hours_with_quantile_crossing", "max_adjacent_quantile_inversion"]:
        if not tfm[metric].isna().all():
            raise AssertionError(f"Unavailable TimesFM diagnostic was filled: {metric}")
    # Construct track aggregates independently from independently recomputed zone
    # metrics; only pinball aggregation takes its already-validated zone numbers.
    groups = {}
    for key, row in zone_map.items():
        groups.setdefault(key[:-1], []).append((key, row))
    if set(groups) != set(seed_map):
        raise AssertionError("Seed-table group coverage mismatch")
    rebuilt_seed = {}
    for key, group in groups.items():
        model, seed_id, track = key
        actual = seed_map[key]
        complete = {k[-1] for k, _ in group} == set(TRACK_ZONES[track])
        exact_integer(actual.n_zones, len(group), f"{key}/n_zones")
        exact_integer(actual.n_expected_zones, len(TRACK_ZONES[track]), f"{key}/n_expected_zones")
        exact_integer(actual.n_hours, sum(int(r.n_hours) for _, r in group), f"{key}/n_hours")
        if truth(actual.complete_track) != complete:
            raise AssertionError(f"{key}: incomplete zone grouping not identified")
        if truth(actual.quantiles_available) != (model != "timesfm25"):
            raise AssertionError(f"{key}: quantile availability not propagated")
        rebuilt = {}
        for metric in AGGREGATE_NAMES:
            vals = [live[k]["metrics"][metric] if k in live and metric in METRIC_NAMES else r[metric]
                    for k, r in group]
            rebuilt[metric] = independent_average(vals)
            equal_number(actual[metric], rebuilt[metric], f"{key}/zone mean/{metric}")
            comparison_count += 1
        rebuilt_seed[key] = dict(metrics=rebuilt, complete=complete)
    expected_summary_keys = {(key[0], key[2]) for key in groups}
    if set(summary_map) != expected_summary_keys:
        raise AssertionError("Summary model/track coverage mismatch")
    for key, actual in summary_map.items():
        model, track = key
        all_groups = [(k, d) for k, d in rebuilt_seed.items() if k[0] == model and k[2] == track]
        full = [(k, d) for k, d in all_groups if d["complete"]]
        expected_n = 5 if model.startswith("chronos") else 1
        exact_integer(actual.n_seeds, len(full), f"{key}/n_seeds")
        exact_integer(actual.n_expected_seeds, expected_n, f"{key}/n_expected_seeds")
        exact_integer(actual.n_partial_seed_tracks_excluded, len(all_groups)-len(full), f"{key}/partial exclusions")
        if truth(actual.all_seeds_complete) != (len(full) == expected_n):
            raise AssertionError(f"{key}: incorrect final-completeness flag")
        if truth(actual.quantiles_available) != (model != "timesfm25"):
            raise AssertionError(f"{key}: summary quantile availability mismatch")
        listed = set() if pd.isna(actual.seeds) else {int(s) for s in str(actual.seeds).split(";")}
        if listed != {k[1] for k, _ in full}:
            raise AssertionError(f"{key}: seed IDs not faithfully reported")
        for metric in AGGREGATE_NAMES:
            vals = [d["metrics"][metric] for _, d in full]
            equal_number(actual[f"{metric}_mean"], independent_average(vals), f"{key}/seed mean/{metric}")
            equal_number(actual[f"{metric}_sd"], independent_sd(vals), f"{key}/sample seed SD/{metric}")
            comparison_count += 2
    exact_integer(manifest["complete_zone_archives"], len(quantile_rows), "manifest snapshot size")
    exact_integer(manifest["expected_zone_archives"], 180, "manifest expected size")
    final = set(quantile_rows) == expected_keys() and len(zone) == 195
    if bool(manifest["all_inference_complete"]) != final:
        raise AssertionError("Manifest global completeness flag disagrees with snapshot contents")
    # Verify neither snapshot files nor completed source files changed mid-audit.
    for name, blob in blobs.items():
        if sha((OUT/name).read_bytes()) != sha(blob):
            raise RuntimeError(f"Snapshot changed during validation: {name}; rerun on a stable snapshot")
    for key, data in live.items():
        if sha(data["path"].read_bytes()) != data["sha256"]:
            raise RuntimeError(f"Completed archive changed during validation: {key}")
    unseen = sorted(set(live)-set(quantile_rows))
    return {
        "status": "full_numeric_acceptance_passed_figures_not_checked" if final else "snapshot_numeric_checks_passed_full_acceptance_pending",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "all_requested_data_complete": final,
        "live_complete_archives_independently_recomputed": len(live), "expected_complete_archives": 180,
        "snapshot_archives_compared": len(quantile_rows), "snapshot_total_rows": len(zone),
        "new_complete_archives_missing_from_snapshot": [dict(zip(KEY, k)) for k in unseen],
        "snapshot_needs_refresh": bool(unseen), "zone_numeric_comparisons_and_aggregate_checks": comparison_count,
        "pit_histograms_exactly_matched": len(quantile_rows), "metrics_recomputed": METRIC_NAMES,
        "zone_absolute_differences": max_deltas,
        "independence": "No import of E2b analysis; direct interval midpoint formulas, source-context solar masks, ordered-search PIT, fsum means and sample SD",
        "checks": ["source targets/window indices/decile levels", "raw and rearranged intervals/bias/crossings",
                   "solar context-only active masks", "exact PIT bin counts and fractions",
                   "zone means and complete-seed sample SD", "incomplete exclusion and TimesFM diagnostic NaNs",
                   "snapshot provenance and no input changes during audit"],
        "limitations": ["Partial snapshot may pass its numeric checks without final completeness",
                       "Pinball metric values remain checked by t01_final_acceptance; only aggregation checked here",
                       "No figure/render/visual acceptance is performed"],
        "snapshot_sha256": {name: sha(blob) for name, blob in blobs.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()
    try:
        result = audit()
        exit_code = 2 if args.require_complete and not result["all_requested_data_complete"] else 0
    except (AssertionError, ValueError, KeyError, RuntimeError, OSError) as exc:
        result = {"status": "numeric_acceptance_failed", "error_type": type(exc).__name__,
                  "error": str(exc), "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                  "figures_checked": False}
        exit_code = 1
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered, encoding="utf-8")
    print(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
