"""T01 E2b: nine-decile calibration/sharpness decomposition, with completeness gates.

Original GEFCom pinball_dec already compared nine identical levels for all models.
This is a reproducibility/control decomposition, not a new resolution correction.
Only completed, protocol-verified zone archives enter the quantitative outputs.
Zone means are aggregated within seed; stochastic variability is across seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
CODE = BENCH.parents[1]
ROOT = CODE.parents[2]
OUT = ROOT / "revision" / "results"
sys.path.insert(0, str(BENCH))
from run_gefcom_tsfm import DECILES, ZONES, baseline_quantiles, load_track_zone, pinball

SEEDS = (42, 1, 2, 3, 4)
MODELS = ("chronos-small", "chronos-base", "bolt-small", "bolt-base")
PATTERN = re.compile(r"(?P<model>chronos-small|chronos-base|bolt-small|bolt-base)_seed(?P<seed>\d+)_(?P<track>wind|solar|load|price)_zone(?P<zone>\d+)\.npz")
METRICS = ("pinball_dec", "pinball_dec_baseline", "pinball_skill", "coverage50", "coverage80",
           "width50_raw_signed", "width80_raw_signed", "interval50_inversion_fraction", "interval80_inversion_fraction",
           "quantile_crossing_fraction", "median_bias", "median_mae", "pinball_dec_rearranged",
           "coverage50_rearranged", "coverage80_rearranged", "width50_rearranged", "width80_rearranged",
           "median_bias_rearranged", "pit_lower_tail_fraction",
           "pit_upper_tail_fraction", "pit_exact_quantile_fraction", "zero_target_fraction",
           "active_hours_coverage50", "active_hours_coverage80", "active_hours_median_bias",
           "active_hours_coverage50_rearranged", "active_hours_coverage80_rearranged",
           "active_hours_width50_rearranged", "active_hours_width80_rearranged")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_csv(frame, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


@lru_cache(maxsize=None)
def expected_zone(track, zone):
    series, start, n_days = load_track_zone(track, zone)
    ys, bases, indices, active = [], [], [], []
    for k in range(n_days):
        t = start + 24 * k
        ctx, y = series[t-168:t], series[t:t+24]
        if np.isnan(ctx).any() or np.isnan(y).any():
            continue
        ys.append(y)
        bases.append(baseline_quantiles(series, t, DECILES))
        indices.append(k)
        # Exclusion uses context alone, exactly the original solar night mask.
        active.append(~(ctx.reshape(7, 24) == 0.0).all(axis=0) if track == "solar"
                      else np.ones(24, dtype=bool))
    return np.stack(ys), np.stack(bases), np.asarray(indices), np.stack(active)


def nine_deciles(quantiles, levels):
    idx = [int(np.abs(levels - d).argmin()) for d in DECILES]
    np.testing.assert_allclose(levels[idx], DECILES, atol=1e-10, rtol=0)
    return quantiles[:, idx, :]


def quantile_at(qd, level):
    """Linear quantile interpolation, same nine-level grid for every model."""
    assert np.all(np.diff(DECILES) > 0)
    high = int(np.searchsorted(DECILES, level))
    if high < len(DECILES) and np.isclose(DECILES[high], level):
        return qd[:, high, :]
    if high == 0 or high == len(DECILES):
        raise ValueError("No tail extrapolation for intervals")
    low = high - 1
    weight = (level - DECILES[low]) / (DECILES[high] - DECILES[low])
    return (1 - weight) * qd[:, low, :] + weight * qd[:, high, :]


def approximate_pit(y, qd):
    """Nine-quantile inverse interpolation; deterministic midranks for ties.

    For a repeated predicted value, collapse all matching quantile levels to
    their mean. Interpolate linearly in value between distinct knots. Values
    below q.1 / above q.9 get 0.05 / 0.95 (tail-bin midpoints, no tail model).
    These are grid approximations, not exact or randomized PITs. In particular,
    atoms at solar zero can create piles that must not be interpreted as an
    exact-PIT uniformity test.
    """
    flatq = qd.transpose(0, 2, 1).reshape(-1, 9)
    flaty = y.ravel()
    result = np.empty(len(flaty), dtype=float)
    for i, (target, q) in enumerate(zip(flaty, flatq)):
        unique, inverse = np.unique(q, return_inverse=True)
        mean_levels = np.bincount(inverse, weights=DECILES) / np.bincount(inverse)
        assert np.all(np.diff(unique) > 0)
        result[i] = np.interp(target, unique, mean_levels, left=0.05, right=0.95)
    return result, dict(pit_lower_tail_fraction=float(np.mean(flaty < flatq[:, 0])),
                        pit_upper_tail_fraction=float(np.mean(flaty > flatq[:, -1])),
                        pit_exact_quantile_fraction=float(np.mean((flaty[:, None] == flatq).any(axis=1))))


def zone_metrics(y, qd, baseline, active):
    """Coverage includes interval endpoints; bias sign is forecast minus truth."""
    if not np.isfinite(qd).all() or not np.isfinite(baseline).all():
        raise ValueError("Non-finite forecast or baseline")
    crossing = (np.diff(qd, axis=1) < 0).any(axis=1)
    # Preserve raw pinball/coverage and expose all inversions. Sorting is an
    # explicitly separate diagnostic, never a replacement for original forecasts.
    rearranged = np.sort(qd, axis=1)
    pb = pinball(y, qd, DECILES)
    pb_base = pinball(y, baseline, DECILES)
    if pb_base <= 0:
        raise ValueError("Undefined skill: non-positive climatology pinball")
    med = quantile_at(qd, 0.5)
    row = dict(pinball_dec=pb, pinball_dec_baseline=pb_base, pinball_skill=1 - pb / pb_base,
               median_bias=float(np.mean(med-y)), median_mae=float(np.mean(np.abs(med-y))),
               zero_target_fraction=float(np.mean(y == 0)), n_active_hours=int(active.sum()),
               active_hours_median_bias=float(np.mean((med-y)[active])),
               quantile_crossing_fraction=float(crossing.mean()),
               n_hours_with_quantile_crossing=int(crossing.sum()),
               max_adjacent_quantile_inversion=float(max(0, -np.diff(qd, axis=1).min())),
               pinball_dec_rearranged=pinball(y, rearranged, DECILES),
               median_bias_rearranged=float(np.mean(quantile_at(rearranged, 0.5)-y)))
    for coverage, lo, hi in ((50, 0.25, 0.75), (80, 0.1, 0.9)):
        low, high = quantile_at(qd, lo), quantile_at(qd, hi)
        inside = (y >= low) & (y <= high)
        width = high - low
        row.update({f"coverage{coverage}": float(inside.mean()), f"width{coverage}_raw_signed": float(width.mean()),
                    f"interval{coverage}_inversion_fraction": float(np.mean(width < 0)),
                    f"active_hours_coverage{coverage}": float(inside[active].mean()),
                    })
        low_r, high_r = quantile_at(rearranged, lo), quantile_at(rearranged, hi)
        inside_r = (y >= low_r) & (y <= high_r)
        width_r = high_r - low_r
        assert np.all(width_r >= 0)
        row.update({f"coverage{coverage}_rearranged": float(inside_r.mean()),
                    f"width{coverage}_rearranged": float(width_r.mean()),
                    f"active_hours_coverage{coverage}_rearranged": float(inside_r[active].mean()),
                    f"active_hours_width{coverage}_rearranged": float(width_r[active].mean())})
    pits, diagnostics = approximate_pit(y, rearranged)
    row.update(diagnostics)
    hist, edges = np.histogram(pits, bins=np.linspace(0, 1, 11))
    assert int(hist.sum()) == y.size
    return row, hist, edges


def expected_inventory():
    for model in MODELS:
        for seed in SEEDS if model.startswith("chronos") else (42,):
            for track, zones in ZONES.items():
                for zone in zones:
                    yield dict(model=model, seed=seed, track=track, zone=zone)


def parse_inputs():
    rows, histograms, inventory, hashes = [], [], [], {}
    for item in expected_inventory():
        model, seed, track, zone = (item[k] for k in ("model", "seed", "track", "zone"))
        path = OUT / "gefcom_quantiles" / f"{model}_seed{seed}_{track}_zone{zone}.npz"
        status = {**item, "source": path.relative_to(ROOT).as_posix(), "complete": False}
        y, base, indices, active = expected_zone(track, zone)
        status["n_expected_days"] = len(y)
        if not path.exists():
            inventory.append({**status, "status": "missing", "n_saved_days": 0})
            continue
        with np.load(path, allow_pickle=False) as z:
            n_saved = len(z["quantiles"])
            is_complete = bool(z["complete"])
            status.update(n_saved_days=n_saved, complete=is_complete)
            if not is_complete:
                inventory.append({**status, "status": "in_progress_excluded"})
                continue
            assert int(z["seed"]) == seed and n_saved == len(y)
            np.testing.assert_array_equal(z["window_index"], indices)
            np.testing.assert_array_equal(z["targets"], y)
            np.testing.assert_allclose(z["baseline_dec"], base, rtol=1e-12, atol=1e-12)
            q = np.asarray(z["quantiles"])
            assert q.shape[0] == len(y) and q.shape[2] == 24
            qd = nine_deciles(q, np.asarray(z["levels"]))
        result, hist, edges = zone_metrics(y, qd, base, active)
        hashes[path.relative_to(ROOT).as_posix()] = sha256(path)
        inventory.append({**status, "status": "verified_complete"})
        rows.append({**item, "status": "complete_zone", "n_days": len(y), "n_hours": y.size,
                     "n_expected_seeds": 5 if model.startswith("chronos") else 1,
                     "quantiles_available": True, "source": status["source"],
                     "aggregation": "all_valid_hours_in_zone", **result})
        for i, count in enumerate(hist):
            histograms.append({**item, "bin_left": edges[i], "bin_right": edges[i+1],
                               "count": int(count), "fraction": float(count / y.size),
                               "n_hours": y.size, "pit_method": "monotone_rearranged_nine_decile_inverse_interpolation_midrank_ties_tail_midpoints"})
    # TimesFM only has archived summaries, not quantile forecasts. No inference.
    master_path = CODE / "data" / "results_extended" / "master_probabilistic.csv"
    master = pd.read_csv(master_path)
    tfm = master[(master["src"] == "gefcom_timesfm25") & (master["model"] == "timesfm25")]
    assert len(tfm) == sum(len(z) for z in ZONES.values())
    assert not tfm.duplicated(["track", "zone"]).any()
    for _, r in tfm.iterrows():
        # Recompute only the known baseline to catch stale NaNs in other files.
        y, base, _, _ = expected_zone(r.track, int(r.zone))
        base_pb = pinball(y, base, DECILES)
        if pd.notna(r.pinball_dec_baseline):
            np.testing.assert_allclose(base_pb, r.pinball_dec_baseline, rtol=1e-10, atol=1e-10)
        if pd.notna(r.pinball_skill):
            np.testing.assert_allclose(1 - r.pinball_dec / base_pb, r.pinball_skill, rtol=1e-10, atol=1e-10)
        assert int(r.n_days) == len(y)
        metrics = {m: np.nan for m in METRICS}
        metrics.update(pinball_dec=r.pinball_dec, pinball_dec_baseline=base_pb, pinball_skill=1 - r.pinball_dec / base_pb)
        rows.append({"model": "timesfm25", "seed": 42, "track": r.track, "zone": int(r.zone),
                     "status": "summary_only_calibration_unavailable", "n_days": len(y), "n_hours": y.size,
                     "n_expected_seeds": 1, "quantiles_available": False,
                     "archived_baseline_missing": pd.isna(r.pinball_dec_baseline),
                     "source": master_path.relative_to(ROOT).as_posix() + ":src=gefcom_timesfm25",
                     "aggregation": "all_valid_hours_in_zone", **metrics})
    hashes[master_path.relative_to(ROOT).as_posix()] = sha256(master_path)
    return pd.DataFrame(rows), pd.DataFrame(histograms), pd.DataFrame(inventory), hashes


def summarize(zone_table):
    seed_rows = []
    for (model, seed, track), group in zone_table.groupby(["model", "seed", "track"], sort=False):
        complete_track = set(group.zone) == set(ZONES[track])
        seed_rows.append({"model": model, "seed": int(seed), "track": track,
                          "n_zones": len(group), "n_expected_zones": len(ZONES[track]),
                          "complete_track": complete_track, "n_hours": int(group.n_hours.sum()),
                          "quantiles_available": bool(group.quantiles_available.all()),
                          "aggregation": "equal_weight_zone_means_within_seed",
                          **{m: group[m].mean() for m in METRICS}})
    per_seed = pd.DataFrame(seed_rows)
    rows = []
    for (model, track), g in per_seed.groupby(["model", "track"], sort=False):
        complete = g[g.complete_track]
        n_expected = 5 if model.startswith("chronos") else 1
        rows.append({"model": model, "track": track, "n_seeds": len(complete),
                     "n_expected_seeds": n_expected, "all_seeds_complete": len(complete) == n_expected,
                     "n_partial_seed_tracks_excluded": int((~g.complete_track).sum()),
                     "quantiles_available": bool(g.quantiles_available.all()),
                     "seeds": ";".join(str(int(s)) for s in complete.seed),
                     "seed_sd_definition": "sample_SD_ddof1_T5; unavailable_for_single_deterministic_run",
                     **{f"{m}_{stat}": (complete[m].mean() if stat == "mean" else
                                         complete[m].std(ddof=1) if len(complete) > 1 else np.nan)
                        for m in METRICS for stat in ("mean", "sd")}})
    return per_seed, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plot", action="store_true", help="Render when the requested figure inputs are complete")
    ap.add_argument("--allow-incomplete", action="store_true", help="Explicitly labeled preview from completed real seed-tracks only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    zones, hist, inventory, hashes = parse_inputs()
    per_seed, summary = summarize(zones)
    for name, df in (("gefcom_prob_decomposition.csv", zones),
                     ("gefcom_prob_decomposition_seed.csv", per_seed),
                     ("gefcom_prob_decomposition_summary.csv", summary),
                     ("gefcom_prob_decomposition_inventory.csv", inventory)):
        atomic_csv(df, OUT / name)
    if hist.empty:
        hist = pd.DataFrame(columns=["model", "seed", "track", "zone", "bin_left", "bin_right", "count", "fraction", "n_hours", "pit_method"])
    atomic_csv(hist, OUT / "gefcom_pit_approx_histogram.csv")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete_zone_archives": int(inventory.complete.sum()), "expected_zone_archives": len(inventory),
        "all_inference_complete": bool(inventory.complete.all()),
        "metric_source": "run_gefcom_tsfm.pinball (original implementation)",
        "decile_comparison": "The original manuscript primary pinball_dec already uses the same nine levels for all models",
        "interval50": "Linear interpolation q.25/q.75 from q.1,...,q.9 for all models",
        "interval80": "q.1/q.9; inclusive endpoints",
        "raw_crossings": "Raw pinball/coverage retained; inverted intervals are empty for raw coverage and raw width is explicitly signed",
        "rearranged_diagnostic": "Per target, sort nine predicted values increasingly. Separate named columns only; original pinball and archived forecasts unchanged",
        "median_bias": "mean(q.5 - observation)",
        "aggregation": "equal-weight zone metrics within seed; mean and sample SD across complete T5 seeds only",
        "incomplete_policy": "Incomplete zones excluded; incomplete seed-tracks excluded from across-seed summaries",
        "pit": "Monotone-rearranged diagnostic only: approximate inverse interpolation, repeated value knots use mean probability, outside q.1/q.9 maps to .05/.95; no exact or randomized PIT claim",
        "solar": "All-hour primary metrics include deterministic zeros; active-hours supplement excludes only original context-defined fixed-night hours",
        "timesfm": "Only archived nine-decile pinball available; coverage/width/bias/PIT are missing, not zero",
        "units": "native track units; wind/solar target units are normalized power; no cross-track pooling of width",
        "input_sha256": hashes,
    }
    (OUT / "gefcom_prob_decomposition_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("complete_zone_archives", "expected_zone_archives", "all_inference_complete")}))
    if args.plot:
        command = [sys.executable, "-B", str(CODE / "figures" / "revision" / "fig_prob_decomposition.py")]
        if args.allow_incomplete:
            command.append("--allow-incomplete")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
