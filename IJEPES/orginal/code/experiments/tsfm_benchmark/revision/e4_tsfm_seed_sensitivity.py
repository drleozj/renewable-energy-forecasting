"""Secondary E4 sensitivity to the completed E2 five-seed TSFM reference.

The predefined archived-reference E4 analysis is unchanged. This sensitivity
ranks models by mean single-run RMSE (not an ensemble forecast), then pairs
LSTM/T5 by seed if a T5 model is selected. Selection on the test benchmark is
descriptive and does not estimate a universal data requirement.
"""
import json
from t01_support import *
from e3_contamination import files_for, safe_dm
from t01_aggregate import read_prediction

SEEDS = {42, 1, 2, 3, 4}
T5 = {"chronos-small", "chronos-base"}
FIXED = {"bolt-small", "bolt-base", "timesfm25"}
TASKS = ["wind", "wind_total", "load", "solar"]
LENGTHS = {"3m": 3, "6m": 6, "1y": 12, "2y": 24, "3y": 36}


def main():
    point = pd.read_csv(OUT / "point_multiseed_raw.csv")
    curve = pd.read_csv(OUT / "lstm_learning_curve.csv")
    if len(point) != 110 or len(curve) != 200:
        print(json.dumps({"status": "pending_full_E2_E4", "E2_cells": len(point), "E4_cells": len(curve)}))
        return
    refs, comparisons = [], []
    for task in TASKS:
        for year in (2024, 2025):
            wins = list(daily_windows(load_series(task), year))
            dates = pd.DatetimeIndex([w[0] for w in wins])
            target = np.stack([w[2] for w in wins])
            pers = np.stack([persistence_forecast(w[1]) - w[2] for w in wins])
            pers_rmse = rmse(pers)
            archive = files_for(task, year)
            errors = {}
            scores = {}
            archived_scores = {}
            for model in sorted(T5 | FIXED):
                old = read_prediction(archive[model], dates) - target
                archived_scores[model] = rmse(old)
                if model in FIXED:
                    scores[model] = rmse(old)
                    for seed in SEEDS:
                        errors[(model, seed)] = old
                else:
                    p = point[(point.model == model) & (point.series == task) & (point.year == year)]
                    assert set(p.seed) == SEEDS and len(p) == 5
                    scores[model] = float(p.rmse.mean())
                    for seed in SEEDS:
                        pred = read_prediction(OUT / "point_predictions" / f"{model}_seed{seed}_{task}_{year}_raw.csv", dates)
                        errors[(model, seed)] = pred - target
                        stored = p.loc[p.seed == seed, "rmse"].iloc[0]
                        assert np.isclose(rmse(pred - target), stored, rtol=1e-10, atol=1e-9)
            best = min(scores, key=scores.get)
            original_best = min(archived_scores, key=archived_scores.get)
            for model in sorted(scores):
                refs.append(dict(series=task, year=year, model=model,
                                 reference_rmse=scores[model], reference_skill=skill(scores[model], pers_rmse),
                                 is_best_five_seed_reference=model == best,
                                 is_best_archived_reference=model == original_best,
                                 winner_changed=best != original_best,
                                 n_seeds=5 if model in T5 else 1))
            for train_len, months in LENGTHS.items():
                for seed in sorted(SEEDS):
                    path = OUT / "e4" / f"{task}_{train_len}_seed{seed}" / f"predictions_{year}.csv"
                    err = read_prediction(path, dates) - target
                    other = errors[(best, seed)]
                    stat, p = safe_dm(err, other)
                    comparisons.append(dict(series=task, year=year, train_len=train_len, train_months=months,
                        seed=seed, best_tsfm=best, archived_best_tsfm=original_best,
                        winner_changed=best != original_best, lstm_rmse=rmse(err), tsfm_rmse=rmse(other),
                        delta_skill=(rmse(other)-rmse(err))/pers_rmse, dm_stat=stat, dm_p=p,
                        comparator_source="E2_same_seed" if best in T5 else "archived_fixed_forecast"))
    raw = pd.DataFrame(comparisons)
    atomic_csv(pd.DataFrame(refs), OUT / "e4_tsfm_reference_sensitivity.csv")
    atomic_csv(raw, OUT / "e4_tsfm_seed_sensitivity_raw.csv")
    summaries = []
    for keys, g in raw.groupby(["series", "year", "train_len", "train_months"]):
        assert set(g.seed) == SEEDS and len(g) == 5
        summaries.append(dict(zip(["series", "year", "train_len", "train_months"], keys),
            best_tsfm=g.best_tsfm.iloc[0], archived_best_tsfm=g.archived_best_tsfm.iloc[0],
            winner_changed=bool(g.winner_changed.iloc[0]), delta_skill_mean=g.delta_skill.mean(),
            delta_skill_sd=g.delta_skill.std(ddof=1), n_better=int((g.delta_skill > 0).sum()),
            n_significantly_better=int(((g.delta_skill > 0) & (g.dm_p < .05)).sum())))
    summary = pd.DataFrame(summaries)
    atomic_csv(summary, OUT / "e4_tsfm_seed_sensitivity_summary.csv")
    crosses = []
    primary = pd.read_csv(OUT / "lstm_learning_curve_crossings.csv")
    for (task, year), g in summary.groupby(["series", "year"]):
        positive = g[g.delta_skill_mean > 0].sort_values("train_months")
        crossing = positive.iloc[0].train_len if len(positive) else "not_observed"
        old = primary[(primary.series == task) & (primary.year == year)].iloc[0]
        three = g[g.train_len == "3y"].iloc[0]
        crosses.append(dict(series=task, year=year, best_tsfm=g.best_tsfm.iloc[0],
            archived_best_tsfm=g.archived_best_tsfm.iloc[0], crossing_train_len=crossing,
            primary_crossing_train_len=old.crossing_train_len,
            crossing_changed=crossing != old.crossing_train_len,
            three_year_all_seeds_better=three.n_better == 5,
            three_year_all_seeds_dm_significant=three.n_significantly_better == 5))
    atomic_csv(pd.DataFrame(crosses), OUT / "e4_tsfm_seed_sensitivity_crossings.csv")
    print(json.dumps({"status": "complete", "comparisons": len(raw), "reference_cells": len(refs),
                      "interpretation": "secondary descriptive sensitivity; primary archived-reference E4 unchanged"}))


if __name__ == "__main__":
    main()
