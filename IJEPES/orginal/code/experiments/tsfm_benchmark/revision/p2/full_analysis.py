"""T13 seven analyses from complete archived predictions, without model inference.

Run with the existing energy-data Python; no package installation is required.
--preflight validates inputs/old predictions and inventories new completions only.
The default refuses to publish statistical tables unless all 312 new jobs pass.
Release dates require --release-dates-json with status=verified_by_T14,
dates={chronos2:YYYY-MM-DD,moirai-small:...,moirai-base:...,tirex:...},
t14_report=<root-relative existing report>, t14_report_sha256=<SHA-256>,
sources={model:[source URLs or citation identifiers]}. No dates are inferred.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import re

from full_analysis_io import *


def summarize_seed(frame, keys, metrics):
    rows = []
    for key, group in frame.groupby(keys, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        model = str(group.model.iloc[0])
        require(set(group.seed) == set(seeds(model)) and len(group) == len(seeds(model)), f"Incomplete seeds: {key}")
        rows.append(dict(zip(keys, key), n_seeds=len(group), seeds=";".join(map(str, seeds(model))),
                         seed_sd_definition="sample_SD_ddof1; missing for deterministic single run",
                         **{f"{metric}_{stat}": (group[metric].mean() if stat == "mean" else group[metric].std(ddof=1))
                            for metric in metrics for stat in ("mean", "sd")}))
    return pd.DataFrame(rows)


def choose_references(data, job):
    jid = job["id"]
    scores = {model: float(np.mean([rmse(data.errors[model, seed, jid]) for seed in seeds(model)])) for model in MODELS}
    archived = {model: rmse(data.archive_errors[model, jid]) for model in OLD}
    return min(archived, key=archived.get), min(OLD, key=scores.get), min(scores, key=scores.get), scores


def dm_row(error, other, **labels):
    stat, probability = safe_dm(error, other)
    delta = rmse(error) - rmse(other)
    return dict(labels, dm_stat=stat, dm_p=probability, significant_05=probability < .05,
                delta_rmse_model_minus_reference=delta,
                significant_direction=("model_better" if delta < 0 else "reference_better") if probability < .05 else "not_rejected",
                inference="exploratory_two_sided_uncorrected; non-rejection is not equivalence")


def point_tables(data):
    rows, dm, refs, baseline_audit = [], [], [], []
    for j in data.jobs:
        if j["domain"] != "point":
            continue
        jid = j["id"]
        old_best, mean_best, all_best, scores = choose_references(data, j)
        baselines = data.baselines[jid]
        pers_rmse = rmse(baselines["persistence_unclipped"])
        for model in MODELS:
            refs.append(dict(series=j["series"], year=j["year"], model=model,
                             mean_single_run_rmse=scores[model], n_seeds=len(seeds(model)),
                             archived_seed42_rmse=rmse(data.archive_errors[model, jid]) if model in OLD else np.nan,
                             best_old_archived=old_best, best_old_five_seed_mean=mean_best, best_nine_five_seed_mean=all_best,
                             is_best_nine_five_seed_mean=model == all_best,
                             selection="test-benchmark descriptive; fixed once per series/year, not per new seed"))
            for seed in seeds(model):
                error = data.errors[model, seed, jid]
                stat, probability = safe_dm(error, baselines["persistence_unclipped"])
                rows.append(dict(model=model, seed=seed, series=j["series"], year=j["year"], n_days=len(error),
                                 rmse=rmse(error), mae=mae(error), pers_rmse=pers_rmse, skill=skill(rmse(error), pers_rmse),
                                 dm_vs_persistence=stat, p_vs_persistence=probability,
                                 persistence_definition="common.persistence_forecast: preceding 24 hours, unclipped",
                                 significant_05=probability < .05,
                                 significant_bonferroni72=probability < .05/72 if j["series"] in TASKS else np.nan,
                                 bonferroni_family="secondary 9 checkpoints x 4 Elia series x 2 years per seed scenario; no joint seed family",
                                 source=data.point_sources[model, seed, jid]))
                labels = dict(model=model, seed=seed, series=j["series"], year=j["year"], n_days=len(error))
                for ref in ("persistence_unclipped", "persistence", "mstl-autoarima"):
                    if ref in baselines:
                        dm.append(dm_row(error, baselines[ref], **labels, reference=ref, reference_seed=42,
                                         reference_scope="archived_clipped" if ref == "persistence" else "primary_common" if ref == "persistence_unclipped" else "original_statistical_baseline",
                                         status="available"))
                    else:
                        dm.append(dict(labels, reference=ref, reference_seed=42, reference_scope="original_statistical_baseline",
                                       status="not_available_in_original_archive"))
                dm.append(dm_row(error, data.archive_errors[old_best, jid], **labels,
                                 reference=old_best, reference_seed=42, reference_scope="best_original_archived_seed42_primary", status="available"))
                comparator_seeds = (seed,) if model in SAMPLING and mean_best in SAMPLING else seeds(mean_best)
                for other_seed in comparator_seeds:
                    dm.append(dm_row(error, data.errors[mean_best, other_seed, jid], **labels,
                                     reference=mean_best, reference_seed=other_seed,
                                     reference_scope="best_original_mean_single_run_RMSE_sensitivity", status="available"))
        if "persistence" in baselines:
            original, archive = baselines["persistence_unclipped"], baselines["persistence"]
            baseline_audit.append(dict(series=j["series"], year=j["year"], archived_available=True,
                                      identical=np.array_equal(original, archive), n_different_hours=int((original != archive).sum()),
                                      unclipped_rmse=rmse(original), archived_rmse=rmse(archive),
                                      max_abs_forecast_difference=float(np.abs(original-archive).max())))
        else:
            baseline_audit.append(dict(series=j["series"], year=j["year"], archived_available=False))
    raw = pd.DataFrame(rows)
    require(len(raw) == 275 and not raw.duplicated(["model", "seed", "series", "year"]).any(), "Point 25 effective runs x 11 cells")
    summary = summarize_seed(raw, ["model", "series", "year"], ["rmse", "mae", "skill"])
    atomic_csv(raw, "point_seed.csv")
    atomic_csv(summary, "point_summary.csv")
    atomic_csv(summary[summary.series.isin(TASKS)], "elia_main_table.csv")
    atomic_csv(pd.DataFrame(dm), "point_dm.csv")
    atomic_csv(pd.DataFrame(refs), "point_reference_selection.csv")
    atomic_csv(pd.DataFrame(baseline_audit), "persistence_alias_audit.csv")
    for frame, name in ((raw, "cross_continent_seed.csv"), (summary, "cross_continent_summary.csv")):
        atomic_csv(frame[frame.series.isin(["aemo_wind", "dkasc_solar"])], name)
    return raw, summary, pd.DataFrame(dm), pd.DataFrame(refs)


def annotate_exposure(frame):
    """Preserve model IDs; add a separate display footnote and audited scope."""
    frame = frame.copy()
    rows = []
    for row in frame.itertuples():
        known = row.track == "load" and row.model in ("timesfm25", "moirai-small", "moirai-base")
        if known:
            status = "confirmed_training_corpus_inclusion"
            note = "GEFCom2014 load is in the disclosed training corpus; score is not a strictly unseen-data result"
        elif row.model in ("bolt-small", "bolt-base"):
            status = "unknown_itemized_training_manifest_unavailable"
            note = "Cannot verify absence from an undisclosed training manifest"
        elif row.model == "timesfm25":
            status = "not_found_in_disclosed_subset_additional_data_unresolved"
            note = "Not listed in GiftEvalPretrain; absence from every augmented source is not established"
        else:
            status = "not_found_in_disclosed_training_manifest"
            note = "Not found in the audited public manifest; not proof of zero contamination"
        source = "revision/reports/T14/pretraining_corpora_p2.md" if row.model in NEW else "revision/reports/T02/pretraining_corpora.md"
        rows.append(dict(known_load_training_exposure=known, pretraining_exposure_status=status,
                         display_model=row.model + ("†" if known else ""), exposure_note=note, exposure_source=source))
    for column in rows[0] if rows else ():
        frame[column] = [r[column] for r in rows]
    return frame


def probability_tables(data, old_zones, old_histograms):
    for source in ("revision/reports/T14/pretraining_corpora_p2.md", "revision/reports/T02/pretraining_corpora.md"):
        data.hashes[source] = sha256(ROOT / source)
    rows, histograms = [], []
    for model in NEW:
        for seed in seeds(model):
            for j in data.jobs:
                if j["domain"] != "gefcom":
                    continue
                item = data.artifacts[model, seed, j["id"]]
                a = data.arrays[j["id"]]
                active = ~(a["contexts"].reshape(-1, 7, 24) == 0).all(axis=1) if j["series"] == "solar" else np.ones_like(a["targets"], dtype=bool)
                result, hist, edges = zone_metrics(a["targets"], item["quantiles"], a["baseline_deciles"], active)
                labels = dict(model=model, seed=seed, track=j["series"], zone=j["zone"])
                rows.append(dict(labels, status="verified_complete", n_days=len(a["targets"]), n_hours=a["targets"].size,
                                 n_expected_seeds=len(seeds(model)), quantiles_available=True,
                                 source=item["source"], aggregation="all_valid_hours_in_zone", **result,
                                 pinball_99=item.get("pinball_99", np.nan), sec_per_window=item["sec_per_window"]))
                for i, count in enumerate(hist):
                    histograms.append(dict(labels, bin_left=edges[i], bin_right=edges[i+1], count=int(count),
                                           fraction=count/a["targets"].size, n_hours=a["targets"].size,
                                           pit_method="monotone_rearranged_nine_decile_inverse_interpolation_midrank_ties_tail_midpoints"))
    zones = annotate_exposure(pd.concat([old_zones, pd.DataFrame(rows)], ignore_index=True))
    require(len(zones) == 375 and not zones.duplicated(["model", "seed", "track", "zone"]).any(), "GEF 25 runs x 15 zones")
    for (model, seed, track), group in zones.groupby(["model", "seed", "track"]):
        require(set(group.zone) == set(ZONES[track]), f"Incomplete track denominator: {model}/{seed}/{track}")
    metrics = [*METRICS, "pinball_99"]
    per_seed = []
    for (model, seed, track), g in zones.groupby(["model", "seed", "track"], sort=False):
        per_seed.append(dict(model=model, seed=int(seed), track=track, n_zones=len(g),
                             n_expected_zones=len(ZONES[track]), n_days=int(g.n_days.sum()), n_hours=int(g.n_hours.sum()),
                             quantiles_available=bool(g.quantiles_available.all()),
                             aggregation="equal-weight complete zone metrics within seed",
                             **{m: g[m].mean() for m in metrics}))
    per_seed = annotate_exposure(pd.DataFrame(per_seed))
    summary = annotate_exposure(summarize_seed(per_seed, ["model", "track"], metrics))
    zone_summary = annotate_exposure(summarize_seed(zones, ["model", "track", "zone"], metrics))
    for frame, name in ((zones, "gefcom_zone_seed.csv"), (per_seed, "gefcom_track_seed.csv"),
                        (summary, "gefcom_track_summary.csv"), (zone_summary, "gefcom_zone_summary.csv"),
                        (pd.concat([old_histograms, pd.DataFrame(histograms)], ignore_index=True), "gefcom_approx_pit_histogram.csv")):
        atomic_csv(frame, name)
    return zones, per_seed, summary


def mechanism_tables(track_summary, zone_table, *, exclude_load=False):
    # First average repeated seeds within each checkpoint. Checkpoints/families
    # share architectures and corpora; no causal or independent-checkpoint test.
    expected_tracks = set(ZONES) - ({"load"} if exclude_load else set())
    track_summary = track_summary[track_summary.track.isin(expected_tracks)]
    zone_table = zone_table[zone_table.track.isin(expected_tracks)]
    for model, group in track_summary.groupby("model"):
        require(set(group.track) == expected_tracks and len(group) == len(expected_tracks), f"Mechanism track denominator: {model}")
    require(set(track_summary.model) == set(MODELS), "Mechanism needs all nine checkpoints")
    prefix = "mechanism_exclude_load" if exclude_load else "mechanism"
    track_scope = "exclude_load_sensitivity" if exclude_load else "primary_all_four_tracks"
    checkpoint = annotate_exposure(track_summary[["model", "track", "n_seeds", "pinball_skill_mean", "pinball_skill_sd"]])
    checkpoint["track_scope"] = track_scope
    checkpoint["mechanism"] = checkpoint.model.map(lambda m: "sampling" if m in SAMPLING else "quantile_head")
    checkpoint["sampling_distribution"] = checkpoint.model.map(lambda m: "parametric_distribution_mixture_samples" if m.startswith("moirai") else "autoregressive_token_samples" if m.startswith("chronos-") else "not_applicable")
    checkpoint["outside_chronos"] = checkpoint.model.isin(["timesfm25", "tirex", "moirai-small", "moirai-base"])
    pairs, patterns = [], []
    for scope, allowed in (("all_nine_checkpoints", set(MODELS)), ("outside_Chronos_family", {"timesfm25", "tirex", "moirai-small", "moirai-base"})):
        subset = checkpoint[checkpoint.model.isin(allowed)]
        contrasts = []
        for track, g in subset.groupby("track"):
            heads = g[g.mechanism == "quantile_head"]
            sample = g[g.mechanism == "sampling"]
            contrast = float(heads.pinball_skill_mean.mean() - sample.pinball_skill_mean.mean())
            contrasts.append(contrast)
            for _, h in heads.iterrows():
                for _, s in sample.iterrows():
                    pairs.append(dict(scope=scope, track_scope=track_scope, track=track, quantile_head=h.model, sampling=s.model,
                                      known_load_exposure_in_pair=bool(h.known_load_training_exposure or s.known_load_training_exposure),
                                      delta_skill_head_minus_sampling=h.pinball_skill_mean-s.pinball_skill_mean,
                                      heads_group_mean=heads.pinball_skill_mean.mean(), sampling_group_mean=sample.pinball_skill_mean.mean(),
                                      group_delta=contrast, inference="descriptive; seeds averaged within checkpoint, no causal test"))
        rows = [p for p in pairs if p["scope"] == scope]
        positive = sum(p["delta_skill_head_minus_sampling"] > 0 for p in rows)
        status = "supported" if positive == len(rows) else "partially_supported" if np.mean(contrasts) > 0 else "not_supported"
        patterns.append(dict(scope=scope, track_scope=track_scope, status=status, positive_pair_track_contrasts=positive, total_pair_track_contrasts=len(rows),
                             positive_group_tracks=sum(v > 0 for v in contrasts), total_tracks=len(expected_tracks),
                             equal_track_mean_group_delta=float(np.mean(contrasts)),
                             criterion="supported: all pair/track contrasts positive; partial: macro group difference positive with exceptions; not_supported: macro difference nonpositive",
                             limitation="descriptive association, confounded by training corpus/architecture/scale; excluding load does not establish all remaining checkpoints are contamination-free; non-significance is not equivalence"))
    z = zone_table.groupby(["model", "track", "zone"], as_index=False).pinball_skill.mean()
    zone_contrasts = []
    for scope, allowed in (("all_nine_checkpoints", set(MODELS)), ("outside_Chronos_family", {"timesfm25", "tirex", "moirai-small", "moirai-base"})):
        for (track, zone), g in z[z.model.isin(allowed)].groupby(["track", "zone"]):
            head = g[~g.model.isin(SAMPLING)].pinball_skill.mean()
            sample = g[g.model.isin(SAMPLING)].pinball_skill.mean()
            zone_contrasts.append(dict(scope=scope, track_scope=track_scope, track=track, zone=zone, head_mean=head, sampling_mean=sample, delta=head-sample))
    atomic_csv(checkpoint, f"{prefix}_checkpoint_track.csv")
    atomic_csv(pd.DataFrame(pairs), f"{prefix}_pair_contrasts.csv")
    atomic_csv(pd.DataFrame(patterns), f"{prefix}_pattern_status.csv")
    atomic_csv(pd.DataFrame(zone_contrasts), f"{prefix}_zone_contrasts.csv")
    return pd.DataFrame(patterns)


def scale_tables(data, probability):
    point, prob = [], []
    for family, small, base in (("MOIRAI", "moirai-small", "moirai-base"), ("Chronos_T5", "chronos-small", "chronos-base"), ("Chronos_Bolt", "bolt-small", "bolt-base")):
        for seed in seeds(small):
            for j in data.jobs:
                if j["domain"] != "point":
                    continue
                a, b = data.errors[small, seed, j["id"]], data.errors[base, seed, j["id"]]
                pers = rmse(data.baselines[j["id"]]["persistence_unclipped"])
                point.append(dm_row(b, a, family=family, small=small, base=base, model=base, seed=seed,
                                    series=j["series"], year=j["year"], delta_skill_base_minus_small=(rmse(a)-rmse(b))/pers,
                                    small_rmse=rmse(a), base_rmse=rmse(b),
                                    relative_rmse_change=(rmse(b)-rmse(a))/rmse(a)))
            a = probability[(probability.model == small) & (probability.seed == seed)].set_index("track")
            b = probability[(probability.model == base) & (probability.seed == seed)].set_index("track")
            require(set(a.index) == set(ZONES) == set(b.index), "Scale probability track coverage")
            for track in ZONES:
                prob.append(dict(family=family, model=base, small=small, base=base, seed=seed, track=track,
                                 delta_pinball_skill_base_minus_small=b.loc[track, "pinball_skill"]-a.loc[track, "pinball_skill"],
                                 small_pinball_skill=a.loc[track, "pinball_skill"], base_pinball_skill=b.loc[track, "pinball_skill"]))
    point, prob = pd.DataFrame(point), pd.DataFrame(prob)
    atomic_csv(point, "scale_point_seed.csv")
    atomic_csv(prob, "scale_probability_seed.csv")
    atomic_csv(summarize_seed(point, ["model", "family", "series", "year"], ["delta_skill_base_minus_small", "relative_rmse_change"]), "scale_point_summary.csv")
    atomic_csv(summarize_seed(prob, ["model", "family", "track"], ["delta_pinball_skill_base_minus_small"]), "scale_probability_summary.csv")


def load_release_config(path):
    path = Path(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(value.get("status") == "verified_by_T14", "Release-date status must be verified_by_T14")
    require(re.fullmatch(r"[a-z0-9_]+", value["config_id"]) is not None, "Unsafe release config ID")
    require(value["analysis_role"] in ("primary", "sensitivity"), "Release analysis role")
    require(set(value["dates"]) == set(NEW), "All four checkpoint dates required")
    hashes = {relative(path): sha256(path)}
    for name, digest in ((value["t14_report"], value["t14_report_sha256"]),
                         (value["t14_corpora_report"], value["t14_corpora_report_sha256"])):
        source = ROOT / name
        require(source.is_file() and "T14" in source.as_posix(), "T14 source report required")
        require(sha256(source) == digest, f"T14 source checksum mismatch: {source}")
        hashes[relative(source)] = digest
    for model in NEW:
        require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value["dates"][model]) is not None, "Release date must be an ISO calendar date")
        pd.Timestamp(value["dates"][model], tz="UTC")
        require(value["sources"].get(model), f"Missing release-date source: {model}")
    if value["analysis_role"] == "sensitivity":
        primary_path = ROOT / value["primary_config_file"]
        require(sha256(primary_path) == value["primary_config_sha256"], "Sensitivity references stale primary config")
        primary, source_hashes = load_release_config(primary_path)
        require(primary["analysis_role"] == "primary", "Sensitivity must reference a primary config")
        changed = {m for m in NEW if value["dates"][m] != primary["dates"][m]}
        require(changed == set(value["changed_models"]) and len(changed) == 1, "Each sensitivity changes one release boundary independently")
        hashes.update(source_hashes)
    return value, hashes


def release_configurations(primary_path, sensitivity_paths=()):
    primary, hashes = load_release_config(primary_path)
    require(primary["analysis_role"] == "primary", "Primary release config is required")
    paths = list(sensitivity_paths) or [ROOT / name for name in primary.get("sensitivity_config_files", [])]
    configurations = [(Path(primary_path), primary)]
    for path in paths:
        value, more_hashes = load_release_config(path)
        require(value["analysis_role"] == "sensitivity", "Sensitivity role required")
        require(value["primary_config_sha256"] == sha256(primary_path), "Sensitivity belongs to a different primary config")
        hashes.update(more_hashes)
        configurations.append((Path(path), value))
    require(len({v["config_id"] for _, v in configurations}) == len(configurations), "Duplicate release configuration IDs")
    return configurations, hashes


def release_output_prefix(value):
    return "postrelease" if value["analysis_role"] == "primary" else "postrelease_sensitivity_" + value["config_id"]


def release_tables(data, path):
    if path is None:
        result = dict(status="pending_T14_verified_release_dates", analysis="not_run", models=list(NEW),
                      reason="Task requires T14-verified dates; candidate dates from other reports are not substituted.")
        atomic_json(result, "postrelease_status.json")
        return result
    path = Path(path)
    value, hashes = load_release_config(path)
    data.hashes.update(hashes)
    prefix = release_output_prefix(value)
    rows, rankings, ranking_metrics = [], [], []
    for model in NEW:
        require(value["sources"].get(model), f"Missing T14 release-date evidence: {model}")
        cutoff = pd.Timestamp(value["dates"][model], tz="UTC").normalize()
        for j in data.jobs:
            if j["domain"] != "point":
                continue
            mask = pd.DatetimeIndex(pd.to_datetime(data.arrays[j["id"]]["origins"], utc=True)).normalize() > cutoff
            n = int(mask.sum())
            best, _, _, _ = choose_references(data, j)
            # T08 compares full/post-release ranks on the identical date subset.
            # Here repeated stochastic runs are summarized within checkpoint,
            # then nine checkpoint mean-single-run RMSE values are ranked.
            if n >= 2:
                score_rows = []
                for candidate in MODELS:
                    full_values = [rmse(data.errors[candidate, s, j["id"]]) for s in seeds(candidate)]
                    post_values = [rmse(data.errors[candidate, s, j["id"]][mask]) for s in seeds(candidate)]
                    score_rows.append(dict(cutoff_model=model, model=candidate, series=j["series"], year=j["year"],
                                           release_date=cutoff.date().isoformat(), n_post=n, n_seeds=len(seeds(candidate)),
                                           rmse_full_mean=float(np.mean(full_values)), rmse_post_mean=float(np.mean(post_values)),
                                           rmse_full_sd=float(np.std(full_values, ddof=1)) if len(full_values) > 1 else np.nan,
                                           rmse_post_sd=float(np.std(post_values, ddof=1)) if len(post_values) > 1 else np.nan))
                scored = pd.DataFrame(score_rows)
                scored["rank_full"] = scored.rmse_full_mean.rank(method="average")
                scored["rank_post"] = scored.rmse_post_mean.rank(method="average")
                ranking_metrics.extend(scored.to_dict("records"))
                rankings.append(dict(cutoff_model=model, series=j["series"], year=j["year"], release_date=cutoff.date().isoformat(), n_post=n,
                                     spearman_nine_checkpoints=scored.rank_full.corr(scored.rank_post, method="spearman"),
                                     full_order=" > ".join(scored.sort_values("rmse_full_mean").model),
                                     post_order=" > ".join(scored.sort_values("rmse_post_mean").model),
                                     interpretation="T08 strict-calendar subset; stochastic runs averaged within checkpoint, no ensemble"))
            for seed in seeds(model):
                labels = dict(model=model, seed=seed, series=j["series"], year=j["year"], release_date=cutoff.date().isoformat(),
                              strict_date_rule="origin UTC calendar date > release date", n_post=n, n_full=len(mask),
                              limited_power=n < 100, power_note="small subset: do not interpret non-rejection as equivalence" if n < 100 else "no formal power calculation",
                              best_original_full_sample_archived=best)
                if n < 2:
                    rows.append(dict(labels, status="no_estimable_postrelease_subset"))
                    continue
                error = data.errors[model, seed, j["id"]][mask]
                pers = data.baselines[j["id"]]["persistence_unclipped"][mask]
                reference = data.archive_errors[best, j["id"]][mask]
                stat, p = safe_dm(error, pers)
                sd, sp = safe_dm(error, reference)
                rows.append(dict(labels, status="computed", rmse=rmse(error), mae=mae(error), skill=skill(rmse(error), rmse(pers)),
                                 dm_vs_persistence=stat, p_vs_persistence=p, dm_vs_best_original=sd, p_vs_best_original=sp,
                                 inference="exploratory uncorrected, descriptive selection on full benchmark; limited power for short subsets"))
    for records, suffix in ((rows, "seed"), (ranking_metrics, "nine_model_metrics"), (rankings, "rankings")):
        frame = pd.DataFrame(records)
        frame["release_config_id"], frame["release_analysis_role"] = value["config_id"], value["analysis_role"]
        atomic_csv(frame, f"{prefix}_{suffix}.csv")
    result = dict(status="complete", analysis="run", date_source=relative(path), t14_report=value["t14_report"],
                  t14_corpora_report=value["t14_corpora_report"], config_id=value["config_id"], analysis_role=value["analysis_role"],
                  output_prefix=prefix, rows=len(rows), interpretation="Release date is not the disclosed training cutoff; post-release evaluation does not establish absence of all contamination")
    atomic_json(result, f"{prefix}_status.json")
    return result


def e4_tables(data):
    refs, comparisons = [], []
    lengths = {"3m": 3, "6m": 6, "1y": 12, "2y": 24, "3y": 36}
    for j in data.jobs:
        if j["domain"] != "point" or j["series"] not in TASKS:
            continue
        archived, old_mean, best, scores = choose_references(data, j)
        pers = rmse(data.baselines[j["id"]]["persistence_unclipped"])
        for model in MODELS:
            refs.append(dict(series=j["series"], year=j["year"], model=model, n_seeds=len(seeds(model)),
                             reference_rmse=scores[model], reference_skill=skill(scores[model], pers),
                             best_original_archived=archived, best_original_mean=old_mean, best_nine_mean=best,
                             changed_vs_original_archived=best != archived, changed_vs_original_mean=best != old_mean))
        for length, months in lengths.items():
            for seed in SEEDS:
                path = REV / "e4" / f"{j['series']}_{length}_seed{seed}" / f"predictions_{j['year']}.csv"
                err = read_prediction(path, data.arrays[j["id"]]["origins"], data.hashes) - data.arrays[j["id"]]["targets"]
                ref_seed = seed if best in SAMPLING else 42
                other = data.errors[best, ref_seed, j["id"]]
                old_other = data.errors[old_mean, seed if old_mean in SAMPLING else 42, j["id"]]
                comparisons.append(dm_row(err, other, series=j["series"], year=j["year"], train_len=length, train_months=months,
                                          seed=seed, best_tsfm=best, reference_seed=ref_seed, old_best_mean=old_mean,
                                          old_best_archived=archived, lstm_rmse=rmse(err), tsfm_rmse=rmse(other),
                                          delta_skill=(rmse(other)-rmse(err))/pers,
                                          old_mean_delta_skill=(rmse(old_other)-rmse(err))/pers,
                                          archived_delta_skill=(rmse(data.archive_errors[archived, j["id"]])-rmse(err))/pers,
                                          comparator_source="same_seed_sampling" if best in SAMPLING else "fixed_quantile_head"))
    raw = pd.DataFrame(comparisons)
    require(len(raw) == 200, "E4 requires all 200 stored LSTM cells")
    summary = []
    for key, g in raw.groupby(["series", "year", "train_len", "train_months"]):
        require(set(g.seed) == set(SEEDS) and len(g) == 5, "E4 missing seed")
        summary.append(dict(zip(["series", "year", "train_len", "train_months"], key), best_tsfm=g.best_tsfm.iloc[0],
                            old_best_mean=g.old_best_mean.iloc[0], old_best_archived=g.old_best_archived.iloc[0],
                            delta_skill_mean=g.delta_skill.mean(), delta_skill_sd=g.delta_skill.std(ddof=1),
                            old_mean_delta_skill_mean=g.old_mean_delta_skill.mean(), archived_delta_skill_mean=g.archived_delta_skill.mean(),
                            n_better=int((g.delta_skill > 0).sum()), n_significantly_better=int(((g.delta_skill > 0) & (g.dm_p < .05)).sum())))
    summary = pd.DataFrame(summary)
    crossings = []
    for (series, year), g in summary.groupby(["series", "year"]):
        row = dict(series=series, year=year, best_tsfm=g.best_tsfm.iloc[0], old_best_mean=g.old_best_mean.iloc[0], old_best_archived=g.old_best_archived.iloc[0])
        for field, name in (("delta_skill_mean", "nine_model"), ("old_mean_delta_skill_mean", "old_five_seed_mean"), ("archived_delta_skill_mean", "old_archived")):
            positive = g[g[field] > 0].sort_values("train_months")
            row[name + "_crossing"] = positive.train_len.iloc[0] if len(positive) else "not_observed"
        row["changed_vs_old_archived"] = row["nine_model_crossing"] != row["old_archived_crossing"]
        row["changed_vs_old_mean"] = row["nine_model_crossing"] != row["old_five_seed_mean_crossing"]
        row["interpretation"] = "benchmark-selected descriptive threshold; includes an additional complete 2023 validation year; not universal deployment-history requirement"
        crossings.append(row)
    for frame, name in ((pd.DataFrame(refs), "e4_reference_scores.csv"), (raw, "e4_seed_comparisons.csv"),
                        (summary, "e4_length_summary.csv"), (pd.DataFrame(crossings), "e4_crossings.csv")):
        atomic_csv(frame, name)
    return pd.DataFrame(crossings)


def derived_masters(point, zones, data):
    path = BENCH.parents[1] / "data/results_extended/master_deterministic.csv"
    master = pd.read_csv(path)
    data.hashes[relative(path)] = sha256(path)
    additions = point[(point.model.isin(NEW)) & (point.seed == 42)].rename(columns={"series": "task", "dm_vs_persistence": "dm_stat", "p_vs_persistence": "dm_p"}).copy()
    additions["variant"], additions["ctx"] = "raw", 168
    require(len(additions) == 44 and not master.model.isin(NEW).any(), "Existing master already contains P2 labels")
    atomic_csv(pd.concat([master, additions[master.columns]], ignore_index=True), "master_deterministic_p2.csv")
    path = BENCH.parents[1] / "data/results_extended/master_probabilistic.csv"
    schema = pd.read_csv(path).columns
    data.hashes[relative(path)] = sha256(path)
    primary = zones[zones.seed == 42].copy()
    require(len(primary) == 135, "Probability primary master requires nine x fifteen complete cells")
    primary["src"] = primary.model.map(lambda m: f"p2_derived_{m}")
    # New timing is recorded by the runner; old unknown timing stays missing.
    if "sec_per_window" not in primary:
        primary["sec_per_window"] = np.nan
    atomic_csv(primary.reindex(columns=schema), "master_probabilistic_p2.csv")
    atomic_csv(primary.reindex(columns=[*schema, "display_model", "known_load_training_exposure", "pretraining_exposure_status", "exposure_note", "exposure_source"]),
               "master_probabilistic_p2_exposure.csv")


def report_fragment(point, probabilities, patterns, crossings, release):
    lines = ["# T13 P2 analysis fragment", "", "These tables are derived from completed verified forecast archives; no manuscript was changed.", "",
             "## 1. Point main table and DM", "", "Nine checkpoints; RMSE/MAE/skill use original common.py. Sampling-model results are single-run seed mean ± sample SD, not an ensemble.",
             "Primary best-original TSFM is selected once per cell from the original archived seed-42 predictions. The five-seed-mean choice is a separate sensitivity. The unclipped common persistence and archived clipped alias are separately reported.",
             "DM is exploratory, two-sided and uncorrected unless explicitly labeled Bonferroni72. Failure to reject does not establish equivalence. MSTL is unavailable in the original Australian archives.", "",
             "## 2. GEFCom and E2b", "", "All 15 zones enter, including all 10 wind zones. Aggregate zones equally within each seed, then report mean ± sample SD across five sampling seeds. No seed SD is claimed for deterministic heads.",
             "Coverage/width/bias use original E2b functions. Raw and rearranged diagnostics remain separate. TimesFM has archived pinball but no quantile archive, so calibration diagnostics are unavailable. Approximate nine-decile PIT is descriptive, not an exact PIT uniformity test.", "",
             "## 3. Mechanism association", ""]
    for _, r in patterns.iterrows():
        lines.append(f"- {r.track_scope}, {r.scope}: {r.status}; positive head-minus-sampling contrasts {r.positive_pair_track_contrasts}/{r.total_pair_track_contrasts}; equal-track group difference {r.equal_track_mean_group_delta:.6g}.")
    lines += ["", "MOIRAI samples a parametric mixture distribution; it is not the same generative mechanism as Chronos-T5 token sampling. Seeds are averaged within checkpoint before mechanism contrasts. Architecture, data and scale remain confounded; these are associations, not causal mechanism tests.", "",
              "## 4. Model scale", "", "MOIRAI small/base, Chronos-T5 small/base and Bolt small/base are compared within the same series/year/seed and track/seed. Scale tables report paired differences and exploratory DM, without interpreting non-rejection as scale equivalence.", "",
              "## 5. Post-release subset", "", f"Status: {release['status']}. Analysis: {release['analysis']}.", "",
              "## 6. Australia", "", "See cross_continent_seed.csv and cross_continent_summary.csv for AEMO 2024/2025 and DKASC 2025. These datasets are separate benchmark domains, not replicated continents for causal transfer inference.", "",
              "## 7. E4 reference", "", f"Best-reference change alters {int(crossings.changed_vs_old_archived.sum())}/8 archived-reference crossing labels and {int(crossings.changed_vs_old_mean.sum())}/8 old five-seed-mean crossing labels.",
              "The nine-model line uses mean single-run RMSE; LSTM comparison uses matched seeds for a sampling winner or the fixed deterministic forecast. Original LSTM predictions are reused without retraining. Reported months exclude the additional fixed 2023 validation year.", "",
              "## Abstract claim boundaries", "", "The former five-checkpoint scope must be updated to nine after integration. Point skill/ranges, probabilistic mechanism/coverage statements, scale claims, and E4 thresholds must be checked against the new tables. Context-length saturation and TSO forecast blending were not rerun for the added models, so the old evidence does not justify extending those statements to all nine checkpoints."]
    lines += ["", "Known corpus exposure: TimesFM and both MOIRAI checkpoints carry a dagger on GEFCom load; those scores are not strictly unseen-data evidence. The primary analysis retains all four tracks. The separate exclude-load sensitivity removes load for every checkpoint, retaining wind/solar/price and all ten wind zones. This restriction does not prove the remaining benchmark is contamination-free, especially for undisclosed Bolt training data.",
              "Release dates are the T14-verified conservative primary boundaries, with each paper/blog/HF alternative reported separately. Release date is not the exact training cutoff, and short post-release subsets cannot establish equivalence or absence of contamination."]
    lines += ["", "New checkpoint summaries:", ""]
    for model in NEW:
        p = point[point.model == model]
        q = probabilities[probabilities.model == model]
        lines.append(f"- {model}: mean point skill positive in {int((p.skill_mean > 0).sum())}/11 cells; mean GEFCom pinball skill positive in {int((q.pinball_skill_mean > 0).sum())}/4 tracks; point skill range {p.skill_mean.min():.4f} to {p.skill_mean.max():.4f}.")
    (OUT / "report_fragment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_gpu_cohort(inventory):
    require(len(inventory) == 312 and all(r["complete"] for r in inventory), "GPU cohort requires all 312 completed jobs")
    require(set(r["model"] for r in inventory) == set(NEW), "All four new checkpoints must be rerun on GPU")
    require(len({r["prediction_root"] for r in inventory}) == 1, "Do not mix prediction cohorts")
    require(all(str(r.get("device", "")).startswith("cuda") for r in inventory),
            "Final P2 inference must be one complete GPU cohort for all four new checkpoints; CPU partials must not be mixed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--release-dates-json", type=Path, default=OUT / "release_dates_T14_primary.json")
    parser.add_argument("--release-sensitivity-json", type=Path, action="append", default=[])
    parser.add_argument("--validate-dates-only", action="store_true", help="Validate T14 hashes and configuration only; no forecast statistics")
    parser.add_argument("--prediction-root", type=Path, default=FULL / "gpu/predictions")
    parser.add_argument("--samplecheck-receipt", type=Path, help="Hash-bound batch audit returned from the original GPU MOIRAI environment")
    args = parser.parse_args()
    configurations, date_hashes = release_configurations(args.release_dates_json, args.release_sensitivity_json)
    if args.validate_dates_only:
        result = dict(status="verified_dates_waiting_GPU_full_predictions", analysis="not_run", verified_configurations=len(configurations),
                      configurations=[dict(config_id=v["config_id"], analysis_role=v["analysis_role"], dates=v["dates"], path=relative(p)) for p, v in configurations],
                      source_sha256=date_hashes, timestamp=datetime.now(timezone.utc).isoformat())
        atomic_json(result, "release_dates_validation.json")
        atomic_json(dict(status=result["status"], analysis="not_run", models=list(NEW),
                         reason="T14 dates verified; all four new checkpoints must be rerun as a separate complete GPU cohort before analysis",
                         primary_date_config=relative(args.release_dates_json)), "postrelease_status.json")
        print(json.dumps(result, indent=2))
        return
    prediction_root = checked_prediction_root(args.prediction_root)
    data = Inputs()
    data.hashes.update(date_hashes)
    data.load_old_point()
    old_zones, old_hist = data.load_old_probability()
    # GPU sample audit is executed remotely in its producer environment, never
    # silently substituted by a Windows/CPU calculation.
    sample_audit = args.samplecheck_receipt
    complete = data.load_new(metadata_only=args.preflight, sample_audit=sample_audit, prediction_root=prediction_root)
    atomic_csv(pd.DataFrame(data.inventory), "new_artifact_inventory.csv")
    status = dict(status="ready_for_full_analysis" if complete else "pending_full_predictions", new_completed=sum(r["complete"] for r in data.inventory),
                  new_expected=len(data.inventory), old_point_runs=len(data.errors) if args.preflight else 143,
                  old_probability_zone_runs=len(old_zones), point_windows=4016, gefcom_windows=440,
                  old_sources_verified=True, new_sources_byte_and_alignment_verified=complete,
                  analysis_run=False, timestamp=datetime.now(timezone.utc).isoformat())
    status["prediction_root"] = relative(prediction_root)
    status["required_device_family"] = "cuda_all_four_new_checkpoints"
    atomic_json(status, "preflight_status.json")
    if args.preflight:
        print(json.dumps(status, indent=2))
        return
    require(complete, "Full analysis not run: one or more of 312 new job artifacts/receipts is missing")
    require(len(data.errors) == 275, "Incomplete combined point grid")
    validate_gpu_cohort(data.inventory)
    point, summary, dm, refs = point_tables(data)
    zones, probability, probability_summary = probability_tables(data, old_zones, old_hist)
    patterns = pd.concat([mechanism_tables(probability_summary, zones),
                          mechanism_tables(probability_summary, zones, exclude_load=True)], ignore_index=True)
    scale_tables(data, probability)
    release = release_tables(data, args.release_dates_json)
    release["sensitivity_results"] = [release_tables(data, path) for path, value in configurations if value["analysis_role"] == "sensitivity"]
    atomic_json(release, "postrelease_configurations_status.json")
    crossings = e4_tables(data)
    derived_masters(point, zones, data)
    report_fragment(summary, probability_summary, patterns, crossings, release)
    for path in (Path(__file__), HERE / "full_analysis_io.py", HERE / "full_analysis_samplecheck.py", BENCH / "common.py", BENCH / "revision/e2b_decomposition.py", BENCH / "revision/e3_contamination.py"):
        data.hashes[relative(path)] = sha256(path)
    outputs = {relative(p): sha256(p) for p in OUT.iterdir() if p.suffix in (".csv", ".md", ".json") and p.name != "analysis_manifest.json"}
    atomic_json(dict(status="complete_except_pending_T14" if release["analysis"] == "not_run" else "complete",
                     timestamp=datetime.now(timezone.utc).isoformat(), statistical_analyses=[1, 2, 3, 4, 6, 7],
                     postrelease=release, point_seed_rows=len(point), probability_seed_zone_rows=len(zones),
                     prediction_root=relative(prediction_root), required_device_family="cuda_all_four_new_checkpoints",
                     primary_deterministic_master="preserved original rows plus 44 new seed42 cells",
                     primary_probability_master="all nine checkpoints x 15 zones, seed42, complete baseline denominator",
                     input_sha256=data.hashes, output_sha256=outputs,
                     interpretation="exploratory benchmark comparisons; no seed pseudoreplication; no equivalence or causal mechanism claim"), "analysis_manifest.json")
    print(json.dumps(dict(status="analysis_written", point_seed_rows=len(point), probability_seed_zone_rows=len(zones), postrelease=release), indent=2))


if __name__ == "__main__":
    main()
