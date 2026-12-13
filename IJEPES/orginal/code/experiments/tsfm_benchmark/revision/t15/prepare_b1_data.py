"""T15 B1: read frozen predictions; prepare table data without model inference."""
from pathlib import Path
import hashlib
import json
import re
import sys
import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "revision/tasks").is_dir())
AN = ROOT / "revision/results/p2/analysis"
OUT = ROOT / "revision/results/T15/B/tables"
CODE = ROOT / "IJEPES/orginal/code/experiments/tsfm_benchmark"
sys.path.insert(0, str(CODE))
from common import rmse, mae, dm_test

SOURCE_HASHES = {}
CHECKS = []

def register(path):
    p = ROOT / path if not Path(path).is_absolute() else Path(path)
    SOURCE_HASHES[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p

def read(path):
    return pd.read_csv(register(path))

def check(name, condition, **details):
    CHECKS.append(dict(check=name, passed=bool(condition), **details))
    if not condition:
        raise AssertionError((name, details))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    register(CODE / "common.py")
    manifest = json.loads(register("revision/results/p2/full/input/manifest.json").read_text(encoding="utf-8"))
    ps = read(AN / "point_seed.csv")
    inputs = {}
    for j in manifest["jobs"]:
        if j["domain"] == "point":
            with np.load(register(j["npz"]), allow_pickle=False) as z:
                inputs[(j["series"], j["year"])] = {k: z[k] for k in ["targets", "persistence", "origins"]}
    archive = read("IJEPES/orginal/code/data/results_extended/master_deterministic.csv")
    baseline = archive[(archive.variant == "raw") & (archive.ctx == 168) & ~archive.model.isin(ps.model)].copy()
    baseline_rows = []
    for _, a in baseline.iterrows():
        key = (a.task, int(a.year))
        z = inputs[key]
        common_rmse = rmse(z["persistence"] - z["targets"])
        check("baseline_window_count", len(z["targets"]) == a.n_days, model=a.model, series=a.task, year=int(a.year))
        source = ROOT / f"IJEPES/orginal/code/data/results_extended/{a.model}_{a.task}_{int(a.year)}.csv"
        alignment = "count_only; original per-window predictions unavailable (archived summary retained)"
        if source.exists():
            f = read(source)
            check("baseline_origins", np.array_equal(pd.to_datetime(f.origin, utc=True).asi8 if isinstance(pd.to_datetime(f.origin, utc=True), pd.DatetimeIndex) else pd.to_datetime(f.origin, utc=True).astype('int64').to_numpy(), pd.to_datetime(z["origins"], utc=True).asi8), model=a.model, series=a.task, year=int(a.year))
            alignment = "all original forecast origins match frozen input"
        score = common_rmse if a.model == "persistence" else float(a.rmse)
        baseline_rows.append(dict(model=a.model, series=a.task, task=a.task, year=int(a.year), n_days=int(a.n_days), rmse=score, mae=mae(z["persistence"]-z["targets"]) if a.model == "persistence" else float(a.mae), pers_rmse=common_rmse, skill=1-score/common_rmse, archived_rmse=float(a.rmse), archived_skill=float(a.skill), archived_pers_rmse=float(a.pers_rmse), persistence_definition="common preceding24 unclipped", alignment=alignment, score_source="common frozen input" if a.model == "persistence" else "original master archived RMSE; skill re-denominated only", source="IJEPES/orginal/code/data/results_extended/master_deterministic.csv"))
    for (series, year), z in inputs.items():
        if not any(a["model"]=="persistence" and a["series"]==series and a["year"]==year for a in baseline_rows):
            err=z["persistence"]-z["targets"]
            baseline_rows.append(dict(model="persistence",series=series,task=series,year=year,n_days=len(err),rmse=rmse(err),mae=mae(err),pers_rmse=rmse(err),skill=0.,archived_rmse=np.nan,archived_skill=np.nan,archived_pers_rmse=np.nan,persistence_definition="common preceding24 unclipped",alignment="frozen input; archived persistence alias absent",score_source="common frozen input",source="revision/results/p2/full/input/manifest.json"))
    pd.DataFrame(baseline_rows).to_csv(OUT / "baselines_unclipped.csv", index=False)

    # The four original Chronos checkpoints use their OWN release dates.
    dates = {"chronos-small": "2024-02-21", "chronos-base": "2024-02-21", "bolt-small": "2024-11-13", "bolt-base": "2024-11-13"}
    rows = []
    for _, a in ps[ps.model.isin(dates)].iterrows():
        z = inputs[(a.series, int(a.year))]
        f = read(a.source)
        origins = pd.to_datetime(f.origin, utc=True)
        check("original_postrelease_origin_alignment", np.array_equal(origins.astype('int64').to_numpy(), pd.to_datetime(z["origins"], utc=True).asi8), model=a.model, seed=int(a.seed), series=a.series, year=int(a.year))
        pred = f[[f"h{i}" for i in range(24)]].to_numpy(dtype=float)
        check("original_full_rmse_matches_p2", np.isclose(rmse(pred-z["targets"]), a.rmse, rtol=1e-12, atol=1e-12), model=a.model, seed=int(a.seed), series=a.series, year=int(a.year))
        cutoff = pd.Timestamp(dates[a.model], tz="UTC")
        mask = (origins.dt.normalize() > cutoff).to_numpy()
        e, b = (pred-z["targets"])[mask], (z["persistence"]-z["targets"])[mask]
        stat, prob = dm_test(e, b)
        value = rmse(e)
        rows.append(dict(model=a.model, seed=int(a.seed), series=a.series, year=int(a.year), release_date=dates[a.model], n_post=int(mask.sum()), n_full=len(mask), rmse=value, mae=mae(e), skill=1-value/rmse(b), p_vs_persistence=prob, dm_vs_persistence=stat, pers_rmse_post=rmse(b), source=a.source, evidence="T15 own-model cutoff; frozen original predictions; five-seed T5", strict_date_rule="origin UTC calendar date > release date", status="complete"))
    new = read(AN / "postrelease_seed.csv")
    for _, a in new.iterrows():
        if a.n_post:
            rows.append(dict(model=a.model, seed=int(a.seed), series=a.series, year=int(a.year), release_date=a.release_date, n_post=int(a.n_post), n_full=int(a.n_full), rmse=a.rmse, mae=a.mae, skill=a.skill, p_vs_persistence=a.p_vs_persistence, dm_vs_persistence=a.dm_vs_persistence, pers_rmse_post=a.rmse/(1-a.skill), source="revision/results/p2/analysis/postrelease_seed.csv", evidence="T13 primary conservative cutoff", strict_date_rule=a.strict_date_rule, status="complete"))
    old = read("revision/results/T08_E3/postrelease_all_models.csv")
    old = old[(old.model == "timesfm25") & (old.cutoff_label == "official_release")]
    check("timesfm_official_six_cells", len(old)==6 and (old.cutoff_date=="2025-09-15").all())
    for _, a in old.iterrows():
        rows.append(dict(model=a.model, seed=42, series=a.series, year=int(a.year), release_date=a.cutoff_date, n_post=int(a.n_days_postrelease), n_full=int(a.n_days_full), rmse=a.rmse_postrelease, mae=a.mae_postrelease, skill=a.skill_postrelease, p_vs_persistence=np.nan, dm_vs_persistence=np.nan, pers_rmse_post=a.pers_rmse_postrelease, source="revision/results/T08_E3/postrelease_all_models.csv", evidence="T08 official TimesFM cutoff; no invented DM vs persistence", strict_date_rule="origin UTC calendar date > release date", status="complete"))
    post = pd.DataFrame(rows)
    check("postrelease_unique_keys", not post.duplicated(["model","seed","series","year"]).any())
    post.to_csv(OUT / "postrelease_seed_all9.csv", index=False)
    group = post.groupby(["model", "series", "year", "release_date"], sort=False)
    cells = group.agg(n_seeds=("seed","size"), n_post=("n_post","first"), n_full=("n_full","first"), rmse_mean=("rmse","mean"), rmse_sd=("rmse","std"), skill_mean=("skill","mean"), skill_sd=("skill","std"), mae_mean=("mae","mean"), mae_sd=("mae","std")).reset_index()
    for key, g in group:
        check("seed_denominator_identical", g.n_post.nunique()==1 and np.allclose(g.pers_rmse_post,g.pers_rmse_post.iloc[0],rtol=1e-12,atol=1e-12), key=str(key))
    cells.to_csv(OUT / "postrelease_cell_all9.csv", index=False)
    summary = cells.groupby(["model","release_date"],sort=False).agg(n_cells=("skill_mean","size"), n_min=("n_post","min"), n_max=("n_post","max"), positive_cells=("skill_mean",lambda x:int((x>0).sum())), skill_min=("skill_mean","min"), skill_max=("skill_mean","max")).reset_index()
    summary.to_csv(OUT / "postrelease_summary_all9.csv",index=False)

    # Snapshot only original table blocks, never the manuscript itself.
    snap = OUT / "source_tables.json"
    if not snap.exists():
        main_path = register("revision/manuscript/main.tex")
        source = main_path.read_text(encoding="utf-8")
        tables = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}",source,re.S)
        snap.write_text(json.dumps(dict(main_sha256=SOURCE_HASHES["revision/manuscript/main.tex"],tables={re.search(r"\\label\{([^}]+)\}",t).group(1):t for t in tables}),indent=2),encoding="utf-8")
    (OUT / "preparation_checks.json").write_text(json.dumps(dict(status="passed",checks=CHECKS,sources=SOURCE_HASHES,postrelease_seed_rows=len(post),postrelease_cell_rows=len(cells),baseline_rows=len(baseline_rows)),indent=2),encoding="utf-8")
    print(json.dumps(dict(status="passed",checks=len(CHECKS),postrelease_seed_rows=len(post),postrelease_cells=len(cells),baselines=len(baseline_rows))))

if __name__ == "__main__":
    main()
