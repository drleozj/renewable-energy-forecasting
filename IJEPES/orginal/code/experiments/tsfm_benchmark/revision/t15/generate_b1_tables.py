"""Generate T15 B1 booktabs fragments and a stand-alone elsarticle preview.

Run prepare_b1_data.py first. No model inference, package installation, or
manuscript editing. Display values and source keys are retained for audit.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "revision/tasks").is_dir())
AN = ROOT / "revision/results/p2/analysis"
DATA = ROOT / "revision/results/T15/B/tables"
DEST = ROOT / "revision/manuscript/tables_v2"
PREVIEW = DATA / "preview"
MODELS = ["chronos-small","chronos-base","bolt-small","bolt-base","timesfm25","chronos2","tirex","moirai-small","moirai-base"]
NAME = dict(zip(MODELS,["Chronos-T5 small","Chronos-T5 base","Chronos-Bolt small","Chronos-Bolt base",r"TimesFM~2.5","Chronos-2","TiRex",r"MOIRAI~1.1-R small",r"MOIRAI~1.1-R base"]))
SERIES = {"solar":"Solar","wind":"Offshore wind","wind_total":"Total wind","load":"Load","aemo_wind":"AEMO wind","dkasc_solar":"DKASC solar"}
FAMILY = {"Chronos_T5":"Chronos-T5","Chronos_Bolt":"Chronos-Bolt","MOIRAI":"MOIRAI"}
TABLES, CELLS, SOURCES = [], [], {}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(path):
    p = Path(path)
    SOURCES[p.relative_to(ROOT).as_posix()] = sha(p)
    return pd.read_csv(p)

def text(s):
    return str(s).replace("_",r"\_").replace("%",r"\%")

def numeric(value, sd=None, decimals=3, signed=False, *, file, key, metric, source, sd_decimals=None):
    value=float(value)
    f = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    if sd is not None and np.isfinite(sd):
        f += r"\pm" + f"{float(sd):.{decimals if sd_decimals is None else sd_decimals}f}"
    token = "$"+f+"$"
    CELLS.append(dict(file=file,key=key,metric=metric,value=value,sd=None if sd is None or not np.isfinite(sd) else float(sd),decimals=decimals,sd_decimals=sd_decimals,signed=signed,token=token,source=source))
    return token

def emit(name, caption, label, header, rows, spec, note="", groups=None, wide=True, font="scriptsize", source=""):
    env="table*" if wide else "table"
    width=r"\textwidth" if wide else r"\columnwidth"
    ncols=len(header)
    s=[f"% T15 B1; generated; source: {source}",f"\\begin{{{env}}}[!t]",r"\centering",f"\\caption{{{caption}}}",f"\\label{{{label}}}",f"\\{font}",r"\setlength{\tabcolsep}{3pt}",r"\renewcommand{\arraystretch}{1.12}",f"\\begin{{tabular*}}{{{width}}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}",r"\toprule"]
    if groups: s.extend(groups)
    s.extend([" & ".join(header)+r" \\",r"\midrule"])
    for row in rows:
        s.append(row if isinstance(row,str) else " & ".join(row)+r" \\")
    s.append(r"\bottomrule")
    s.append(r"\end{tabular*}")
    if note: s.extend([r"\par\smallskip",f"\\begin{{minipage}}{{{width}}}\\footnotesize {note}\\end{{minipage}}"])
    s.extend([f"\\end{{{env}}}",""])
    (DEST/name).write_text("\n".join(s),encoding="utf-8")
    TABLES.append(dict(file=name,label=label,rows=sum(not isinstance(x,str) for x in rows),wide=wide,source=source,sha256=sha(DEST/name)))

def one(df, **keys):
    g=df
    for k,v in keys.items():g=g[g[k]==v]
    assert len(g)==1,(keys,len(g))
    return g.iloc[0]

def main():
    for p in [DEST,PREVIEW]:p.mkdir(parents=True,exist_ok=True)
    for name in ["revision/reports/G3_decisions.md","revision/reports/T13_report.md","revision/reports/T14_report.md","revision/reports/T02/pretraining_corpora.md","revision/reports/T14/pretraining_corpora_p2.md"]:
        SOURCES[name]=sha(ROOT/name)
    point=read(AN/"point_summary.csv"); seed=read(AN/"point_seed.csv"); prob=read(AN/"gefcom_track_summary.csv"); probseed=read(AN/"gefcom_track_seed.csv")
    base=read(DATA/"baselines_unclipped.csv"); post=read(DATA/"postrelease_cell_all9.csv"); postsum=read(DATA/"postrelease_summary_all9.csv")
    sources=json.loads((DATA/"source_tables.json").read_text(encoding="utf-8"))
    SOURCES[(DATA/"source_tables.json").relative_to(ROOT).as_posix()]=sha(DATA/"source_tables.json")

    # B1.1: nine checkpoint rows, with measured counts and actual licenses.
    counts=read(ROOT/"revision/results/e5_tsfm_parameter_counts.csv").set_index("model").parameter_count.to_dict()
    for m in MODELS[5:]:
        p=ROOT/f"revision/results/p2/full/gpu/predictions/{m}/seed_42/protocol.json"
        counts[m]=json.loads(p.read_text())["adapter"]["parameter_count"];SOURCES[p.relative_to(ROOT).as_posix()]=sha(p)
    dates={"chronos-small":"2024-02-21","chronos-base":"2024-02-21","bolt-small":"2024-11-13","bolt-base":"2024-11-13","timesfm25":"2025-09-15","chronos2":"2025-10-30","tirex":"2025-05-29","moirai-small":"2024-06-14","moirai-base":"2024-06-14"}
    repo={"chronos-small":"amazon/chronos-t5-small","chronos-base":"amazon/chronos-t5-base","bolt-small":"amazon/chronos-bolt-small","bolt-base":"amazon/chronos-bolt-base","timesfm25":"google/timesfm-2.5-200m-pytorch","chronos2":"amazon/chronos-2","tirex":"NX-AI/TiRex","moirai-small":"Salesforce/moirai-1.1-R-small","moirai-base":"Salesforce/moirai-1.1-R-base"}
    modelrows=[];metadata=[]
    for m in MODELS:
        sampling=m.startswith("chronos-") or m.startswith("moirai-")
        mechanism="Token sampling" if m.startswith("chronos-") else "Parametric mixture + sampling" if m.startswith("moirai-") else "Quantile head"
        license="CC-BY-NC-4.0" if m.startswith("moirai-") else "NXAI Community" if m=="tirex" else "Apache-2.0"
        params="200 (label)" if m=="timesfm25" else f"{counts[m]/1e6:.2f}"
        modelrows.append([NAME[m],params,"xLSTM" if m=="tirex" else "Transformer",mechanism,dates[m],license])
        metadata.append(dict(model=m,parameter_count=counts.get(m),nominal_millions=200 if m=="timesfm25" else None,release_date=dates[m],license=license,license_source="https://huggingface.co/"+repo[m],license_checked="2026-12-07",parameter_source="published TimesFM model label" if m=="timesfm25" else "E5 unique-parameter audit / frozen T13 adapter metadata"))
    pd.DataFrame(metadata).to_csv(DATA/"model_metadata.csv",index=False)
    emit("models.tex","Nine zero-shot checkpoints and their public release and licensing metadata.","tab:models",["Checkpoint","Params (M)","Backbone","Output mechanism","Release used","Weight license"],modelrows,"lp{1.6cm}lp{4.0cm}lp{2.3cm}",note=r"Parameter counts are measured unique registered parameters, except the published 200M TimesFM label. Dates are HF availability for T5, Bolt, MOIRAI and Chronos-2, and official releases for TimesFM and TiRex; earlier TimesFM/TiRex weight uploads are 2025-09-02/2025-05-26. MOIRAI uses 20 paths for point medians and 500 for empirical quantiles, over five seeds, as does T5. Quantile-head checkpoints use one full run after separate reproducibility checks. Licensing is model-specific; no blanket commercial-use permission is implied.",source="T02/T14 audits; E5 counts; T13 protocols; official HF model cards")
    emit("models_comparators.tex","Statistical and local comparators retained from the original benchmark.","tab:models_comparators",["Comparator","Parameters","Information / fitting scope"],[["Persistence / seasonal-naive / climatology","--","Observed target history"],["MSTL+AutoARIMA","--","Daily seasonal decomposition and ARIMA refitting"],["Physics GHI-slope","--","DKASC GHI reference; distinct information set"],["UnivarLSTM","202,264","168 h target history; Elia 2020--22 training"],["CNN-LSTM / LSTM-Attn","2.2--2.8M","ERA5 grid encoder; with/without oracle-weather variant"]],"lp{2cm}p{9cm}",note="Local architecture variants and data access remain as originally evaluated. Original and added checkpoints were run on different archived/CPU and GPU configurations; their original timings are not ranked together here.",source="original tab:models and e5_parameter_counts.csv")

    # B1.2: 19 rows, each year has eight numeric columns. All sampling SDs shown.
    rowmodels=["persistence","tso-da6pm","seasonal-naive-168h","climatology","mstl-autoarima"]+MODELS+["univarlstm","cnn_lstm","lstm_attn","cnn_lstm_oracle","lstm_attn_oracle"]
    othernames={"persistence":"Persistence 24 h","tso-da6pm":r"TSO 18:00$^{\ddagger}$","seasonal-naive-168h":"Seasonal-naive 168 h","climatology":"Climatology","mstl-autoarima":"MSTL+AutoARIMA","univarlstm":"UnivarLSTM","cnn_lstm":"CNN-LSTM","lstm_attn":"LSTM-Attn","cnn_lstm_oracle":"CNN-LSTM (oracle wx)","lstm_attn_oracle":"LSTM-Attn (oracle wx)"}
    for year in [2024,2025]:
        fname=f"elia_{year}.tex";rows=[]
        for m in rowmodels:
            if m in [MODELS[0],"univarlstm"]:rows.append(r"\midrule")
            cells=[NAME.get(m,othernames.get(m,m))]
            for series in ["solar","wind","wind_total","load"]:
                ists=m in MODELS;a=one(point if ists else base,model=m,series=series,year=year)
                key=dict(model=m,series=series,year=year)
                value=a.rmse_mean if ists else a.rmse;sd=a.rmse_sd if ists else None
                tok=numeric(value,sd,1,file=fname,key=key,metric="rmse_mean" if ists else "rmse",source="point_summary.csv" if ists else "baselines_unclipped.csv")
                # Bold best TSFM only: local-model superiority is independently visible.
                if ists and value==point[(point.series==series)&(point.year==year)].rmse_mean.min():tok=r"\textbf{\boldmath "+tok+"}"
                cells.append(tok);cells.append(numeric(a.skill_mean if ists else a.skill,a.skill_sd if ists else None,3,True,file=fname,key=key,metric="skill_mean" if ists else "skill",source="point_summary.csv" if ists else "baselines_unclipped.csv"))
            rows.append(cells)
        groups=[r" & \multicolumn{2}{c}{Solar} & \multicolumn{2}{c}{Offshore wind} & \multicolumn{2}{c}{Total wind} & \multicolumn{2}{c}{Load} \\",r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}"]
        emit(fname,f"Elia {year}: day-ahead RMSE (MW) and skill against 24-h persistence ({366 if year==2024 else 364} daily windows per series).",f"tab:elia{year}",["Model"]+["RMSE","Skill"]*4,rows,"lrrrrrrrr",groups=groups,note=r"T5 and MOIRAI show five-seed mean$\pm$sample SD for both metrics; heads show one deterministic run. Bold identifies the lowest mean RMSE among the nine TSFMs, not a significance claim. All skills use the same untruncated preceding-24-h persistence denominator. Archived statistical/local RMSE values are retained; their skill is re-denominated consistently. CNN/attention archives provide matching window counts but not original per-window predictions. No seed-42 DM marker is attached to a five-seed mean. $^{\ddagger}$The TSO forecast is an operational reference issued at 18:00 on D$-$1 (6--30 h lead), unlike the benchmark's 0--24 h lead; it is excluded from TSFM bolding.",source="point_summary.csv; baselines_unclipped.csv")

    # B1.3: equal-zone then equal-seed; macro SD from per-seed track macro.
    fname="gefcom.tex";rows=[]
    bline=["Climatological quantiles"]
    for tr in ["wind","solar","load","price"]:
        a=one(prob,model=MODELS[0],track=tr);bline.append(f"${a.pinball_dec_baseline_mean:.4f}$ (0.000)")
    rows.append(bline+["--"]);rows.append(r"\midrule")
    for m in MODELS:
        row=[NAME[m]]
        for tr in ["wind","solar","load","price"]:
            a=one(prob,model=m,track=tr);key=dict(model=m,track=tr)
            pb=numeric(a.pinball_dec_mean,a.pinball_dec_sd,4,file=fname,key=key,metric="pinball_dec_mean",source="gefcom_track_summary.csv",sd_decimals=5)
            sk=numeric(a.pinball_skill_mean,a.pinball_skill_sd,3,True,file=fname,key=key,metric="pinball_skill_mean",source="gefcom_track_summary.csv")
            token=r"\shortstack{"+pb+r"\\("+sk+")}"
            if a.known_load_training_exposure:token+=r"$^{\dagger}$"
            row.append(token)
        g=probseed[probseed.model==m].groupby("seed").pinball_skill.mean()
        row.append(numeric(g.mean(),g.std(ddof=1),3,True,file=fname,key=dict(model=m),metric="macro_pinball_skill",source="gefcom_track_seed.csv: mean tracks within seed, then mean/SD seeds"));rows.append(row);rows.append(r"\addlinespace[2pt]")
    emit(fname,"GEFCom2014: nine-decile pinball loss, with pinball skill in parentheses.","tab:gefcom",["Checkpoint","Wind (10 zones)","Solar (3 plants)","Load","Price","Macro skill"],rows,"lccccc",note=r"Each seed first averages the complete zone set within each track; entries then give mean$\pm$sample SD for T5/MOIRAI (500 paths), or one head run. Macro skill weights the four tracks equally; its SD is across per-seed macro scores, not across tracks. $^{\dagger}$Known GEFCom2014 load exposure in TimesFM's GiftEvalPretrain and MOIRAI's LOTSA. Primary scores retain this track; the uniform exclusion sensitivity is separate. Positive skill does not imply good interval calibration.",source="gefcom_track_summary.csv; gefcom_track_seed.csv")

    # B1.4: nine explicit rows, coded overlap to avoid a very tall duplicate table.
    corp=[]
    for m in MODELS:
        if m.startswith("chronos-"):c=[r"28 public archives ($\sim$84B observations), TSMixup + KernelSynth","Pre-2024","N","H","N","N (all)"]
        elif m.startswith("bolt-"):c=[r"$\sim$100B public/synthetic observations; itemized manifest undisclosed","Undisclosed","U","U","U","U (all)"]
        elif m=="timesfm25":c=[r"GiftEvalPretrain, Wikipedia, Trends, synthetic","Partial dates","N","H","N",r"Load$^{\dagger}$; N (W/S/P)"]
        elif m.startswith("moirai-"):c=[r"LOTSA: 170 public archives, $\sim$27B observations; no synthetic","Pre-2024","N","H","N",r"Load$^{\dagger}$; N (W/S/P)"]
        elif m=="tirex":c=[r"Chronos subset + 15M synthetic GP + filtered GiftEvalPretrain (40 sets)","Pre-2024","N","H","N","N (all)"]
        else:c=[r"23 public univariate datasets + synthetic univariate/multivariate pipelines","Pre-2024","N","H","N","N (all)"]
        citation="ansari2024chronos" if m.startswith("chronos-") else "woo2024moirai" if m.startswith("moirai-") else "aksu2024gifteval" if m=="timesfm25" else "auer2025tirex" if m=="tirex" else "ansari2025chronos2" if m=="chronos2" else None
        if citation:c[0]+=r"~\cite{"+citation+"}"
        corp.append([NAME[m]]+c)
    emit("corpora.tex","Disclosed pretraining corpora and overlap audit for all nine checkpoints.","tab:corpora",["Checkpoint","Disclosed corpus","Real-corpus time","Elia","AEMO","DKASC","GEFCom2014"],corp,"p{2.6cm}p{5.4cm}p{1.9cm}cccp{2.9cm}",note=r"N: target not found in the audited disclosed manifest; not proof of no contamination. H: historical operator/domain familiarity (Monash AEMO 2019--2020), without overlap with the 2024--2025 evaluation dates. U: unknown because no itemized manifest is disclosed. $^{\dagger}$Confirmed load inclusion; W/S/P denote wind/solar/price. Listed real-corpus periods are not a fully disclosed global training cutoff. Release dates and strictly post-release windows are reported separately. TimesFM real components include Wikipedia through Nov 2023 and Trends through 2022. Chronos-2 and TiRex omit GEFCom2014 from their itemized training lists.",source="T02/pretraining_corpora.md; T14/pretraining_corpora_p2.md")

    # B1.5 summary + three manageable per-cell supplement fragments.
    rows=[]
    for m in MODELS:
        a=one(postsum,model=m);key=dict(model=m)
        rows.append([NAME[m],a.release_date,str(int(a.n_cells)),f"{int(a.n_min)}--{int(a.n_max)}",f"{int(a.positive_cells)}/{int(a.n_cells)}",numeric(a.skill_min,None,3,True,file="postrelease_summary.tex",key=key,metric="skill_min",source="postrelease_summary_all9.csv")+" to "+numeric(a.skill_max,None,3,True,file="postrelease_summary.tex",key=key,metric="skill_max",source="postrelease_summary_all9.csv")])
    emit("postrelease_summary.tex","Strictly post-release performance using each checkpoint's own release boundary.","tab:postrelease",["Checkpoint","Cutoff (UTC date)","Cells","Windows/cell","Positive cells","Mean skill range"],rows,"llrrrl",note=r"Origins on the cutoff date are excluded. T5/Bolt use their own HF dates and frozen five-seed T5/one-run Bolt forecasts, including partial 2024 and full 2025. TimesFM uses the finalized T08 official-release analysis (six 2025 cells); new checkpoints use T13 primary boundaries. Counts refer to checkpoint--series--year mean-skill cells, not independent datasets. The Bolt 2024 tail has 48 windows; Chronos-2 has 61--62 per estimable cell. Different dates imply different seasonal subsets; this is not a matched-window ranking. Release dates are not training cutoffs.",source="postrelease_summary_all9.csv; T08_E3; T13 primary")
    splits=[("postrelease_2024.tex",post[post.year==2024],"2024"),("postrelease_2025_elia.tex",post[(post.year==2025)&post.series.isin(["solar","wind","wind_total","load"])],"2025 Elia"),("postrelease_2025_australia.tex",post[(post.year==2025)&~post.series.isin(["solar","wind","wind_total","load"])],"2025 Australia")]
    for fname,frame,title in splits:
        rows=[]
        for m in MODELS:
            g=frame[frame.model==m]
            for _,a in g.iterrows():
                key=dict(model=m,series=a.series,year=int(a.year));rows.append([NAME[m],SERIES[a.series],str(int(a.n_post)),str(int(a.n_seeds)),numeric(a.rmse_mean,a.rmse_sd,2,file=fname,key=key,metric="rmse_mean",source="postrelease_cell_all9.csv"),numeric(a.skill_mean,a.skill_sd,3,True,file=fname,key=key,metric="skill_mean",source="postrelease_cell_all9.csv")])
        emit(fname,f"Per-cell strictly post-release results: {title}.","tab:"+fname[:-4],["Checkpoint","Series","Windows","Seeds","RMSE","Skill"],rows,"llrrrr",note=r"Cutoffs are checkpoint-specific (Table~\ref{tab:postrelease}); RMSE units are MW except DKASC (kW). Sampling entries show mean$\pm$sample SD. No 2024 post-release cell is estimable for TimesFM, TiRex or Chronos-2; no zero score is imputed. Persistence uses the identical subset of the preceding-24-h untruncated forecasts.",source="postrelease_cell_all9.csv")

    fname="crosscontinent.tex";rows=[]
    for m in ["persistence","climatology","physics-ghi"]+MODELS:
        if m==MODELS[0]:rows.append(r"\midrule")
        cells=[NAME.get(m,othernames.get(m,"Physics GHI-slope"))]
        for series,year in [("dkasc_solar",2025),("aemo_wind",2024),("aemo_wind",2025)]:
            if m=="physics-ghi" and series!="dkasc_solar":cells.extend(["--","--"]);continue
            ts=m in MODELS;a=one(point if ts else base,model=m,series=series,year=year);key=dict(model=m,series=series,year=year)
            cells.extend([numeric(a.rmse_mean if ts else a.rmse,a.rmse_sd if ts else None,2,file=fname,key=key,metric="rmse_mean" if ts else "rmse",source="point_summary.csv" if ts else "baselines_unclipped.csv"),numeric(a.skill_mean if ts else a.skill,a.skill_sd if ts else None,3,True,file=fname,key=key,metric="skill_mean" if ts else "skill",source="point_summary.csv" if ts else "baselines_unclipped.csv")])
        rows.append(cells)
    emit(fname,"Australian transfer: all nine checkpoints and the applicable archived baselines.","tab:xcont",["Model"]+["RMSE","Skill"]*3,rows,"lrrrrrr",groups=[r" & \multicolumn{2}{c}{DKASC 2025 (kW)} & \multicolumn{2}{c}{AEMO 2024 (MW)} & \multicolumn{2}{c}{AEMO 2025 (MW)} \\",r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"],note=r"DKASC has 365 windows; AEMO has 366/365 in 2024/2025. T5/MOIRAI: five-seed mean$\pm$sample SD. Seven of nine checkpoint mean RMSEs beat persistence on DKASC; both MOIRAI sizes do not. GHI is a distinct-information physical reference, not a target-history-only forecast. Missing Australian MSTL/local-network evaluations are not inferred. All skills use the matched untruncated persistence denominator.",source="point_summary.csv; baselines_unclipped.csv")

    for fname,src,keys,metric,caption in [("scale_point.tex","scale_point_summary.csv",["series","year"],"delta_skill_base_minus_small","Point-skill changes from small to base within each paired model family."),("scale_probability.tex","scale_probability_summary.csv",["track"],"delta_pinball_skill_base_minus_small","Probabilistic-skill changes from small to base within each paired family.")]:
        df=read(AN/src);rows=[]
        for keyvals,g in df.groupby(keys,sort=False):
            keyvals=(keyvals,) if not isinstance(keyvals,tuple) else keyvals
            row=[SERIES.get(keyvals[0],str(keyvals[0]).title()) if len(keys)>1 else str(keyvals[0]).title()]+([str(int(keyvals[1]))] if len(keyvals)>1 else [])
            for fam in ["Chronos_T5","Chronos_Bolt","MOIRAI"]:
                a=one(g,family=fam);key=dict(zip(keys,keyvals));key["family"]=fam;row.append(numeric(a[metric+"_mean"],a[metric+"_sd"],3,True,file=fname,key=key,metric=metric+"_mean",source=src))
            rows.append(row)
        emit(fname,caption,"tab:"+fname[:-4],["Series","Year"]+["Chronos-T5","Chronos-Bolt","MOIRAI"] if len(keys)==2 else ["Track","Chronos-T5","Chronos-Bolt","MOIRAI"],rows,"llrrr" if len(keys)==2 else "lrrr",note=r"Positive values favor base. T5/MOIRAI use paired identical seeds and report mean$\pm$sample SD of differences; Bolt is deterministic. Measured parameter ratios are 4.36, 4.30 and 6.61, respectively. These within-family comparisons do not establish a universal scale effect or equivalence. Only the original models have context-length ablations.",source=src)

    crossing=read(AN/"e4_crossings.csv");length=read(AN/"e4_length_summary.csv");rows=[]
    for _,a in crossing.iterrows():
        hit=a.nine_model_crossing;g=one(length,series=a.series,year=a.year,train_len=hit if hit!="not_observed" else "3y");key=dict(series=a.series,year=int(a.year),train_len=g.train_len)
        show=lambda s: "--" if s=="not_observed" else {"3m":"3","6m":"6","1y":"12","2y":"24","3y":"36"}[s]
        rows.append([SERIES[a.series],str(a.year),NAME[a.best_tsfm],show(a.old_archived_crossing),show(hit),numeric(g.delta_skill_mean,g.delta_skill_sd,3,True,file="e4_crossings.tex",key=key,metric="delta_skill_mean",source="e4_length_summary.csv"),f"{g.n_better}/5",f"{g.n_significantly_better}/5"])
    emit("e4_crossings.tex","LSTM mean-skill crossings against the best of nine zero-shot checkpoints.","tab:e4_crossings",["Series","Year","New TSFM reference","Old months","New months",r"$\Delta$skill","Better","DM significant"],rows,"lllp{1.4cm}p{1.4cm}rcc",note=r"Old months use the fixed original archived best checkpoint; the old five-seed-mean choice gives the same crossing labels. New references minimize mean single-run RMSE among nine checkpoints. $\Delta$skill and seed counts refer to the first new crossing, or 36 months if no crossing (--). Five LSTM seeds; DM is exploratory and uncorrected. Total wind 2025 crosses only in mean at 12 months (4/5 better, 0/5 significant). Every training length uses an additional complete 2023 validation year; these are test-benchmark-selected descriptive thresholds, not deployment-history guarantees.",source="e4_crossings.csv; e4_length_summary.csv")
    rows=[]
    for (series,year),g in length.groupby(["series","year"],sort=False):
        row=[SERIES[series],str(year),NAME[g.iloc[0].best_tsfm]]
        for tr in ["3m","6m","1y","2y","3y"]:
            a=one(g,train_len=tr);row.append(numeric(a.delta_skill_mean,a.delta_skill_sd,3,True,file="e4_lengths.tex",key=dict(series=series,year=int(year),train_len=tr),metric="delta_skill_mean",source="e4_length_summary.csv"))
        rows.append(row)
    emit("e4_lengths.tex","Five-seed LSTM minus best-nine-TSFM skill at every training length.","tab:e4_lengths",["Series","Year","Reference","3 months","6 months","12 months","24 months","36 months"],rows,"lllrrrrr",note=r"Mean$\pm$sample SD of seed-wise differences; positive favors LSTM. Same frozen LSTM fits and complete 2023 validation year as the original E4 experiment. Sampling references are matched by seed, never averaged as a predictive ensemble.",source="e4_length_summary.csv")
    patterns=pd.concat([read(AN/"mechanism_pattern_status.csv"),read(AN/"mechanism_exclude_load_pattern_status.csv")]);rows=[]
    for _,a in patterns.iterrows():
        rows.append(["All nine" if a.scope.startswith("all") else "Outside Chronos","Four tracks" if a.track_scope.startswith("primary") else "Exclude load",f"{a.positive_pair_track_contrasts}/{a.total_pair_track_contrasts}",numeric(a.equal_track_mean_group_delta,None,3,True,file="mechanism_sensitivity.tex",key=dict(scope=a.scope,track_scope=a.track_scope),metric="equal_track_mean_group_delta",source="mechanism_pattern_status.csv / mechanism_exclude_load_pattern_status.csv"),text(a.status.replace("_"," "))])
    emit("mechanism_sensitivity.tex","Descriptive output-mechanism association and uniform load-exclusion sensitivity.","tab:mechanism_sensitivity",["Model scope","Track scope","Head $>$ sampling",r"Mean $\Delta$skill","Predeclared status"],rows,"llrll",note="Checkpoint means are computed before pair contrasts. All eight exceptions occur on price. Outside Chronos compares TimesFM/TiRex with MOIRAI small/base. Pair counts are not independent replications. Training data, architecture and scale remain confounded; the association is not causal. Excluding load retains 14 zones including all ten wind zones.",source="mechanism*_pattern_status.csv")

    sensitivity=[]
    configs=[("chronos2","postrelease","2025-10-30"),("chronos2","postrelease_sensitivity_chronos2_blog_20251020","2025-10-20"),("chronos2","postrelease_sensitivity_chronos2_paper_20251017","2025-10-17"),("tirex","postrelease","2025-05-29"),("tirex","postrelease_sensitivity_tirex_hf_20250526","2025-05-26")]
    for mod,prefix,date in configs:
        df=read(AN/(prefix+"_seed.csv"));g=df[(df.model==mod)&(df.n_post>0)];key=dict(model=mod,cutoff=date)
        sensitivity.append([NAME[mod],date,"Primary" if prefix=="postrelease" else "Sensitivity",f"{int(g.n_post.min())}--{int(g.n_post.max())}",f"{int((g.skill>0).sum())}/{len(g)}",numeric(g.skill.min(),None,3,True,file="release_date_sensitivity.tex",key=key,metric="skill_min",source=prefix+"_seed.csv")+" to "+numeric(g.skill.max(),None,3,True,file="release_date_sensitivity.tex",key=key,metric="skill_max",source=prefix+"_seed.csv")])
    emit("release_date_sensitivity.tex","Alternative public-release dates for the two late-release head models.","tab:release_date_sensitivity",["Checkpoint","Cutoff","Role","Windows/cell","Positive cells","Skill range"],sensitivity,"lllrrl",note="Each row contains six estimable 2025 cells. The primary conservative dates remain unchanged; earlier dates are separate sensitivities. The short Chronos-2 tails limit power, and positive numerical skill does not imply significant advantage in every cell.",source="T13 postrelease primary and sensitivity CSVs")
    pa=read(AN/"persistence_alias_audit.csv");pa.to_csv(DATA/"persistence_alias_copy.csv",index=False)

    # Preserve supplied 11-row exclusion code; do not fabricate alternate rationale.
    exclusion=ROOT/"revision/reports/T14/model_exclusion_table_v2.md";SOURCES[exclusion.relative_to(ROOT).as_posix()]=sha(exclusion)
    raw=exclusion.read_text(encoding="utf-8");block=re.search(r"\\begin\{table\*\}.*?\\end\{table\*\}",raw,re.S).group()
    rows=[l for l in block.splitlines() if " & " in l and not l.startswith("Model family")]
    assert len(rows)==11,len(rows)
    block=block.replace("Excluded TSFM families and versions,","Eleven excluded TSFM families and versions,")
    (DEST/"excluded_models.tex").write_text("% T15 B1: T14 supplied LaTeX, eleven rows retained per G3-8.\n"+block+"\n",encoding="utf-8")
    TABLES.append(dict(file="excluded_models.tex",label="tab:excluded_models",rows=11,wide=True,source=exclusion.relative_to(ROOT).as_posix(),sha256=sha(DEST/"excluded_models.tex")))
    for label,fname in [("tab:datasets","datasets_retained.tex"),("tab:fewshot","fewshot_original_scope.tex")]:
        block=sources["tables"][label]
        if label=="tab:fewshot":block=block.replace("Few-shot post-hoc corrections on Elia 2024:","Few-shot corrections using the original archived runs on Elia 2024 (T5-small, Bolt-small and TimesFM only, not five-seed means; added models not evaluated):")
        (DEST/fname).write_text("% T15 B1: original table retained; no new model results inferred.\n"+block+"\n",encoding="utf-8")
        TABLES.append(dict(file=fname,label=label,rows=len([l for l in block.splitlines() if ' & ' in l]),wide="table*" in block,source="source_tables.json",sha256=sha(DEST/fname)))

    # No bibliography is re-authored. Preview defines only actually cited keys.
    citekeys=sorted(set(re.findall(r"\\cite\{([^}]+)\}","\n".join((DEST/t["file"]).read_text(encoding="utf-8") for t in TABLES))))
    preview=[r"\documentclass[5p,twocolumn]{elsarticle}",r"\usepackage{amsmath,amssymb,booktabs,graphicx,xcolor,array}",r"\usepackage[hidelinks]{hyperref}",r"\begin{document}",r"\typeout{T15-TEXTWIDTH=\the\textwidth;COLUMNWIDTH=\the\columnwidth}"]
    # Stub cross-references in this isolated preview; manuscript labels are real.
    preview.extend([r"\makeatletter",r"\expandafter\def\csname r@sec:models\endcsname{{3.2}{1}{}{section.3.2}{}}",r"\expandafter\def\csname r@sec:limitations\endcsname{{5}{1}{}{section.5}{}}",r"\makeatother"])
    for t in TABLES:
        preview.extend([r"\clearpage",r"\input{"+(DEST/t["file"]).as_posix()+"}",r"\clearpage"])
    preview.extend([r"\begin{thebibliography}{99}"]+[r"\bibitem{"+k+"} Preview reference placeholder; verified citation retained for integration." for k in citekeys]+[r"\end{thebibliography}",r"\end{document}"])
    (PREVIEW/"tables_preview.tex").write_text("\n".join(preview),encoding="utf-8")
    (DATA/"table_cells.json").write_text(json.dumps(CELLS,indent=2,ensure_ascii=False,default=lambda x:int(x) if isinstance(x,np.integer) else float(x)),encoding="utf-8")
    (DATA/"generation_manifest.json").write_text(json.dumps(dict(status="generated_pending_independent_validation_and_render_review",tables=TABLES,sources=SOURCES,numeric_cells=len(CELLS),script_sha256=sha(Path(__file__))),indent=2),encoding="utf-8")
    print(json.dumps(dict(tables=len(TABLES),numeric_cells=len(CELLS),preview=str(PREVIEW/"tables_preview.tex"))))

if __name__=="__main__":main()
