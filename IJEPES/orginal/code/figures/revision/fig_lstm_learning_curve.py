"""E4 learning curves: complete 4 x 2 comparison, with explicit preview mode.

Figure contract: quantify how the tested local LSTM's skill changes with local
training duration, and whether this pattern differs across four Elia series and
two held-out years. No general data threshold or causal claim is implied.
Archetype: quantitative grid; rows stratify series, columns contrast test years.
Style-only inheritance uses the manuscript palette and typography. All observed
seeds are retained; means and sample SD are calculated from the E4 result CSV.
No data are simulated. Default export requires the complete 200-cell grid.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
HERE = Path(__file__).resolve().parent
FIGS = HERE.parent
CODE = FIGS.parent
ROOT = CODE.parents[2]
RESULTS = ROOT / "revision/results"
OUT = RESULTS / "figures"
QA = Path(os.environ.get("T01_FIGURE_QA_PATH", str(Path.home()/".codex/skills/nature-figure/scripts")))
TASKS = ("wind", "wind_total", "load", "solar")
YEARS = (2024, 2025)
LENGTHS = {"3m":3, "6m":6, "1y":12, "2y":24, "3y":36}
SEEDS = (42, 1, 2, 3, 4)
MODELS = ("chronos-small", "chronos-base", "bolt-small", "bolt-base", "timesfm25")
TITLES = {"wind":"Offshore wind", "wind_total":"Total wind", "load":"Load", "solar":"Solar"}
LABELS = {"chronos-small":"Chronos-T5 small", "chronos-base":"Chronos-T5 base",
          "bolt-small":"Chronos-Bolt small", "bolt-base":"Chronos-Bolt base", "timesfm25":"TimesFM 2.5"}
LS = {"chronos-small":(0,(3,2)), "chronos-base":(0,(7,2)),
      "bolt-small":(0,(1,2)), "bolt-base":(0,(4,1,1,1)), "timesfm25":(0,(6,1,1,1,1,1))}

import numpy as np
import pandas as pd


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def read_data(allow_incomplete):
    path, reference = RESULTS/"lstm_learning_curve.csv", RESULTS/"lstm_learning_curve_references.csv"
    columns = ["series", "train_len", "seed", "year", "skill"]
    raw = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    if not set(columns).issubset(raw):
        raise ValueError("Learning curve CSV lacks required fields")
    if raw.duplicated(columns[:4]).any():
        raise ValueError("Duplicate series / train_len / seed / year cells")
    if len(raw) and not np.isfinite(raw.skill.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite skill in learning curve source")
    expected = set(itertools.product(TASKS, LENGTHS, SEEDS, YEARS))
    observed = set(raw[columns[:4]].itertuples(index=False,name=None))
    unexpected = observed-expected
    if unexpected:
        raise ValueError(f"Unexpected cells in source: {sorted(unexpected)}")
    missing = sorted(expected-observed)
    ref = pd.read_csv(reference)
    reference_expected = set(itertools.product(TASKS, YEARS, MODELS))
    reference_observed = set(ref[["series","year","model"]].itertuples(index=False,name=None))
    if ref.duplicated(["series","year","model"]).any() or reference_observed != reference_expected:
        raise ValueError("Reference table must contain exactly all 40 series/year/model cells")
    if not np.isfinite(ref.skill.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite TSFM reference skill")
    status = dict(complete=not missing, observed_cells=len(observed), expected_cells=len(expected),
                  missing_cells=[dict(zip(columns[:4],row)) for row in missing],
                  allow_incomplete=allow_incomplete,
                  source_hashes={path.name:file_hash(path),reference.name:file_hash(reference)},
                  statistics="LSTM arithmetic mean and sample SD (ddof=1) over independently retrained seeds; reference models are archived original runs.",
                  scope="4 Elia series x 5 calendar training durations x 5 seeds x 2 test years; no exclusions")
    write_json(status,OUT/"lstm_learning_curve_gate.json")
    if missing and not allow_incomplete:
        print(f"PENDING: {len(observed)}/200 required cells; no formal learning-curve figure exported.",flush=True)
        return None, None, status
    summary = raw.groupby(["series","year","train_len"],sort=False).skill.agg(["mean","std","count"]).reset_index()
    summary["train_months"] = summary.train_len.map(LENGTHS)
    if len(summary) and not (summary.train_months > 0).all():
        raise ValueError("Logarithmic training durations must be strictly positive")
    return summary, ref, status


def run_audit(script, args, report_path):
    command = [sys.executable,"-B",str(QA/script),*map(str,args)]
    proc = subprocess.run(command,capture_output=True,text=True,encoding="utf-8",errors="replace")
    report_path.write_text(proc.stdout+("\nSTDERR:\n"+proc.stderr if proc.stderr else ""),encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"Figure QA failed ({script}, exit {proc.returncode}); see {report_path}")
    return dict(script=script,exit_code=proc.returncode,report=report_path.name)


def render(summary, refs, status):
    for name in ("validate_figure.py","audit_panel_alignment.py","audit_pdf_text.py","audit_figure_collisions.py"):
        if not (QA/name).is_file():
            raise FileNotFoundError(f"Required figure QA script is unavailable: {QA/name}")
    sys.path.insert(0,str(FIGS))
    sys.path.insert(0,str(QA))
    from figstyle import C, W_FULL, apply_style
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, MaxNLocator
    from audit_panel_alignment import require_matplotlib_panel_alignment

    apply_style(7.5)
    # Explicit settings make publication requirements auditable in this source.
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":7.5,"pdf.fonttype":42,"svg.fonttype":"none",
                         "legend.fontsize":7.0,"xtick.labelsize":7.0,"ytick.labelsize":7.0})
    incomplete = not status["complete"]
    name = "lstm_learning_curve_incomplete_preview" if incomplete else "lstm_learning_curve"
    prefix = OUT/name
    source_report = prefix.with_suffix(".source-audit.json")
    audits = [run_audit("validate_figure.py",[Path(__file__),"--json"],source_report)]
    fig,axes = plt.subplots(4,2,figsize=(W_FULL,8.15),sharex=True,
                            gridspec_kw={"hspace":0.55,"wspace":0.26})
    fig.subplots_adjust(left=0.105,right=0.975,bottom=0.075,top=0.85)
    panel_records = []
    for row,task in enumerate(TASKS):
        subset = summary[summary.series == task]
        reference = refs[refs.series == task]
        # Wind variation is small: use its observed range so the seed-SD band
        # remains legible. Both years retain identical limits within each row.
        extents = reference.skill.tolist()
        if task not in ("wind", "wind_total"):
            extents = [0.0, *extents]
        if len(subset):
            spread = subset["std"].fillna(0.0)
            extents += (subset["mean"]-spread).tolist()+(subset["mean"]+spread).tolist()
        low,high = min(extents),max(extents)
        span = max(high-low,0.1)
        ylim = (low-0.10*span,high+0.14*span)
        for col,year in enumerate(YEARS):
            ax = axes[row,col]
            g = subset[subset.year == year].sort_values("train_months")
            r = reference[reference.year == year].set_index("model")
            for model in MODELS:
                ax.axhline(float(r.loc[model,"skill"]),color=C[model],linestyle=LS[model],
                           linewidth=0.95,alpha=0.90,zorder=1)
            ax.axhline(0.0,color="#727272",linewidth=0.55,zorder=0)
            if len(g):
                x = g.train_months.to_numpy(dtype=float)
                mean = g["mean"].to_numpy(dtype=float)
                sd = g["std"].to_numpy(dtype=float)
                assert np.all(x>0) and np.all(np.diff(x)>0)
                ax.plot(x,mean,color=C["univarlstm"],linewidth=1.8,marker="o",markersize=3.6,
                        markeredgecolor="white",markeredgewidth=0.5,zorder=4)
                have_sd = np.isfinite(sd)
                ax.fill_between(x,mean-sd,mean+sd,where=have_sd,color=C["univarlstm"],alpha=0.20,
                                linewidth=0,zorder=2)
                # A single trained length has no horizontal band; show its SD explicitly.
                if len(g)==1 and have_sd[0]:
                    ax.errorbar(x,mean,yerr=sd,color=C["univarlstm"],fmt="none",capsize=2,
                                linewidth=1.1,zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(2.6,42)
            ax.xaxis.set_major_locator(FixedLocator(list(LENGTHS.values())))
            ax.xaxis.set_major_formatter(FixedFormatter(["3","6","12","24","36"]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="x",labelbottom=True)
            ax.set_ylim(*ylim)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(axis="y",color="#E8E8E8",linewidth=0.4,zorder=-1)
            total_seeds = int(g["count"].sum()) if len(g) else 0
            suffix = f"  ({total_seeds}/25 cells)" if incomplete else ""
            ax.set_title(f"{TITLES[task]} · {year}{suffix}",pad=6,fontsize=7.8)
            letter = chr(ord("a")+row*2+col)
            ax.annotate(letter,xy=(0,1),xycoords="axes fraction",xytext=(-20,5),
                        textcoords="offset points",fontsize=9,fontweight="bold",va="bottom",ha="left")
            if col==0:
                ax.set_ylabel("Skill vs. persistence")
            panel_records.append(dict(panel=letter,series=task,year=year,
                                      role="series and held-out-year stratification of the same data-length comparison",
                                      n_seed_by_train_length={row.train_len:int(row.count) for row in g.itertuples()},
                                      spread="sample SD across seeds, ddof=1; absent for n=1 in incomplete previews",
                                      rows_in_source=total_seeds))
    handles = [Line2D([],[],color=C["univarlstm"],lw=1.8,marker="o",markersize=3.6,
                      label="UnivarLSTM (0.20M)")]
    handles += [Line2D([],[],color=C[m],linestyle=LS[m],lw=1.1,label=LABELS[m]) for m in MODELS]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(0.52,0.959),ncol=3,
               columnspacing=1.6,handlelength=2.8,labelspacing=0.7)
    title = (f"INCOMPLETE PREVIEW: {status['observed_cells']}/200 required cells" if incomplete
             else "Local-data learning curves")
    fig.text(0.52,0.981,title,ha="center",va="top",fontsize=9,fontweight="bold")
    fig.text(0.52,0.882,"LSTM: mean ±1 seed SD. TSFMs: archived zero-shot runs.",ha="center",fontsize=7)
    fig.text(0.54,0.025,"Training history (months; logarithmic scale)",ha="center",fontsize=7.5)
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(fig,json_out=prefix.with_suffix(".alignment.json"),
        overlay_svg=prefix.with_suffix(".alignment.svg"),tolerance_pt=1.5,gutter_tolerance_pt=1.5,
        require_panel_labels=True,strict=True)
    pending = prefix.with_suffix(".pending.pdf")
    fig.savefig(pending)
    audits.append(run_audit("audit_pdf_text.py",[pending,"--min-pt","5","--json"],prefix.with_suffix(".text-audit.json")))
    audits.append(run_audit("audit_figure_collisions.py",[pending,"--json-out",prefix.with_suffix(".collision-audit.json"),
        "--overlay-pdf",prefix.with_suffix(".collision-audit.pdf")],prefix.with_suffix(".collision-audit.log")))
    pending.replace(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".png"),dpi=600)
    fig.savefig(prefix.with_suffix(".svg"))
    plt.close(fig)
    caption = ("Incomplete preview; not for manuscript use. " if incomplete else "")+(
        "Local-data learning curves for the specified 202,264-parameter UnivarLSTM. "
        "Rows show Elia offshore wind, total wind, load and solar; columns show 2024 and 2025. "
        "All training intervals end on 31 December 2022, with 2023 used for early stopping. "
        "Points show arithmetic mean skill relative to 24-hour persistence; shading shows ±1 sample SD "
        "across five independently retrained seeds (42, 1, 2, 3 and 4). "
        "Horizontal lines show each TSFM's archived zero-shot run. Each evaluated year contains "
        "366 daily windows in 2024 and 364 in 2025. Skill is 1 minus model RMSE divided by "
        "persistence RMSE. The x-axis is logarithmic; connecting lines guide the eye and do not "
        "estimate a continuous training-data threshold. Y-axis limits are shared within each row, "
        "with restricted wind-panel ranges to display seed variability. No significance annotation is encoded; "
        "paired HLN-DM comparisons are supplied in the companion CSV. "
        "The figure was generated by Python/Matplotlib code assisted by OpenAI Codex; "
        "the exact assistant build was not independently recorded."
    )
    if incomplete:
        caption += " For incomplete lengths, only available seeds are displayed; no SD is drawn when fewer than two seeds are available."
    prefix.with_suffix(".caption.txt").write_text(caption+"\n",encoding="utf-8")
    summary.to_csv(prefix.with_suffix(".source-data.csv"),index=False)
    write_json(dict(status=status,panels=panel_records,alignment=alignment["verdict"],audits=audits,
                    visual_review="Required on this exact render; automated QA is not visual approval",
                    dimensions_mm=[190,8.15*25.4],style="manuscript palette and typography; quantitative grid",
                    caption=caption),prefix.with_suffix(".qa.json"))
    print(f"Exported {'incomplete preview' if incomplete else 'complete figure'}: {prefix.with_suffix('.pdf')}",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-incomplete",action="store_true",help="Export conspicuously labeled previews only")
    args = ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    summary,refs,status = read_data(args.allow_incomplete)
    if summary is None:
        return 2
    render(summary,refs,status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
