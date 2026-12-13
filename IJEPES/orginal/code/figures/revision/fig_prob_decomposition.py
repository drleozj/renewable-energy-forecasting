"""T01 E2b: paired coverage and sharpness diagnostics for wind and solar.

Figure contract: show where interval calibration and width differ for the tested
models, without making a causal forecast-mechanism claim. The 2x2 quantitative
grid pairs coverage (top) with width (bottom), and wind with the solar boundary
case. Original figure typography/palette are inherited; statistical logic is new.

All plotted intervals use explicitly labeled monotone rearrangement of the same
nine quantiles, for diagnosis only. Raw scores/inversions remain in source CSV.
Means and sample SD are across complete T5 seeds after equal-weight zone means.
Bolt has a single deterministic run, hence no invented seed uncertainty.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
ROOT = CODE.parents[2]
RESULTS = ROOT / "revision" / "results"
OUTPUT = RESULTS / "figures"
SKILL = Path(os.environ.get("NATURE_FIGURE_SKILL", str(Path.home() / ".codex/skills/nature-figure")))
sys.path.insert(0, str(HERE.parent))
from figstyle import C, W_FULL, apply_style
sys.path.insert(0, str(SKILL / "scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

MODELS = ("chronos-small", "chronos-base", "bolt-small", "bolt-base")
DISPLAY = {"chronos-small": "Chronos-T5 small", "chronos-base": "Chronos-T5 base",
           "bolt-small": "Chronos-Bolt small", "bolt-base": "Chronos-Bolt base"}
MARKERS = {"chronos-small": "o", "chronos-base": "s", "bolt-small": "^", "bolt-base": "D"}
TRACKS = ("wind", "solar")


def bool_column(series):
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().eq("true")


def run_audit(script, arguments, log):
    result = subprocess.run([sys.executable, "-B", str(SKILL / "scripts" / script), *map(str, arguments)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Figure QA blocked: {script}; see {log.name}")
    return result.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="Render real completed seed-track data with an INCOMPLETE preview label")
    args = ap.parse_args()
    summary_path = RESULTS / "gefcom_prob_decomposition_summary.csv"
    if not summary_path.exists():
        print("No decomposition summary yet; run e2b_decomposition.py first. No figure generated.")
        return
    summary = pd.read_csv(summary_path)
    subset = summary[summary.model.isin(MODELS) & summary.track.isin(TRACKS)].copy()
    subset["quantiles_available"] = bool_column(subset.quantiles_available)
    subset["all_seeds_complete"] = bool_column(subset.all_seeds_complete)
    available = subset[(subset.n_seeds > 0) & subset.quantiles_available]
    complete = len(subset) == 8 and bool(subset.all_seeds_complete.all()) and bool(subset.quantiles_available.all())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    readiness = dict(all_requested_model_tracks_complete=complete,
                     expected_model_tracks=8, available_model_tracks=len(available),
                     seed_counts=available[["model", "track", "n_seeds", "n_expected_seeds"]].to_dict("records"),
                     status="ready" if complete else "waiting_for_complete_T5_seeds_and_Bolt_tracks")
    (OUTPUT / "gefcom_prob_decomposition_readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")
    if not complete and not args.allow_incomplete:
        print("E2b figure pending: T5 requires five complete seeds per wind/solar track; no incomplete formal figure generated.")
        return
    if available.empty or any(not (available.track == t).any() for t in TRACKS):
        print("No complete real seed-track data for both wind and solar; no preview generated.")
        return
    stem = "gefcom_prob_decomposition" + ("" if complete else "_INCOMPLETE")
    prefix = OUTPUT / stem
    run_audit("validate_figure.py", [Path(__file__), "--json"], prefix.with_suffix(".source-audit.json"))
    apply_style(7.5)
    # Explicit settings preserve editable text and final-size readability.
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 7.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7})
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 5.25),
                             gridspec_kw={"left": .10, "right": .97, "top": .80,
                                          "bottom": .17, "hspace": .60, "wspace": .28})
    present_models = [m for m in MODELS if (available.model == m).any()]
    offset = dict(zip(MODELS, np.linspace(-.12, .12, len(MODELS))))
    xbase = np.arange(2, dtype=float)
    coverage_values = (50, 80)
    source_rows, panel_qa = [], []
    for col, track in enumerate(TRACKS):
        upper, lower = axes[:, col]
        upper.plot(xbase, [.5, .8], color="#666666", linewidth=.8, linestyle="--", zorder=1)
        width_upper = 0.0
        for model in present_models:
            selected = available[(available.track == track) & (available.model == model)]
            if selected.empty:
                continue
            if len(selected) != 1:
                raise ValueError(f"Duplicate model/track summary: {model}/{track}")
            row = selected.iloc[0]
            for ax, metric in ((upper, "coverage"), (lower, "width")):
                y = np.array([row[f"{metric}{c}_rearranged_mean"] for c in coverage_values], dtype=float)
                sd = np.array([row[f"{metric}{c}_rearranged_sd"] for c in coverage_values], dtype=float)
                if not np.isfinite(y).all():
                    raise ValueError(f"Missing quantitative value for {model}/{track}")
                stochastic_with_sd = model.startswith("chronos") and int(row.n_seeds) > 1
                if stochastic_with_sd and not np.isfinite(sd).all():
                    raise ValueError("Missing seed SD")
                ax.errorbar(xbase + offset[model], y, yerr=sd if stochastic_with_sd else None,
                            color=C[model], marker=MARKERS[model], markersize=4.2,
                            linewidth=1.15, elinewidth=.9, capsize=2, capthick=.8, zorder=3)
                for i, c in enumerate(coverage_values):
                    source_rows.append(dict(model=model, track=track, metric=metric, nominal_coverage=c / 100,
                                            mean=y[i], seed_sd=sd[i] if stochastic_with_sd else np.nan,
                                            n_seeds=int(row.n_seeds), expected_seeds=int(row.n_expected_seeds),
                                            diagnostic="monotone_rearrangement_of_nine_deciles",
                                            horizontal_display_offset=float(offset[model]),
                                            x_axis_semantics="categorical nominal coverage; offset is display only",
                                            aggregation="equal_zone_mean_then_seed_mean_sample_SD"))
                if metric == "width":
                    width_upper = max(width_upper, float(np.max(y + (sd if stochastic_with_sd else 0))))
        upper.set_title(f"{track.capitalize()} — interval coverage", fontsize=8, pad=8)
        lower.set_title(f"{track.capitalize()} — interval width", fontsize=8, pad=8)
        upper.set_ylim(0, 1.04)
        upper.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        lower.set_ylim(0, max(width_upper * 1.18, .01))
        for ax in (upper, lower):
            ax.set_xlim(-.27, 1.27)
            ax.set_xticks(xbase, ["50%", "80%"])
            ax.set_xlabel("Nominal interval coverage", labelpad=4)
            ax.grid(axis="y", color="#DCDCDC", linewidth=.45, alpha=.8, zorder=0)
        upper.set_ylabel("Empirical coverage")
        lower.set_ylabel("Mean width (normalized power)")
    for index, ax in enumerate(axes.flat):
        letter = "abcd"[index]
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-28, 9),
                    textcoords="offset points", ha="left", va="bottom", fontsize=9,
                    fontweight="bold", annotation_clip=False)
        panel_qa.append(dict(panel=letter, role="coverage" if index < 2 else "sharpness",
                             track=TRACKS[index % 2], replicate="T5 seeds after zone aggregation; Bolt single run",
                             uncertainty="sample seed SD; none for deterministic Bolt",
                             horizontal_offset="categorical display only; nominal coverage remains 50% or 80%",
                             diagnostic="monotone rearrangement, not original emitted quantiles"))
    handles = [Line2D([0], [0], color=C[m], marker=MARKERS[m], linewidth=1.2, markersize=4,
                      label=DISPLAY[m]) for m in present_models]
    handles.append(Line2D([0], [0], color="#666666", linewidth=.8, linestyle="--", label="Nominal coverage"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.535, .927), ncol=3,
               frameon=False, columnspacing=1.5, handlelength=2)
    title = "GEFCom2014 interval diagnostics"
    if not complete:
        title += " — INCOMPLETE PREVIEW"
    fig.suptitle(title, fontsize=9, y=.98)
    fig.text(.5, .075, "Monotone rearrangement (diagnostic only); all hours, including fixed solar nights.",
             ha="center", fontsize=7)
    if complete:
        note = ("T5: five-seed mean ± 1 SD. Bolt: one deterministic run. Zones are averaged within each seed. "
                "Symbols are offset horizontally.")
    else:
        counts = "; ".join(f"{DISPLAY[m]}: " + "/".join(str(int(available[(available.model == m) & (available.track == t)].n_seeds.iloc[0]))
                             if not available[(available.model == m) & (available.track == t)].empty else "0" for t in TRACKS)
                             for m in present_models)
        note = "Available seeds (wind/solar): " + counts
    fig.text(.5, .035, note, ha="center", fontsize=6.5)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=prefix.with_suffix(".alignment.json"),
                                       overlay_svg=prefix.with_suffix(".alignment.svg"),
                                       tolerance_pt=1.5, gutter_tolerance_pt=1.5,
                                       require_panel_labels=True, strict=True)
    # Fixed canvas dimensions keep physical sizing predictable; no tight cropping.
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".png"), dpi=600)
    plt.close(fig)
    pd.DataFrame(source_rows).to_csv(prefix.with_suffix(".source-data.csv"), index=False)
    text_result = run_audit("audit_pdf_text.py", [prefix.with_suffix(".pdf"), "--min-pt", "5", "--json"],
                            prefix.with_suffix(".text-audit.json"))
    run_audit("audit_figure_collisions.py", [prefix.with_suffix(".pdf"), "--json-out",
                                           prefix.with_suffix(".collision-audit.json"), "--overlay-pdf",
                                           prefix.with_suffix(".collision-audit.pdf")],
              prefix.with_suffix(".collision-audit.log"))
    (prefix.with_suffix(".qa.json")).write_text(json.dumps({"panels": panel_qa,
        "complete": complete, "source_summary": summary_path.name,
        "automatic_alignment_text_collision_audits": "passed_exit0",
        "human_or_agent_visual_review": "required_after_this_render",
        "excluded_plot_tracks": "load and price remain in source tables; figure scope is wind/solar",
        "excluded_models": "TimesFM has no archived quantiles; no invented interval metrics",
        "source_count": len(source_rows)}, indent=2), encoding="utf-8")
    print(f"Rendered {stem}.pdf/png/svg with automatic QA; visual inspection still required.")


if __name__ == "__main__":
    main()
