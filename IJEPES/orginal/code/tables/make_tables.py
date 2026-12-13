"""Generate the six manuscript tables (booktabs .tex) from the master result files.

Outputs to IJEPES/manuscript/tables/Table_{1..6}.tex, plus a preview .txt per
table for quick human inspection.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "data" / "results_extended"
OUT = REPO.parent / "manuscript" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

DET = pd.read_csv(RESULTS / "master_deterministic.csv")
PROB = pd.read_csv(RESULTS / "master_probabilistic.csv")

MODELS_MAIN = [
    ("persistence", "Persistence 24\\,h"),
    ("seasonal-naive-168h", "Seasonal-naive 168\\,h"),
    ("climatology", "Climatology"),
    ("mstl-autoarima", "MSTL+AutoARIMA"),
    ("chronos-small", "Chronos-small (20M)"),
    ("chronos-base", "Chronos-base (200M)"),
    ("bolt-small", "Chronos-Bolt-small (48M)"),
    ("bolt-base", "Chronos-Bolt-base (205M)"),
    ("timesfm25", "TimesFM~2.5 (200M)"),
    ("univarlstm", "UnivarLSTM (0.1M)"),
    ("cnn_lstm", "CNN-LSTM"),
    ("lstm_attn", "LSTM-Attn"),
    ("cnn_lstm_oracle", "CNN-LSTM (oracle wx)"),
    ("lstm_attn_oracle", "LSTM-Attn (oracle wx)"),
]
GROUP_BREAKS = {"chronos-small", "univarlstm"}   # \midrule before these rows


def det_cell(model, task, year, best_rmse):
    r = DET[(DET["model"] == model) & (DET["task"] == task)
            & (DET["year"] == year) & (DET["variant"] == "raw")
            & (DET["ctx"] == 168)]
    if not len(r):
        return "--"
    rmse, skill, p = r.iloc[0][["rmse", "skill", "dm_p"]]
    dag = "$^{\\dagger}$" if (p < 0.05 and skill > 0.005
                             and model != "persistence") else ""
    txt = f"{rmse:.0f} ({skill:+.2f}){dag}"
    if abs(rmse - best_rmse) < 0.5:
        txt = f"\\textbf{{{txt}}}"
    return txt


def write(name: str, tex: str, preview: str) -> None:
    (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")
    (OUT / f"{name}_preview.txt").write_text(preview, encoding="utf-8")
    print(f"wrote {name}")


def table1() -> None:
    tex = r"""\begin{table*}[!t]
\centering
\caption{Datasets and series used in the benchmark. All series are resampled to
hourly resolution; aggregation rules are documented in the released code.}
\label{tab:datasets}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllll@{}}
\toprule
Dataset & Region & Series & Native res. & Evaluation role \\
\midrule
Elia & Belgium (EU) & solar; wind offshore; & 15\,min & primary: train 2020--22, \\
     &              & wind total; load      &         & val 2023, test 2024+2025 \\
GEFCom2014 & US/EU/AU & wind (10 zones); solar & hourly & probabilistic day-ahead, \\
           &          & (3 plants); load; price &       & Task-15 rolling windows \\
DKASC & Australia & site PV total & 5\,min & zero-shot transfer, \\
      & (desert)  & (+ GHI for physics) &     & test 2025 \\
AEMO & Australia & Coopers Gap wind & 5\,min & zero-shot transfer, \\
     &           & farm ($\sim$450\,MW) &    & test 2024+2025 \\
ERA5 & Belgium & 11-channel $9{\times}16$ & hourly & covariates for local \\
     &         & reanalysis grids &          & deep-learning models \\
\bottomrule
\end{tabular*}
\end{table*}
"""
    write("Table_1", tex, "static dataset table")


def table2() -> None:
    rows = [
        ("Persistence / seasonal-naive / climatology", "statistical", "--", "reference forecasts", "no", "$<$0.001"),
        ("MSTL+AutoARIMA", "statistical", "--", "seasonal decomp.\\ + ARIMA, weekly refit", "no", "$\\sim$0.5"),
        ("Physics GHI-slope", "statistical", "--", "$P=\\alpha\\,\\mathrm{GHI}$, robust fit", "no", "$<$0.001"),
        ("Chronos-T5 small/base", "TSFM (sampling)", "20M/200M", "token quantization, AR sampling", "500-sample empirical", "0.5 / 1.3"),
        ("Chronos-Bolt small/base", "TSFM (quantile)", "48M/205M", "patching, direct multi-quantile", "native deciles", "0.05"),
        ("TimesFM~2.5", "TSFM (quantile)", "200M", "decoder-only patching, quantile head", "native deciles", "0.003$^{*}$"),
        ("UnivarLSTM", "local DL", "0.1M", "2-layer LSTM, 168\\,h history", "no", "$<$0.001"),
        ("CNN-LSTM / LSTM-Attn ($\\pm$oracle)", "local DL", "2.2--2.8M", "ERA5 grid encoder, recurrence", "no", "0.002$^{*}$"),
    ]
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    tex = (r"""\begin{table*}[!t]
\centering
\caption{Model families. Inference time is seconds per daily forecast window
(CPU unless marked $^{*}$GPU). Zero-shot TSFMs receive no target-domain training
data; local models are trained on Elia 2020--2022.}
\label{tab:models}
\scriptsize
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llllll}
\toprule
Model & Family & Params & Forecast mechanism & Probabilistic & s/window \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}}
\end{table*}
""")
    write("Table_2", tex, "static model table")


def table3() -> None:
    tasks = [("solar", "Solar"), ("wind", "Wind offshore"),
             ("wind_total", "Wind total"), ("load", "Load")]
    years = (2024, 2025)
    best = {}
    for t, _ in tasks:
        for y in years:
            sub = DET[(DET["task"] == t) & (DET["year"] == y)
                      & (DET["variant"] == "raw") & (DET["ctx"] == 168)
                      & (DET["model"].isin([m for m, _ in MODELS_MAIN]))]
            best[(t, y)] = sub["rmse"].min()

    tso = pd.read_csv(RESULTS / "summary_tso_reference.csv")

    def tso_cell(task, year):
        r = tso[tso["tag"] == f"tso-da6pm_{task}_{year}"]
        if not len(r):
            return "--"
        return f"{r['rmse'].iloc[0]:.0f} ({r['skill'].iloc[0]:+.2f})"

    lines, prev = [], []
    for key, label in MODELS_MAIN:
        if key in GROUP_BREAKS:
            lines.append("\\midrule")
        cells = [det_cell(key, t, y, best[(t, y)]) for t, _ in tasks for y in years]
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
        prev.append(f"{key:22s} " + " | ".join(c.replace('\\textbf{', '*').replace('}', '').replace('$^{\\dagger}$', '+') for c in cells))
        if key == "persistence":
            tcells = [tso_cell(t, y) for t, _ in tasks for y in years]
            lines.append("TSO day-ahead 18:00$^{\\ddagger}$ & "
                         + " & ".join(tcells) + " \\\\")
            prev.append("tso-da6pm             " + " | ".join(tcells))

    tex = (r"""\begin{table*}[!t]
\centering
\caption{Elia benchmark: day-ahead RMSE in MW (skill vs.\ 24-h persistence in
parentheses) over the full held-out years 2024 ($n{=}366$ days) and 2025
($n{=}364$). $^{\dagger}$~significantly better than persistence
(Diebold--Mariano, HLN-corrected, $p<0.05$); bold: best RMSE per column.
$^{\ddagger}$~the transmission operator's NWP-based forecast issued 18:00 on
D$-$1 (6--30\,h lead vs.\ 0--24\,h for all benchmark models); shown as an
operational reference and excluded from best-model bolding.}
\label{tab:elia}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{2}{c}{Solar} & \multicolumn{2}{c}{Wind offshore}
 & \multicolumn{2}{c}{Wind total} & \multicolumn{2}{c}{Load} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Model & 2024 & 2025 & 2024 & 2025 & 2024 & 2025 & 2024 & 2025 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")
    write("Table_3", tex, "\n".join(prev))


def table4() -> None:
    models = [("gefcom_chronos-small", "Chronos-small (sampling)"),
              ("gefcom_chronos-base", "Chronos-base (sampling)"),
              ("gefcom_bolt-small", "Chronos-Bolt-small (quantile)"),
              ("gefcom_timesfm25", "TimesFM~2.5 (quantile)")]
    tracks = [("wind", "Wind (10 z.)"), ("solar", "Solar (3 pl.)"),
              ("load", "Load"), ("price", "Price")]
    lines, prev = [], []
    base = {t: PROB[PROB["track"] == t]["pinball_dec_baseline"].mean()
            for t, _ in tracks}
    lines.append("Climatological quantiles (baseline) & " + " & ".join(
        f"{base[t]:.3f} (0.00)" for t, _ in tracks) + " & -- \\\\")
    lines.append("\\midrule")
    for src, label in models:
        sub = PROB[PROB["src"] == src]
        cells, skills = [], []
        for t, _ in tracks:
            g = sub[sub["track"] == t]
            pb, sk = g["pinball_dec"].mean(), g["pinball_skill"].mean()
            skills.append(sk)
            mark = f"{pb:.3f} ({sk:+.2f})"
            if sk > 0:
                mark = f"\\textbf{{{mark}}}"
            cells.append(mark)
        mean_s = np.mean(skills)
        lines.append(label + " & " + " & ".join(cells)
                     + f" & {mean_s:+.2f} \\\\")
        prev.append(f"{label:32s} " + " ".join(f"{s:+.2f}" for s in skills)
                    + f"  mean {mean_s:+.2f}")

    tex = (r"""\begin{table*}[!t]
\centering
\caption{GEFCom2014 probabilistic benchmark: pinball loss at deciles, zone-mean
per track (pinball skill vs.\ trailing-30-day climatological quantiles in
parentheses; bold: positive skill). Sampling-generation models emit 99 empirical
quantiles from 500 samples; quantile-generation models emit native deciles.}
\label{tab:gefcom}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}
\toprule
Model & Wind (10 z.) & Solar (3 pl.) & Load & Price & Mean skill \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
""")
    write("Table_4", tex, "\n".join(prev))


def table5() -> None:
    combos = [("dkasc_solar", 2025, "DKASC solar 2025 (kW)"),
              ("aemo_wind", 2024, "AEMO wind 2024 (MW)"),
              ("aemo_wind", 2025, "AEMO wind 2025 (MW)")]
    models = [("persistence", "Persistence 24\\,h"),
              ("climatology", "Climatology"),
              ("physics-ghi", "Physics GHI-slope"),
              ("chronos-small", "Chronos-small"),
              ("chronos-base", "Chronos-base"),
              ("bolt-small", "Chronos-Bolt-small"),
              ("bolt-base", "Chronos-Bolt-base"),
              ("timesfm25", "TimesFM~2.5")]
    best = {}
    for t, y, _ in combos:
        sub = DET[(DET["task"] == t) & (DET["year"] == y)
                  & (DET["variant"] == "raw") & (DET["ctx"] == 168)]
        best[(t, y)] = sub["rmse"].min()
    lines, prev = [], []
    for key, label in models:
        if key == "chronos-small":
            lines.append("\\midrule")
        cells = [det_cell(key, t, y, best[(t, y)]) for t, y, _ in combos]
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
        prev.append(f"{key:16s} " + " | ".join(cells))
    tex = (r"""\begin{table}[!t]
\centering
\caption{Cross-continental zero-shot transfer to Australia: RMSE (skill vs.\
24-h persistence) over full held-out years (DKASC 2025: $n{=}365$ days;
AEMO 2024/2025: $n{=}366$/$365$). No model receives any target-domain
training data; $^{\dagger}$DM $p<0.05$; bold: best per column.}
\label{tab:xcont}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}
\toprule
Model & DKASC solar & AEMO wind & AEMO wind \\
      & 2025 (kW)   & 2024 (MW) & 2025 (MW) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table}
""")
    write("Table_5", tex, "\n".join(prev))


def table6() -> None:
    fs = pd.read_csv(RESULTS / "summary_fewshot_2024.csv")
    models = [("chronos-small", "Chronos-small"), ("bolt-small", "Chronos-Bolt-small"),
              ("timesfm25", "TimesFM~2.5")]
    tasks = [("solar", "Solar"), ("wind", "Wind"), ("load", "Load")]
    lines, prev = [], []
    for mk, ml in models:
        for tk, tl in tasks:
            g = fs[(fs["model"] == mk) & (fs["task"] == tk)].sort_values("K")
            cells = []
            for _, r in g.iterrows():
                v = r["improvement_pct"]
                s = f"{v:+.1f}"
                if v < 0:
                    s = f"\\textcolor{{gray}}{{{s}}}"
                cells.append(s)
            lines.append(f"{ml} & {tl} & " + " & ".join(cells) + " \\\\")
            prev.append(f"{mk:14s} {tk:6s} " + " ".join(
                f"{r['improvement_pct']:+6.1f}" for _, r in g.iterrows()))
        if mk != models[-1][0]:
            lines.append("\\addlinespace")
    tex = (r"""\begin{table}[!t]
\centering
\caption{Few-shot post-hoc corrections (best of bias/scale/persistence-ensemble,
selected on the trailing $K$-day window): RMSE change vs.\ zero-shot on Elia
2024, in percent (positive = improvement; gray = degradation).}
\label{tab:fewshot}
\small
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
Model & Task & $K{=}1$ & $K{=}3$ & $K{=}7$ & $K{=}30$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table}
""")
    write("Table_6", tex, "\n".join(prev))


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
