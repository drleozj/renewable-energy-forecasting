"""T15 Figure 1: nine-checkpoint adaptation of the original three-tier overview.

Contract: scope and protocols, not independence or causal effects.
G1 D1/D3/D6/D7/D9/D12; single schematic canvas, panel alignment N/A.
Vector geometry and editable text; no synthetic data are plotted.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from figstyle import C, W_FULL, apply_style, save


def card(ax, x, y, w, h, title, lines, accent, line_fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle='round,pad=0.003,rounding_size=0.012',
        edgecolor='#D5D5D5', facecolor='#FAFBFC', lw=.7))
    ax.add_patch(Rectangle((x, y+.012), .006, h-.024,
                           facecolor=accent, edgecolor='none'))
    ax.text(x+.018, y+h-.026, title, va='top', fontsize=8.0,
            fontweight='bold', color=accent)
    for i, line in enumerate(lines):
        ax.text(x+.018, y+h-.068-i*.030, line, va='top', fontsize=line_fs,
                color='#303840')


def main():
    apply_style(7.5)
    fig, ax = plt.subplots(figsize=(W_FULL, 150/25.4))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0,1), ylim=(0,1)); ax.axis('off')
    ax.text(.03, .965, 'DATA  |  5 sources · 6 deterministic series + 4 GEFCom tracks',
            fontsize=9, fontweight='bold', color='#263747', va='top')
    card(ax,.03,.705,.30,.215,'Elia · Belgium',[
        'Solar, load, offshore wind, total wind',
        'Hourly series; held-out 2024–2025',
        '730 test days per series (366 + 364)',
        'Local training to 2022, validation in 2023'], C['chronos-base'], line_fs=7.0)
    card(ax,.35,.705,.30,.215,'AEMO + DKASC · Australia',[
        'AEMO: Coopers Gap wind, 2024–2025',
        '731 test days (366 + 365)',
        'DKASC: Alice Springs solar, 2025 only',
        '365 test days; data-scarce transfer'], C['timesfm25'], line_fs=7.0)
    card(ax,.67,.705,.30,.215,'GEFCom2014 + ERA5',[
        'Multi-region GEFCom: wind (10 zones),',
        'solar (3 plants), load and price',
        '440 zone-days across four tracks',
        'ERA5: weather inputs for local models'], C['bolt-base'], line_fs=7.0)
    ax.text(.03,.657,'MODELS  |  19 configurations in three classes', fontsize=9,
            fontweight='bold', color='#263747', va='top')
    card(ax,.03,.390,.30,.215,'Baselines (5)',[
        '24-h persistence; seasonal-naive 168 h',
        'Climatology; MSTL+AutoARIMA',
        'Physics (GHI slope; solar transfer)',
        'Operational forecasts as extra references'], '#666666', line_fs=7.0)
    card(ax,.35,.390,.30,.215,'Zero-shot TSFMs (9)',[
        'Chronos-T5 small/base; Bolt small/base',
        'Chronos-2; TimesFM 2.5; TiRex',
        'MOIRAI 1.1-R small/base',
        '4 families; 3 output mechanisms',
        '5 seeds for T5 and MOIRAI'], C['chronos-base'], line_fs=7.0)
    card(ax,.67,.390,.30,.215,'Local deep learning (5)',[
        'UnivarLSTM (0.2M): target history',
        'CNN-LSTM and LSTM-Attn',
        'Weather-covariate model variants',
        'Includes two oracle-weather variants'], C['univarlstm'], line_fs=7.0)
    ax.text(.03,.342,'EVALUATION  |  Matched windows and complementary protocols',
            fontsize=9, fontweight='bold', color='#263747', va='top')
    card(ax,.03,.074,.46,.215,'Deterministic protocol',[
        'TSFMs use 168 h to predict 24 h from 00:00 UTC',
        'RMSE, MAE and skill relative to 24-h persistence',
        'Diebold–Mariano tests with HLN correction',
        'Learning curves; post-release sensitivity; seed stability'], '#394858', line_fs=7.0)
    card(ax,.51,.074,.46,.215,'Probabilistic protocol + output mechanisms',[
        'Pinball skill at nine common deciles across GEFCom tracks',
        'T5 / MOIRAI: five-seed mean ± sample SD',
        'Coverage, width and approximate PIT diagnostics',
        'Diagnostic scope by checkpoint in Table S1'], '#394858', line_fs=7.0)
    ax.text(.5,.025,'Pretraining exposure and analysis coverage are documented in Section S1.',
            fontsize=7, ha='center', color='#616A73')
    save(fig,'Figure_1')


if __name__ == '__main__':
    main()
