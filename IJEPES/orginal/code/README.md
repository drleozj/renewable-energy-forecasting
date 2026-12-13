> This historical guide covers the original five-checkpoint benchmark. For v2.0-revision, use the [nine-checkpoint instructions](../../../README.md).

# Zero-shot time series foundation models for day-ahead energy forecasting

Benchmark pipeline, per-window forecasts, and figure/table generators.

Five zero-shot TSFMs spanning two architectural generations (token-sampling
Chronos-T5; quantile-head Chronos-Bolt and TimesFM 2.5) are evaluated against
five statistical baselines and five locally trained deep-learning models on
six series from three continents, over two full held-out years (731 daily
windows per series) with HLN-corrected Diebold-Mariano inference, plus the
four GEFCom2014 probabilistic tracks.

## Layout

```
experiments/tsfm_benchmark/   # the benchmark
  prepare_elia.py             #   hourly national series (documented aggregation)
  prepare_gefcom.py           #   GEFCom2014 Task-15 rolling protocol
  prepare_crosscontinental.py #   DKASC PV + AEMO Coopers Gap
  prepare_era5_tensor.py      #   11-channel ERA5 grids for local DL
  common.py                   #   windows, metrics, HLN-corrected DM test
  run_chronos_elia.py         #   Chronos-T5 / Chronos-Bolt (CPU-friendly)
  run_timesfm_elia.py         #   TimesFM 2.5 (GPU recommended)
  run_baselines_elia.py       #   persistence / seasonal-naive / climatology / MSTL
  run_gefcom_tsfm.py          #   probabilistic scoring (pinball, 99q + deciles)
  run_crosscontinental_baselines.py
  compute_tso_reference.py    #   Elia TSO day-ahead forecast reference line
  compute_fewshot.py          #   post-hoc correction experiments
  compute_blend.py            #   TSO+TSFM operational blend (rolling weights)
  compute_blend_controls.py   #   blend controls: persistence / MSTL / bias-corr
  compute_equiv_and_week.py   #   equivalence CIs + example-week extraction
  compute_bootstrap_ci.py     #   day-block bootstrap 95% CIs for skill
  run_matched_elia.py         #   issuance-matched rerun (context cut 16:00 UTC D-1)
  train_univar_lstm.py        #   0.1M local LSTM
  train_dl_models.py          #   CNN-LSTM / LSTM-Attn (+oracle-weather variants)
  aggregate_results.py        #   master tables from per-window forecasts
figures/                      # Figure_1..Figure_13 generators (matplotlib)
tables/                       # Table_1..Table_6 generators (booktabs)
data/results_extended/        # archived per-window forecasts and result tables
```

## Data

All datasets are publicly available: [Elia grid data](https://opendata.elia.be/explore/dataset/ods001/),
GEFCom2014 (Hong et al., 2016, supplementary material), [DKASC](https://dkasolarcentre.com.au),
[AEMO NEMWeb](https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/), and ERA5 via the Copernicus CDS.
Every aggregation rule (offshore wind scope, GHI glitch masking, AEMO plant
selection) is implemented in the `prepare_*.py` scripts.

Model checkpoints are the public Hugging Face releases
`amazon/chronos-t5-{small,base}`, `amazon/chronos-bolt-{small,base}`, and
`google/timesfm-2.5-200m-pytorch`, with package versions pinned in
`requirements-lock.txt`.

## Reproducing

1. Download the raw data (paths at the top of each `prepare_*.py`).
2. Run the `prepare_*.py` scripts, then the `run_*.py` runners (all seeded).
3. `aggregate_results.py` rebuilds the master result tables from the archived
   per-window forecasts; `figures/` and `tables/` regenerate every figure and
   table.
4. Extended analyses: `compute_blend.py` and `compute_blend_controls.py`
   (operational blend and its recency/bias controls), `run_matched_elia.py`
   (issuance-matched rerun), `run_gefcom_tsfm.py --num-samples 100|1000`
   (sampling-budget ablation), and `compute_bootstrap_ci.py` (day-block
   bootstrap CIs; output `data/results_extended/bootstrap_ci.csv`).

Requirements: see `requirements.txt` (loose) and `requirements-lock.txt`
(versions used for the published results). Python >= 3.10; torch CPU is
sufficient for everything except TimesFM 2.5 and the DL training.

## License

MIT (see `LICENSE`).
