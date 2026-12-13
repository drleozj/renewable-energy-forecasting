# Zero-shot time series foundation models for day-ahead energy forecasting

The designated release is **v2.0-revision**. The experiment compares nine checkpoints across six deterministic series and four GEFCom2014 tracks. The nominal protocol uses a 168-hour context, a 24-hour horizon and one daily origin. Chronos-T5 and MOIRAI 1.1-R small and base use seeds 42, 1, 2, 3 and 4. Chronos-Bolt small and base, TimesFM 2.5, Chronos-2 and TiRex use one scored run each. Additional runs check repeatability.

## Data and environment

Download the five ZIP assets listed in [assets.json](assets.json) from [the designated release](https://github.com/drleozj/renewable-energy-forecasting/releases/tag/v2.0-revision). Keep them together outside the checkout. Run commands from the repository root in a disposable copy. Analysis mode restores the combined job arrays. Use --restore all to include the individual GPU windows.

    python tools/check_release.py ../assets --restore analysis

Use a clean clone with Git line-ending conversion disabled. Use separate environments as listed in [requirements-lock.txt](requirements-lock.txt) and [requirements-p2-lock.txt](requirements-p2-lock.txt). CPU analysis used Python 3.10.20. The GPU jobs used Python 3.12.3 on an RTX 4080 SUPER. The available lock files record the original environments. Local build paths in historical freeze files are machine-specific. Obtain the checkpoints separately under the licenses of their respective publishers.

The code is licensed under [MIT](LICENSE). External datasets and model weights retain their own terms. Original sources include Elia [load](https://opendata.elia.be/explore/dataset/ods001/), [wind](https://opendata.elia.be/explore/dataset/ods031/) and [solar](https://opendata.elia.be/explore/dataset/ods032/), [DKASC](https://dkasolarcentre.com.au), [AEMO MMSDM](https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/), [ERA5](https://cds.climate.copernicus.eu/) and the GEFCom2014 data accompanying Hong et al. (2016). Raw inputs for new data preparation must be obtained separately. The archived layouts preserve the historical spelling of orginal.

### Verification and storage

Start from the tagged tree with Python 3.10 or newer. For example, set the clone destination to paper1 and place the five files in a sibling assets folder.

    git -c core.autocrlf=false clone --branch v2.0-revision https://github.com/drleozj/renewable-energy-forecasting.git paper1
    cd paper1
    python tools/check_release.py ../assets --restore analysis

All array files are read from disk after verification. The analysis restore includes 26 GPU input jobs, 312 prediction artifacts, original quantiles, calibration arrays and the matched resampling draws. The full restore adds 53,472 per-window files. Protocols omit private machine identifiers and working paths. The public receipts and sample-audit records link to these sanitized metadata files. The original metadata hashes are retained in provenance/original_metadata_sha256.json. Forecast arrays, scientific values and seed labels are unchanged. The frozen NPZ files retain the SHA-256 of the original protocol. The analysis loader checks both hashes against the pinned [protocol digest pairs](provenance/protocol_digests.json) and verifies each original artifact digest. New runs use a separate output directory and their own protocol hashes. Historical source fields describe the original analysis layout. Paths to author-side audit notes are provenance labels. Use the accompanying corpus table for the disclosure evidence.

## Results and recalculation

The six-family audit in revision/results/ER2/tables/corpus_audit.csv lists disclosure and overlap evidence for the nine checkpoints, with line references to the supplementary source. Missing public disclosures leave exposure uncertain. The hashes for the external figure QA utilities are listed in [the dependency record](provenance/external_figure_qa.json).

- IJEPES/orginal/code/data/results_extended contains original forecast CSVs and aggregate ERA5 results. ERA5 has summaries for four network configurations. It has no archived per-window network outputs.
- revision/results/point_predictions and revision/results/gefcom_quantiles cover the original sampling runs and deciles. In revision/results/p2/full/gpu/predictions each new job has an artifact with targets and forecasts. Archive restore in full mode includes window files.
- revision/results/e4 contains five-seed learning curves and forecast paths. revision/results/ER1/inputs contains aligned targets and errors. The ER1 calibration directory contains regenerated TimesFM deciles. The primary scores retain the original zone summaries. The new nine-model seven-day intervals use the regenerated deciles.
- revision/results/ER2/supplement/supplement_data contains indexed numerical results. The earlier ER1 files serve as inputs. The seed-level tables use the recorded output paths. For TimesFM, the 15 original scores select rows from master_probabilistic.csv using the src field. Table scripts are in IJEPES/orginal/code/tables and IJEPES/orginal/code/experiments/tsfm_benchmark/revision. Source files that depend on author-side archives or historical absolute data locations require those inputs separately.

After analysis restore, regenerate the paired seven-day intervals and history-active solar PIT. Regenerate the graphical abstract from the supplied data.

    python IJEPES/orginal/code/experiments/tsfm_benchmark/revision/er2/probability.py
    python revision/graphical_abstract/make_graphical_abstract_v2.py --data-dir revision/results/ER2/supplement/supplement_data --out-dir artwork

Figure scripts use Matplotlib and the external nature-figure validation utilities at ~/.codex/skills/nature-figure/scripts. The original author QA utilities are separate. Run er1 for the base series then er2 for the updated assets. Use the QA tools identified in the dependency record above. They are required for the authors’ validation workflow and must be installed separately. The working file numbers for final figures 11 through 15 are 14, 11, 12, 15 and 13.

    python IJEPES/orginal/code/figures/revision/er1/render.py
    python IJEPES/orginal/code/figures/revision/er2/render.py

## New model runs

Use a fresh output tree and separately cached, pinned models. The following Bash commands refer to the authors' experiment layout. Preserve all forecast inputs, use the per-model environments and keep existing results separate. For a new run, start in a second checkout with the analysis inputs restored. Save the existing output folders separately before writing new results. The inference guard records the environment on first execution. The archived CPU estimate selects the full task list. The raw data preparation scripts contain original local input roots. Adapt those to the source data location. Only the archived outputs are needed to recheck the reported time-block and PIT calculations.

~~~bash
BENCH=IJEPES/orginal/code/experiments/tsfm_benchmark
CPU=/path/to/energy-data/bin/python
TF=/path/to/timesfm/bin/python
for yr in 2024 2025; do
  for m in chronos-small chronos-base bolt-small bolt-base; do
    "$CPU" -B "$BENCH/run_chronos_elia.py" --model "$m" --tasks solar wind wind_total load aemo_wind --year "$yr"
  done
  "$TF" -B "$BENCH/run_timesfm_elia.py" --tasks solar wind wind_total load aemo_wind --year "$yr" --variants raw
done
for m in chronos-small chronos-base bolt-small bolt-base; do
  "$CPU" -B "$BENCH/run_chronos_elia.py" --model "$m" --tasks dkasc_solar --year 2025
done
"$TF" -B "$BENCH/run_timesfm_elia.py" --tasks dkasc_solar --year 2025 --variants raw
"$CPU" -B "$BENCH/revision/t01_inference.py" queue
"$TF" -B "$BENCH/run_gefcom_tsfm.py" --model timesfm25 --tracks wind solar load price
"$CPU" -B "$BENCH/revision/e4_learning_curve.py" --seeds 42 1 2 3 4
~~~

For regenerated TimesFM quantiles, run the following from a fresh output folder containing a copy of contexts.npy from revision/results/ER1/calibration with the model revision in receipt.json cached locally. Set REV to the absolute revision script folder, before changing directories.

    REV="$PWD/IJEPES/orginal/code/experiments/tsfm_benchmark/revision"
    mkdir -p rerun-calibration
    cp revision/results/ER1/calibration/contexts.npy rerun-calibration/
    (cd rerun-calibration && "$TF" -B "$REV/er1/gpu_worker.py")

## Chronos-2, TiRex and MOIRAI 1.1-R

On Linux, first restore the analysis inputs as shown above. The supplied CPU reference covers the original 30-window check. After reviewing the four upstream licenses, obtain the pinned checkpoint files with huggingface_hub. The helper verifies each file against its SHA-256 digest. To check previously downloaded files offline, omit --download.

    python tools/prepare_checkpoints.py --download

Use the separate GPU interpreters and an unused output subdirectory. The GPU supervisor runs the 30-window check before full inference. Use --dry-run on the supervisor command to inspect the four-model, 12-configuration plan without allocating a GPU.

```bash
REV=IJEPES/orginal/code/experiments/tsfm_benchmark/revision/p2
C2=/path/to/chronos/bin/python
MO=/path/to/moirai_tirex/bin/python
OUT=revision/results/p2/full/gpu_reproduction
"$C2" -B "$REV/gpu_supervisor.py" --chronos2-python "$C2" --tirex-python "$MO" --moirai-python "$MO" --output-root "$OUT" --stage check
"$C2" -B "$REV/gpu_supervisor.py" --chronos2-python "$C2" --tirex-python "$MO" --moirai-python "$MO" --output-root "$OUT" --stage timing
"$MO" -B "$REV/validate_gpu_rng.py" --model moirai-small --worker-python "$MO" --output-root "$OUT"
"$MO" -B "$REV/validate_gpu_rng.py" --model moirai-base --worker-python "$MO" --output-root "$OUT"
"$C2" -B "$REV/gpu_supervisor.py" --chronos2-python "$C2" --tirex-python "$MO" --moirai-python "$MO" --output-root "$OUT" --stage full
```
