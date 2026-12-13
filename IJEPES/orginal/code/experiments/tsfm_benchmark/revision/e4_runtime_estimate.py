"""Read-only timing update from actual E4 epochs; does not change running jobs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
OUT = ROOT/"revision/results/e4"


def main():
    counts = pd.read_csv(OUT/"pilot_sample_counts.csv")
    observations = []
    for path in sorted(OUT.glob("*/epochs.csv")):
        stem = path.parent.name
        task,length,seedtag = stem.rsplit("_",2)
        epochs = pd.read_csv(path)
        warm = epochs[epochs.epoch >= 3]
        if len(warm) < 3:
            continue
        n_batch = int(counts[(counts.series==task)&(counts.train_len==length)].batches.iloc[0])
        observations.append(dict(job=stem,observed_epochs=len(epochs),warm_epochs=len(warm),
                                 median_warm_epoch_seconds=float(warm.epoch_seconds.median()),
                                 mean_warm_epoch_seconds=float(warm.epoch_seconds.mean()),
                                 training_batches_per_epoch=n_batch,
                                 median_seconds_per_training_batch_including_validation=float(warm.epoch_seconds.median()/n_batch)))
    if not observations:
        raise SystemExit("No run yet has at least three warm epochs")
    weighted_seconds_per_batch = sum(x["median_warm_epoch_seconds"]*x["warm_epochs"] for x in observations)/sum(x["training_batches_per_epoch"]*x["warm_epochs"] for x in observations)
    total_batches_per_all_jobs_epoch = int(counts.batches.sum()*5)
    result = dict(basis="observed formal training epochs (first two excluded), not pilot batch times",
                  observations=observations,weighted_seconds_per_batch_including_validation=weighted_seconds_per_batch,
                  total_planned_jobs=100,total_training_batches_per_all_jobs_epoch=total_batches_per_all_jobs_epoch,
                  scenario_20_epochs_all_jobs_hours=weighted_seconds_per_batch*total_batches_per_all_jobs_epoch*20/3600,
                  scenario_60_epochs_all_jobs_hours=weighted_seconds_per_batch*total_batches_per_all_jobs_epoch*60/3600,
                  caveat="Linear batch-count extrapolation of the observed completed epochs. Training length, CPU contention, memory pressure, and early stopping can change throughput and actual epoch counts; not a completion promise.")
    path = OUT/"actual_epoch_runtime_estimate.json"
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result,indent=2),encoding="utf-8")
    tmp.replace(path)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
