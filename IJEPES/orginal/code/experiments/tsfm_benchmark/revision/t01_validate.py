"""Meaningful T01 checks: inference RNG resumption and immutable input inventory."""
import gc
import hashlib
import importlib.metadata
import json
from t01_support import *


def main():
    seed_all(7)
    pipe=load_pipe("chronos-small")
    wins=list(daily_windows(load_series("wind"),2024))[:2]
    first=predict_median(pipe,"chronos-small",wins[0][1])
    state=torch.get_rng_state().clone()
    expected=predict_median(pipe,"chronos-small",wins[1][1])
    del pipe
    gc.collect()
    seed_all(7)
    pipe=load_pipe("chronos-small")
    torch.set_rng_state(state)
    resumed=predict_median(pipe,"chronos-small",wins[1][1])
    assert np.array_equal(expected,resumed), "Resumed RNG prediction differs"
    del pipe
    gc.collect()
    baseline=[]
    for track,zones in ZONES.items():
        for zone in zones:
            wins=list(gef_windows(track,zone))
            assert all(np.isfinite(w[-1]).all() for w in wins)
            baseline.append(dict(track=track,zone=zone,n_days=len(wins)))
    original=[ROOT/"revision/manuscript/v0_submitted/main.tex"]
    original+=list((CODE/"data/processed").glob("*.csv"))
    original+=list((CODE/"data/processed/gefcom").glob("*"))
    original+=list((CODE/"data/results_extended").glob("*.csv"))
    original+=list(BENCH.glob("*.py"))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in original if p.is_file()}
    report=dict(torch_rng_resume_array_equal=True,max_abs_diff=float(np.max(np.abs(expected-resumed))),
                gefcom_baselines_finite=True,gefcom_counts=baseline,
                versions={p:importlib.metadata.version(p) for p in ("torch","chronos-forecasting","transformers","numpy","pandas")},
                checkpoint_revisions={m:snapshot(m).name for m in MODEL_IDS},
                input_sha256=hashes,utc=pd.Timestamp.now(tz="UTC").isoformat())
    (OUT/"t01_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print({k:v for k,v in report.items() if k not in ("input_sha256","gefcom_counts")},flush=True)


if __name__=="__main__": main()
