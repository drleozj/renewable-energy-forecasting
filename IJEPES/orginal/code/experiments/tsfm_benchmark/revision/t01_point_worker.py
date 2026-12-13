"""Compute base E2 seeds 1-4 ahead of the main queue, using the same protocol.

Only the original supervisor aggregates and refreshes the report. This worker
has separate progress/state/logs and shares per-model/seed locks with inference.
"""
import os
import sys
import json
from t01_runtime_lock import acquire_lock
from t01_supervise import HERE, OUT, LOGS, now, run_job, write_state


def main():
    final_state=OUT/"T01_delivery_status.json"
    if final_state.exists() and json.loads(final_state.read_text(encoding="utf-8")).get("report_finalized"):
        print("T01 E2 is complete and accepted; no inference restarted.",flush=True)
        return
    os.environ["T01_THREADS"]="8"
    os.environ["T01_PROGRESS_NAME"]="inference_status_point_base.json"
    LOGS.mkdir(parents=True,exist_ok=True)
    worker_lock=acquire_lock(OUT/"worker_point_base.lock")
    path=OUT/"worker_point_base.json"
    state=dict(worker="point_base",pid=os.getpid(),started_utc=now(),threads=8,
               status="running",finished_jobs=[],scope="E2 chronos-base seeds1-4 all11 series/year cells")
    write_state(state,path)
    print(f"Worker point_base PID={os.getpid()} state={path}",flush=True)
    try:
        for seed in (1,2,3,4):
            run_job(f"E2_parallel_chronos-base_seed{seed}",
                    [sys.executable,"-B","-u",str(HERE/"t01_inference.py"),
                     "point","--model","chronos-base","--seed",str(seed)],state,path)
        state.update(status="complete",completed_utc=now())
        write_state(state,path)
        print("Worker point_base complete; primary queue owns aggregation/report",flush=True)
    except BaseException as exc:
        state.update(status="failed",error=repr(exc))
        write_state(state,path)
        raise


if __name__=="__main__":
    main()
