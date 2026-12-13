"""Persistent CPU worker with recorded PID, heartbeats, logs and failure status.

Run in a background terminal/session; no installation or external communications.
An interrupted job is resumed by the same command; an experiment error is recorded
and stops that worker, rather than silently retrying or presenting partial results.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
OUT=ROOT/"revision/results"
LOGS=OUT/"logs"


def now(): return datetime.now(timezone.utc).isoformat()


def write_state(state, path):
    state["updated_utc"]=now()
    tmp=path.with_suffix(".tmp")
    # Windows readers/antivirus may briefly deny replacement of an open file.
    # Retry only this operational state write; do not retry model experiments.
    for attempt in range(200):
        try:
            tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding="utf-8")
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==199:
                raise
            if attempt==0:
                state["state_write_retry_events"]=state.get("state_write_retry_events",0)+1
            time.sleep(.05)


def run_job(name,argv,state,path):
    log=LOGS/f"{name}.log"
    state.update(status="running",job=name,command=argv,log=str(log.relative_to(ROOT)))
    with log.open("a",encoding="utf-8") as fh:
        fh.write(f"\nSTART {now()} command={json.dumps(argv)}\n"); fh.flush()
        child=subprocess.Popen(argv,cwd=ROOT,stdout=fh,stderr=subprocess.STDOUT,
                               env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
        try:
            state["child_pid"]=child.pid
            write_state(state,path)
            started=time.monotonic()
            while child.poll() is None:
                state["job_elapsed_seconds"]=round(time.monotonic()-started,1)
                state["log_bytes"]=log.stat().st_size
                # Operational telemetry for bounded parallel CPU scheduling.
                import psutil
                state["system_available_memory_bytes"]=psutil.virtual_memory().available
                try:
                    state["child_rss_bytes"]=psutil.Process(child.pid).memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    state["child_rss_bytes"]=None
                write_state(state,path)
                time.sleep(20)
            state["last_returncode"]=child.returncode
            if child.returncode:
                state["status"]="failed"
                write_state(state,path)
                raise RuntimeError(f"{name} exited {child.returncode}; inspect {log}")
        finally:
            # Never leave an unobserved child writing after supervisor failure.
            # Per-window/epoch atomic checkpoints permit a later explicit resume.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=30)
                state["child_stopped_on_supervisor_exit"]=True
                state["last_returncode"]=child.returncode
    state.setdefault("finished_jobs",[]).append(name)
    write_state(state,path)


def refresh(state,path):
    script=HERE/"t01_update_report.py"
    if script.exists():
        run_job("refresh_report",[sys.executable,"-B",str(script)],state,path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("worker",choices=("inference","e4"))
    ap.add_argument("--threads",type=int,default=8)
    args=ap.parse_args()
    final_state=OUT/"T01_delivery_status.json"
    if final_state.exists() and json.loads(final_state.read_text(encoding="utf-8")).get("report_finalized"):
        print("T01 requested experiments are complete and accepted; final figures preserved. See T01_report.md.",flush=True)
        return
    LOGS.mkdir(parents=True,exist_ok=True)
    os.environ["T01_THREADS"]=str(args.threads)
    path=OUT/f"worker_{args.worker}.json"
    # Windows managed exec sessions may hide each other's PIDs. A filesystem
    # lock remains meaningful across those process-visibility boundaries.
    import msvcrt
    worker_lock=(OUT/f"worker_{args.worker}.lock").open("a+b")
    worker_lock.seek(0);worker_lock.write(b"0");worker_lock.flush();worker_lock.seek(0)
    try:
        msvcrt.locking(worker_lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError as exc:
        raise RuntimeError(f"{args.worker} worker filesystem lock is held") from exc
    # Prevent concurrent duplicate writers in a single worker role.
    import psutil
    if path.exists():
        old=json.loads(path.read_text(encoding="utf-8"))
        if old.get("status")=="running":
            fresh=(datetime.now(timezone.utc)-datetime.fromisoformat(old["updated_utc"])).total_seconds()
            prior_log=ROOT/old.get("log", "revision/results/no_previous_log")
            # Also reject an orphan child still writing after its supervisor died.
            activity_age=time.time()-prior_log.stat().st_mtime if prior_log.exists() else float("inf")
            if fresh<120 or activity_age<1800:
                raise RuntimeError(f"Previous {args.worker} heartbeat/log is recent; refusing duplicate writer (heartbeat age={fresh:.1f}s, log age={activity_age:.1f}s)")
        if psutil.pid_exists(old.get("child_pid",-1)):
            try:
                child_args=" ".join(psutil.Process(old["child_pid"]).cmdline())
                if any(name in child_args for name in ("t01_inference.py","e4_learning_curve.py","t01_aggregate.py","e2b_decomposition.py")):
                    raise RuntimeError(f"Previous experiment child still alive pid={old['child_pid']}; do not start duplicate writer")
            except psutil.NoSuchProcess: pass
            except psutil.AccessDenied as exc:
                raise RuntimeError("Cannot exclude a live prior child; refusing duplicate writer") from exc
        if old.get("status")=="running" and psutil.pid_exists(old.get("pid",-1)):
            try:
                proc=psutil.Process(old["pid"])
                if "t01_supervise.py" in " ".join(proc.cmdline()):
                    raise RuntimeError(f"{args.worker} worker already running pid={old['pid']}")
            except psutil.NoSuchProcess: pass
            except psutil.AccessDenied as exc:
                raise RuntimeError("Cannot exclude a live prior supervisor; refusing duplicate writer") from exc
    state=dict(worker=args.worker,pid=os.getpid(),started_utc=now(),threads=args.threads,
               status="running",finished_jobs=[])
    write_state(state,path)
    print(f"Worker {args.worker} PID={os.getpid()} state={path}",flush=True)
    try:
        if args.worker=="inference":
            for seed in (42,1,2,3,4):
                for model in ("chronos-small","chronos-base"):
                    run_job(f"E1_{model}_seed{seed}",[sys.executable,"-B","-u",str(HERE/"t01_inference.py"),
                              "gefcom","--model",model,"--seed",str(seed)],state,path)
                    run_job("aggregate",[sys.executable,"-B",str(HERE/"t01_aggregate.py")],state,path)
                    refresh(state,path)
            run_job("E2b_decomposition",[sys.executable,"-B",str(HERE/"e2b_decomposition.py")],state,path)
            run_job("E2b_figure",[sys.executable,"-B",str(ROOT/"IJEPES/orginal/code/figures/revision/fig_prob_decomposition.py")],state,path)
            for seed in (42,1,2,3,4):
                for model in ("chronos-small","chronos-base"):
                    run_job(f"E2_{model}_seed{seed}",[sys.executable,"-B","-u",str(HERE/"t01_inference.py"),
                              "point","--model",model,"--seed",str(seed)],state,path)
                    run_job("aggregate",[sys.executable,"-B",str(HERE/"t01_aggregate.py")],state,path)
                    refresh(state,path)
        else:
            run_job("E4_learning_curve",[sys.executable,"-B","-u",str(HERE/"e4_learning_curve.py"),
                      "--threads",str(args.threads)],state,path)
            run_job("E4_figure",[sys.executable,"-B",str(ROOT/"IJEPES/orginal/code/figures/revision/fig_lstm_learning_curve.py")],state,path)
        state.update(status="complete",completed_utc=now())
        write_state(state,path)
        # Final report refresh must not change this worker's completed status.
        if (HERE/"t01_update_report.py").exists():
            subprocess.run([sys.executable,"-B",str(HERE/"t01_update_report.py")],cwd=ROOT,check=True)
        print(f"Worker {args.worker} complete",flush=True)
    except BaseException as exc:
        state.update(status="failed",error=repr(exc))
        write_state(state,path)
        if (HERE/"t01_update_report.py").exists():
            subprocess.run([sys.executable,"-B",str(HERE/"t01_update_report.py")],cwd=ROOT)
        raise


if __name__=="__main__": main()
