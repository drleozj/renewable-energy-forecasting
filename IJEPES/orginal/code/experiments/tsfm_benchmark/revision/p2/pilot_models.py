"""T13-1 six-window, univariate pilots; inference only, never install packages."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[7]
RESULTS = ROOT / 'revision/results/p2'
MODEL_IDS = {'chronos2':'amazon/chronos-2', 'moirai-small':'Salesforce/moirai-1.1-R-small',
             'moirai-base':'Salesforce/moirai-1.1-R-base', 'tirex':'NX-AI/TiRex'}
os.environ.setdefault('HF_HOME', str(RESULTS / 'cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '30')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str)+'\n',encoding='utf-8')
    temp.replace(path)


def local_checkpoint(label):
    """Prefer a completed, hash-verified local snapshot; never use partial downloads."""
    folder = RESULTS / 'downloads/models' / label
    manifest = folder / 'download_manifest.json'
    if not manifest.exists():
        manifest = RESULTS / f'{label}_checkpoint.json'
        if not manifest.exists():
            return MODEL_IDS[label], None
        record = json.loads(manifest.read_text(encoding='utf-8'))
        folder = Path(record['local_snapshot'])
    else:
        record = json.loads(manifest.read_text(encoding='utf-8'))
        if 'local_snapshot' in record:
            folder = Path(record['local_snapshot'])
    assert record['repo'] == MODEL_IDS[label]
    for entry in record['files']:
        path = folder / entry['file']
        assert path.stat().st_size == entry['bytes'], path
        digest = hashlib.sha256()
        with path.open('rb') as reader:
            for chunk in iter(lambda: reader.read(4*1024*1024), b''):
                digest.update(chunk)
        assert digest.hexdigest() == entry['sha256'], path
    return str(folder), record


def worker(args):
    import numpy as np
    import torch
    folder = RESULTS / 'pilot' / args.model
    folder.mkdir(parents=True, exist_ok=True)
    status = dict(model=args.model, model_id=MODEL_IDS[args.model], pid=os.getpid(), status='loading',
                  started_at=datetime.now(timezone.utc).isoformat(), seed=42, threads=args.threads,
                  device='cpu', dtype='float32', context_hours=168, horizon_hours=24,
                  no_covariates=True, no_finetuning=True, python=sys.version, platform=platform.platform())
    write_json(folder/'status.json',status)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42); np.random.seed(42)
    with np.load(RESULTS/'pilot_input.npz',allow_pickle=False) as data:
        contexts, targets = data['contexts'], data['targets']
    with (RESULTS/'pilot_windows.csv').open(encoding='utf-8',newline='') as handle:
        windows = list(csv.DictReader(handle))
    levels = [i/10 for i in range(1,10)]
    checkpoint, checkpoint_record = local_checkpoint(args.model)
    status['checkpoint'] = checkpoint_record
    status['checkpoint_path'] = checkpoint
    load_start = time.perf_counter()
    if args.model == 'chronos2':
        from chronos import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(checkpoint, device_map='cpu', torch_dtype=torch.float32)
        config = dict(cross_learning=False, context_length=168, batch_size=1, quantile_levels=levels)
        native_quantiles = list(model.quantiles)
        assert set(levels).issubset(native_quantiles)
        parameter_count = sum(p.numel() for p in model.model.parameters())
        model.model.eval()
    elif args.model.startswith('moirai'):
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
        module = MoiraiModule.from_pretrained(checkpoint)
        model = MoiraiForecast(module=module,prediction_length=24,context_length=168,
                              patch_size='auto',num_samples=500,target_dim=1,
                              feat_dynamic_real_dim=0,past_feat_dynamic_real_dim=0).to('cpu').eval()
        config = dict(patch_size='auto', context_length=168, actual_history_values=168,
                      internal_past_length=model.past_length, missing_left_padding=model.past_length-168,
                      selection_validation='last 24 values within the supplied 168 historical hours; no future targets',
                      point_num_samples=20, probability_num_samples=500)
        assert model.past_length == 192
        native_quantiles = None
        parameter_count = sum(p.numel() for p in module.parameters())
    else:
        from tirex import load_model
        from tirex.models.tirex import TiRexZero
        if checkpoint_record is not None:
            model = TiRexZero.from_pretrained(str(Path(checkpoint)/'model.ckpt'),
                                                 device='cpu',backend='torch',compile=False).eval()
        else:
            model = load_model(checkpoint,device='cpu',backend='torch',compile=False).eval()
        config = dict(backend='torch',compile=False,max_accelerated_rollout_steps=1,
                      padding='fixed_training_length (installed tirex-ts 1.4.2 default)',
                      training_padding_length=model.config.train_ctx_len,
                      input_patch_size=model.config.input_patch_size)
        native_quantiles = list(model.config.quantiles)
        assert native_quantiles == levels, native_quantiles
        parameter_count = sum(p.numel() for p in model.parameters())
    status.update(status='running',load_seconds=time.perf_counter()-load_start,
                  configuration=config,native_quantiles=native_quantiles,parameter_count=parameter_count,
                  implementation_file=inspect.getfile(type(model)))
    for name in ('torch','numpy','pandas','scipy','chronos-forecasting','uni2ts','tirex-ts','huggingface-hub','transformers','gluonts','lightning'):
        try: status.setdefault('versions',{})[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    write_json(folder/'status.json',status)
    print(json.dumps(status,default=str),flush=True)
    rows=[]
    for i,(meta,ctx) in enumerate(zip(windows,contexts)):
        tensor = torch.as_tensor(ctx.copy(),dtype=torch.float32)
        t0=time.perf_counter()
        with torch.inference_mode():
            if args.model == 'chronos2':
                quantiles, supplied_point = model.predict_quantiles([tensor],prediction_length=24,**config)
                assert len(quantiles)==1 and quantiles[0].shape==(1,24,9)
                q=quantiles[0][0].cpu().numpy().T
                point=q[4].copy()
                assert np.array_equal(point,supplied_point[0][0].cpu().numpy())
                raw_shape=list(quantiles[0].shape)
                samples=None
            elif args.model.startswith('moirai'):
                # Match the official predictor's left-missing padding, while passing exactly
                # 168 observed values. The 24 future target values never enter this call.
                past=torch.zeros((1,model.past_length,1),dtype=torch.float32)
                past[0,-168:,0]=tensor
                observed=torch.zeros_like(past,dtype=torch.bool);observed[:,-168:,:]=True
                padding=torch.ones((1,model.past_length),dtype=torch.bool);padding[:,-168:]=False
                n=20 if meta['domain']=='point' else 500
                output=model(past_target=past,past_observed_target=observed,past_is_pad=padding,num_samples=n)
                samples=output[0].cpu().numpy()
                if samples.ndim==3: samples=samples[...,0]
                assert samples.shape==(n,24)
                point=np.quantile(samples,0.5,axis=0)  # Same interpolation/dtype rule as original T5 runner.
                q=np.quantile(samples,levels,axis=0)
                raw_shape=list(output.shape)
            else:
                quantiles, supplied_mean=model.forecast(context=tensor[None,:],prediction_length=24,
                                                        batch_size=1,max_accelerated_rollout_steps=1)
                raw_shape=list(quantiles.shape)
                assert tuple(quantiles.shape)==(1,24,9), raw_shape
                q=quantiles[0].cpu().numpy().T
                point=q[4].copy()  # Explicit median, never the returned mean.
                samples=None
        elapsed=time.perf_counter()-t0
        assert q.shape==(9,24) and point.shape==(24,) and np.isfinite(q).all() and np.isfinite(point).all()
        raw_point,raw_q=point.copy(),q.copy()
        point=np.maximum(point.astype(np.float64),0.0);q=np.maximum(q,0.0)
        if meta['series']=='solar':
            night=(ctx.reshape(7,24)==0.0).all(axis=0)
            point[night]=0.;q[:,night]=0.
        arrays=dict(point_raw=raw_point,quantiles_raw=raw_q,point=point,quantiles=q,target=targets[i])
        if samples is not None:
            arrays['samples']=samples
            if meta['domain']=='gefcom': arrays['quantiles99_raw']=np.quantile(samples,np.arange(1,100)/100,axis=0)
        np.savez_compressed(folder/f'{meta["id"]}.npz',**arrays)
        row=dict(model=args.model,**meta,seed=42,seconds=elapsed,raw_output_shape=str(raw_shape),
                 n_samples=20 if args.model.startswith('moirai') and meta['domain']=='point' else
                 (500 if args.model.startswith('moirai') else 0),finite=True)
        rows.append(row)
        with (folder/'timings.csv').open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader();writer.writerows(rows)
        status.update(completed_windows=len(rows),last_window=meta['id'],last_seconds=elapsed)
        write_json(folder/'status.json',status)
        print(json.dumps(row),flush=True)
    status.update(status='completed',completed_windows=6,finished_at=datetime.now(timezone.utc).isoformat(),
                  inference_seconds=sum(r['seconds'] for r in rows),
                  note='Three point + three GEFCom feasibility windows only; not a full benchmark result.')
    write_json(folder/'status.json',status)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True,choices=MODEL_IDS)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--timeout',type=int,default=1800)
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    folder=RESULTS/'pilot'/args.model;folder.mkdir(parents=True,exist_ok=True)
    if args.worker:
        try: worker(args)
        except Exception as exc:
            write_json(folder/'failure.json',dict(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
            raise
    else:
        with (folder/'run.log').open('w',encoding='utf-8') as log:
            try:
                run=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--model',args.model,
                                    '--threads',str(args.threads),'--worker'],stdout=log,stderr=subprocess.STDOUT,
                                   timeout=args.timeout)
                code=run.returncode
            except subprocess.TimeoutExpired:
                code=124
                write_json(folder/'failure.json',dict(status='timeout',timeout_seconds=args.timeout))
        print(json.dumps(dict(model=args.model,exit_code=code,log=str(folder/'run.log'))),flush=True)
        raise SystemExit(code)


if __name__=='__main__':
    main()
