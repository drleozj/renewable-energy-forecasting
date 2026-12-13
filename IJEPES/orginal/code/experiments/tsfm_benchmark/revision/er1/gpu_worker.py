"""Only the 168-hour contexts cross the network. Replicate run_gefcom_tsfm.py one origin at a time."""
from pathlib import Path
import json,hashlib,time,dataclasses,inspect
import numpy as np
import torch,timesfm
from huggingface_hub import try_to_load_from_cache
from importlib.metadata import version
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
model_id='google/timesfm-2.5-200m-pytorch'
contexts=np.load('contexts.npy',allow_pickle=False)
assert contexts.shape==(440,168) and contexts.dtype==np.float32 and np.isfinite(contexts).all()
assert torch.cuda.is_available()
torch.manual_seed(42)
np.random.seed(42)
cfg=dict(max_context=192,max_horizon=64,normalize_inputs=False,use_continuous_quantile_head=True,force_flip_invariance=True,infer_is_positive=True,fix_quantile_crossing=True,per_core_batch_size=32)
checkpoint=Path(try_to_load_from_cache(model_id,'model.safetensors'))
assert checkpoint.parent.name=='1d952420fba87f3c6dee4f240de0f1a0fbc790e3'
start=time.time()
tfm=timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_id)
tfm.compile(timesfm.ForecastConfig(**cfg))
dev=sorted(set(str(p.device) for p in tfm.model.parameters()))
assert all(x.startswith('cuda') for x in dev)
out=[]
for i,ctx in enumerate(contexts):
    _,q=tfm.forecast(horizon=24,inputs=[ctx.copy()])
    out.append(np.asarray(q)[0,:24,1:10].T.copy())
    if (i+1)%100==0: print(i+1,flush=True)
arr=np.stack(out)
assert arr.shape==(440,9,24) and np.isfinite(arr).all()
np.save('quantiles_raw.npy',arr)
meta=dict(device=dev,gpu=torch.cuda.get_device_name(0),timesfm=version('timesfm'),torch=torch.__version__,checkpoint=checkpoint.parent.name,weight_sha256=sha(checkpoint),implementation_sha256=sha(inspect.getfile(type(tfm))),input_sha256=sha('contexts.npy'),raw_sha256=sha('quantiles_raw.npy'),seconds=time.time()-start,config=cfg,effective_config=dataclasses.asdict(tfm.forecast_config),windows=len(arr),dtype=str(arr.dtype),context=168,horizon=24)
Path('receipt.json').write_text(json.dumps(meta,indent=2))
print('completed',arr.shape,dev,meta['seconds'])
