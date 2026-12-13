"""Download only official P2 checkpoint files, recording immutable Hub revisions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[7]
OUT = ROOT / 'revision/results/p2'
os.environ['HF_HOME'] = str(OUT/'cache/huggingface')
os.environ['HF_XET_CACHE'] = str(OUT/'cache/xet')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '0'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
from huggingface_hub import HfApi, snapshot_download

MODELS = {'moirai-small':'Salesforce/moirai-1.1-R-small',
          'moirai-base':'Salesforce/moirai-1.1-R-base','tirex':'NX-AI/TiRex'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=MODELS,required=True)
    args=parser.parse_args();repo=MODELS[args.model]
    info=HfApi().model_info(repo,files_metadata=True)
    files=['model.ckpt'] if args.model=='tirex' else ['config.json','model.safetensors']
    begin=time.perf_counter()
    print(json.dumps({'repo':repo,'revision':info.sha,'files':files}),flush=True)
    directory=Path(snapshot_download(repo,revision=info.sha,allow_patterns=files))
    evidence=[]
    for filename in files:
        p=directory/filename
        digest=hashlib.sha256()
        with p.open('rb') as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
        evidence.append(dict(file=filename,bytes=p.stat().st_size,sha256=digest.hexdigest()))
    result=dict(repo=repo,revision=info.sha,local_snapshot=str(directory),files=evidence,
                download_seconds=time.perf_counter()-begin)
    (OUT/f'{args.model}_checkpoint.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
