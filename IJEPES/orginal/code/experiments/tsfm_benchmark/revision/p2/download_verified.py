"""Bounded parallel HTTP ranges from official sources, with mandatory SHA-256 verification."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import time
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[7]
OUT=ROOT/'revision/results/p2/downloads'


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.links.extend(v for k,v in attrs if k=='href')


def get_json(url):
    with urllib.request.urlopen(url,timeout=60) as r:return json.load(r)


def fetch(url,output,size,expected,workers=12):
    output.parent.mkdir(parents=True,exist_ok=True)
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as r:
            for data in iter(lambda:r.read(4*1024*1024),b''):h.update(data)
        return h.hexdigest()
    if output.exists() and output.stat().st_size==size and digest(output)==expected:return
    chunksize=4*1024*1024
    count=math.ceil(size/chunksize)
    parts=output.parent/(output.name+'.parts');parts.mkdir(exist_ok=True)
    def one_attempt(i):
        start=i*chunksize;end=min(size-1,start+chunksize-1);part=parts/f'{i:05d}'
        if part.exists() and part.stat().st_size==end-start+1:return i
        req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
        with urllib.request.urlopen(req,timeout=120) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
                raise ValueError(f'Invalid byte-range response for part {i}')
            data=response.read(end-start+2)
        if len(data)!=end-start+1:raise ValueError(f'Incomplete range {i}')
        temporary=part.with_suffix('.tmp');temporary.write_bytes(data);temporary.replace(part)
        return i
    def one(i):
        for attempt in range(1,4):
            try: return one_attempt(i)
            except Exception as exc:
                print(f'{output.name}: part {i} attempt {attempt} failed ({type(exc).__name__})',flush=True)
                if attempt==3: raise
                time.sleep(2*attempt)
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,i) for i in range(count)]
        errors=[]
        for done,f in enumerate(as_completed(futures),1):
            try: f.result()
            except Exception as exc: errors.append(exc)
            if done%10==0 or done==count:print(f'{output.name}: {done}/{count} parts',flush=True)
        if errors: raise RuntimeError(f'{len(errors)} ranges failed; saved complete parts can be resumed') from errors[0]
    temporary=output.with_suffix(output.suffix+'.assembled')
    with temporary.open('wb') as writer:
        for i in range(count):
            with (parts/f'{i:05d}').open('rb') as reader:
                for data in iter(lambda:reader.read(1024*1024),b''):writer.write(data)
    if temporary.stat().st_size!=size or digest(temporary)!=expected:
        raise ValueError('Assembled file does not match the official SHA-256')
    temporary.replace(output)
    print(json.dumps({'verified_file':str(output),'bytes':size,'sha256':expected,'seconds':time.perf_counter()-started}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['models','wheels'],required=True)
    parser.add_argument('--model',choices=['chronos2','moirai-small','moirai-base','tirex'])
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.kind=='wheels':
        index='https://download.pytorch.org/whl/cpu/torch/'
        with urllib.request.urlopen(index,timeout=60) as r:html=r.read().decode()
        parser=Links();parser.feed(html)
        # Both isolated environments support this CPU build; download it once.
        for version in ('2.4.1',):
            filename=f'torch-{version}+cpu-cp310-cp310-win_amd64.whl'
            links=[urllib.parse.urljoin(index,u) for u in parser.links if urllib.parse.unquote(urllib.parse.urlsplit(u).path).endswith('/'+filename)]
            assert len(links)==1
            full=links[0];expected=urllib.parse.parse_qs(urllib.parse.urlsplit(full).fragment)['sha256'][0]
            url=urllib.parse.urldefrag(full)[0]
            request=urllib.request.Request(url,headers={'Range':'bytes=0-0'})
            with urllib.request.urlopen(request,timeout=60) as r:size=int(r.headers['Content-Range'].split('/')[-1]);r.read()
            fetch(url,OUT/'wheels'/filename,size,expected)
    else:
        for label,repo in [('chronos2','amazon/chronos-2'),('moirai-small','Salesforce/moirai-1.1-R-small'),
                           ('moirai-base','Salesforce/moirai-1.1-R-base'),('tirex','NX-AI/TiRex')]:
            if args.model and label!=args.model: continue
            ready_manifest=OUT/'models'/label/'download_manifest.json'
            if ready_manifest.exists():
                ready=json.loads(ready_manifest.read_text(encoding='utf-8'))
                assert ready['repo']==repo
                ready_folder=Path(ready.get('local_snapshot',str(ready_manifest.parent)))
                for entry in ready['files']:
                    path=ready_folder/entry['file'];assert path.stat().st_size==entry['bytes']
                    digest=hashlib.sha256()
                    with path.open('rb') as reader:
                        for block in iter(lambda:reader.read(4*1024*1024),b''):digest.update(block)
                    assert digest.hexdigest()==entry['sha256']
                print(f'{label}: verified existing pinned checkpoint {ready["revision"]}',flush=True)
                continue
            info=get_json(f'https://huggingface.co/api/models/{repo}?blobs=true')
            revision=info['sha'];folder=OUT/'models'/label;folder.mkdir(parents=True,exist_ok=True)
            cached_manifest=OUT.parent/f'{label}_checkpoint.json'
            if cached_manifest.exists():
                cached=json.loads(cached_manifest.read_text(encoding='utf-8'))
                if cached['revision']==revision:
                    source=Path(cached['local_snapshot'])
                    for entry in cached['files']:
                        file=source/entry['file']
                        assert hashlib.sha256(file.read_bytes()).hexdigest()==entry['sha256']
                        official=next(x for x in info['siblings'] if x['rfilename']==entry['file'])
                        if 'lfs' in official: assert entry['sha256']==official['lfs']['sha256']
                    (folder/'download_manifest.json').write_text(json.dumps(cached,indent=2)+'\n',encoding='utf-8')
                    print(f'{label}: reused complete official snapshot {revision}',flush=True)
                    continue
            names=['model.ckpt'] if label=='tirex' else ['config.json','model.safetensors']
            records=[]
            for name in names:
                entry=next(x for x in info['siblings'] if x['rfilename']==name)
                url=f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
                if 'lfs' in entry:
                    expected=entry['lfs']['sha256'];size=entry['lfs']['size']
                    fetch(url,folder/name,size,expected)
                else:
                    with urllib.request.urlopen(url,timeout=60) as r:data=r.read()
                    (folder/name).write_bytes(data);size=len(data);expected=hashlib.sha256(data).hexdigest()
                records.append(dict(file=name,bytes=size,sha256=expected))
            (folder/'download_manifest.json').write_text(json.dumps(dict(repo=repo,revision=revision,files=records),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
