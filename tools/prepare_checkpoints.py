"""Verify local files, or obtain the four separately licensed checkpoint files at pinned revisions."""
import argparse,hashlib,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'revision/results/p2/downloads/models'
def check(file,entry):
    assert file.stat().st_size==entry['bytes'],file.name
    h=hashlib.sha256()
    with file.open('rb') as s:
        for b in iter(lambda:s.read(4*1024*1024),b''):h.update(b)
    if h.hexdigest()!=entry['sha256']:raise ValueError('Checkpoint digest mismatch: '+file.name)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--download',action='store_true',help='Fetch missing files via huggingface_hub. Review model licenses first.')
    ns=p.parse_args()
    for model in ('chronos2','tirex','moirai-small','moirai-base'):
        folder=root/model
        spec=json.loads((folder/'download_manifest.json').read_text(encoding='utf8'))
        for e in spec['files']:
            name=e['file']
            if name!=Path(name).name:raise ValueError('Invalid filename')
            f=folder/name
            if not f.exists() and ns.download:
                from huggingface_hub import hf_hub_download
                cached=Path(hf_hub_download(repo_id=spec['repo'],revision=spec['revision'],filename=name))
                check(cached,e)
                with cached.open('rb') as s,f.open('xb') as dst:shutil.copyfileobj(s,dst)
            check(f,e)
        print(model,spec['revision'],'verified')
if __name__=='__main__':main()
