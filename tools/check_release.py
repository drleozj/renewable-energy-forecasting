"""Verify the numerical release assets before optionally restoring the forecast archives."""
import argparse,hashlib,json,zipfile,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('assets',type=Path)
    a.add_argument('--restore',choices=['analysis','all'])
    args=a.parse_args()
    inventory=json.loads((root/'assets.json').read_text(encoding='utf8'))
    seen=set()
    for k,r in inventory.items():
        f=args.assets/k
        if f.stat().st_size!=r['bytes'] or sha(f)!=r['sha256']:raise ValueError('Asset hash mismatch: '+k)
        with zipfile.ZipFile(f) as z:
            if len(z.namelist())!=r['files']:raise ValueError(k)
            for m in z.namelist():
                p=(root/m).resolve()
                if m in seen or not p.is_relative_to(root/'revision/results') or p.suffix not in ('.npz','.npy'):
                    raise ValueError('Unexpected member: '+m)
                seen.add(m)
                if not args.restore or args.restore=='analysis' and '/windows/' in m:continue
                b=z.read(m)
                if p.exists():
                    if sha(p)!=hashlib.sha256(b).hexdigest():raise ValueError('Existing file differs: '+m)
                    continue
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as dest:dest.write(b)
    print('Verified',len(inventory),'archives and',len(seen),'member paths')
if __name__=='__main__':main()
