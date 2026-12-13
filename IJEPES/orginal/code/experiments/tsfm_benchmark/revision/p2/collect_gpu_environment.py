"""Verify retrieved GPU environment evidence before adding separate GPU locks."""
from pathlib import Path
import hashlib,json,tarfile

ROOT=Path(__file__).resolve().parents[7]
OUT=ROOT/'revision/results/p2/gpu_server'
names={'server-base-before.txt','server-base-after.txt','chronos-gpu-freeze.txt','moirai-tirex-gpu-freeze.txt','nvidia-smi-before.txt','setup.log','setup.exit','environment_lock.json'}
with tarfile.open(OUT/'gpu_environment_evidence.tar') as tar:
    assert {m.name for m in tar.getmembers()}==names
    for m in tar.getmembers():
        assert m.isfile() and not m.issym() and not m.islnk()
        (OUT/m.name).write_bytes(tar.extractfile(m).read())
record=json.loads((OUT/'environment_lock.json').read_text())
for name,digest in record['files'].items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest
assert (OUT/'server-base-before.txt').read_bytes()==(OUT/'server-base-after.txt').read_bytes()
locks=Path(__file__).resolve().parent/'locks'
for source,dest in [('chronos-gpu-freeze.txt','gpu-chronos.txt'),('moirai-tirex-gpu-freeze.txt','gpu-moirai-tirex.txt')]:
    target=locks/dest
    if target.exists():assert target.read_bytes()==(OUT/source).read_bytes()
    else:target.write_bytes((OUT/source).read_bytes())
print(json.dumps(dict(status='verified',server_base_unchanged=True,files=len(names),gpu=record['gpu'])))
