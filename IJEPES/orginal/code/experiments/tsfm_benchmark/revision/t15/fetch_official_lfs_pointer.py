from pathlib import Path
import datetime,hashlib,json,re,urllib.request
root=Path(__file__).resolve().parents[7]
url='https://huggingface.co/google/timesfm-2.5-200m-pytorch/raw/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/model.safetensors'
with urllib.request.urlopen(url,timeout=30) as response:
    raw=response.read(8193)
assert len(raw)<8193 and raw.startswith(b'version https://git-lfs.github.com/spec/v1\n')
oid=re.search(rb'^oid sha256:([0-9a-f]{64})$',raw,re.M).group(1).decode()
size=int(re.search(rb'^size ([0-9]+)$',raw,re.M).group(1))
out=root/'revision/results/T15/A'
(out/'official_model_lfs_pointer.txt').write_bytes(raw)
receipt={'retrieved_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_url':url,'pointer_sha256':hashlib.sha256(raw).hexdigest(),'official_model_lfs_sha256':oid,'official_model_bytes':size}
(out/'official_model_lfs_pointer.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,indent=2))
