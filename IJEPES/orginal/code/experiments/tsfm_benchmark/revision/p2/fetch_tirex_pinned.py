"""Official fixed-hash fallback when the TiRex Hub metadata API times out."""
import json
from download_verified import OUT, fetch

repo='NX-AI/TiRex'
revision='43ebaaff068c1390785c387b3e5178df3f4c92ca'
size=141230262
sha256='b8c3f5a036c63272ce4b91c00187e26922a394cb6cb49d4e16db070ad0422314'
folder=OUT/'models/tirex'
url=f'https://huggingface.co/{repo}/resolve/{revision}/model.ckpt'
print('Downloading official fixed TiRex checkpoint',flush=True)
fetch(url,folder/'model.ckpt',size,sha256)
record=dict(repo=repo,revision=revision,files=[dict(file='model.ckpt',bytes=size,sha256=sha256)],
            metadata_sources=[f'https://huggingface.co/{repo}/commit/{revision}',
                              f'https://huggingface.co/{repo}/raw/main/model.ckpt'],
            note='Commit and LFS pointer verified through official web pages; direct Hub metadata API timed out.')
(folder/'download_manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
