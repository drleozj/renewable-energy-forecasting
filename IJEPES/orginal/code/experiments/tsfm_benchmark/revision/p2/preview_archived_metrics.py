"""Read hash-verified producer metrics while the full receiver runs; not acceptance."""
from pathlib import Path
import hashlib
import json
import tarfile

ROOT = Path(__file__).resolve().parents[7]
P2 = ROOT / 'revision/results/p2'


def main():
    manifest = json.loads((P2 / 'gpu_delivery/gpu_final_20261206/manifest.json').read_text())
    expected = {r['path']: r for r in manifest['files']
                if '/predictions/' in r['path'] and r['path'].endswith('/metrics.json')}
    assert len(expected) == 312
    rows = []
    with tarfile.open(P2 / 'gpu_server/gpu_results.tar.gz', 'r|gz') as archive:
        for member in archive:
            if member.name not in expected:
                continue
            data = archive.extractfile(member).read()
            record = expected[member.name]
            assert len(data) == record['bytes'] and hashlib.sha256(data).hexdigest() == record['sha256']
            rows.append(dict(path=member.name, sha256=record['sha256'], metrics=json.loads(data)))
    assert len(rows) == len(expected)
    result = dict(status='hash_verified_producer_metrics_preview_not_final_acceptance', rows=rows)
    target = P2 / 'final_acceptance/producer_metrics_preview.json'
    target.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(rows=len(rows), first=rows[0], last=rows[-1])))


if __name__ == '__main__':
    main()
