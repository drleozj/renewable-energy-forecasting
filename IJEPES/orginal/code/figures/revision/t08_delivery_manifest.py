"""Index accepted T08 deliverables and verify report links without altering figures."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import re
from figstyle import ROOT, PREVIEW, OUT
from t08_audit import FILES, EXTRA_FILES


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    results=ROOT/'revision/results'
    report=ROOT/'revision/reports/T08_report.md'
    text=report.read_text(encoding='utf-8')
    assert all(f'## {i} ' in text for i in range(1,6))
    links=[]
    for value in re.findall(r'\]\(([^)]+)\)',text):
        if value.startswith('http'):
            continue
        target=(report.parent/value).resolve()
        assert target.exists(),str(target)
        links.append(str(target.relative_to(ROOT)))
    accepted=json.loads((results/'T08_final_acceptance.json').read_text(encoding='utf-8'))
    assert accepted['status']=='passed'
    for figure in accepted['figures']:
        assert sha(OUT/(figure['name']+'.pdf'))==figure['sha256']
    followup=results/'T08_reinspection_acceptance.json'
    if followup.exists():
        inspected=json.loads(followup.read_text(encoding='utf-8'))
        assert inspected['status']=='passed'
        for figure in inspected['figures']:
            assert sha(OUT/(figure['name']+'.pdf'))==figure['sha256']
    files=set(PREVIEW.glob('*')) | set((results/'T08_E3').glob('*'))
    files.update((ROOT/'revision/reports').glob('T08*.md'))
    files.update(results.glob('T08*.json'))
    files.add(results/'contamination_summary_for_paper.csv')
    files.update(OUT/(name+'.pdf') for name in (FILES | EXTRA_FILES))
    files.update(OUT/f'Figure_{n}.pdf' for n in (11,14,15))
    files.update((results/'figures/T08_reinspection').rglob('*'))
    files.update((OUT/'history/figs_before_T08').glob('*'))
    for followup in (OUT/'history').glob('Figure_3_connectors_before_*'):
        files.update(followup.rglob('*'))
    for followup in (OUT/'history').glob('T08_reinspection_before_*'):
        files.update(followup.rglob('*'))
    files.update(Path(__file__).parent/script for script in (FILES | EXTRA_FILES).values())
    files.update(Path(__file__).parent.glob('t08_*.py'))
    files.add(Path(__file__).parent/'figstyle.py')
    files.add(ROOT/'IJEPES/orginal/code/experiments/tsfm_benchmark/revision/t08_e3_finalize.py')
    destination=results/'T08_final_manifest.json'
    files.discard(destination)
    rows=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
          for p in sorted(files) if p.is_file()]
    manifest=dict(status='verified',created_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),
                  scope='T08 figures, scripts, results, QA, reports and original figure backups; not raw forecast backup',
                  final_acceptance='revision/results/T08_final_acceptance.json',
                  report_links_verified=len(links),file_count=len(rows),files=rows)
    destination.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(sha(ROOT/item['path'])==item['sha256'] for item in rows)
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
