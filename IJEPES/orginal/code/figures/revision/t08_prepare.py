"""Idempotent provenance snapshot before T08 figure replacement."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
MS = ROOT / 'revision/manuscript'
BACKUP = MS / 'history/figs_before_T08'
OUT = ROOT / 'revision/results/figures/T08_preview'
NAMES = [f'Figure_{i}.pdf' for i in (1, 2, 3, 4, 7, 10, 12, 13)] + ['graphical-abstract.pdf']

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    BACKUP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    record = []
    for name in NAMES:
        source, dest = MS / name, BACKUP / name
        if not dest.exists():
            shutil.copy2(source, dest)
            assert sha(source) == sha(dest)
        record.append(dict(file=name, backup_sha256=sha(dest), bytes=dest.stat().st_size))
    originals = list(HERE.parent.glob('*.py')) + [ROOT/'IJEPES/orginal/manuscript/make_graphical_abstract.py']
    manifest = BACKUP / 'manifest.json'
    if not manifest.exists():
        manifest.write_text(json.dumps(dict(pdf_backups=record, original_scripts=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in originals], main_tex_at_start=sha(MS/'main.tex')), indent=2), encoding='utf-8')
    for stem in ['figstyle', 'fig01_overview', 'fig02_protocol', 'fig03_architectures', 'fig04_elia_matrix', 'fig07_normalization', 'fig10_gefcom_prob', 'fig12_localdata_fewshot', 'fig13_decision']:
        p = HERE / (stem + '.py')
        if not p.exists():
            shutil.copy2(HERE.parent / p.name, p)
    ga = HERE / 'make_graphical_abstract.py'
    if not ga.exists():
        shutil.copy2(ROOT/'IJEPES/orginal/manuscript/make_graphical_abstract.py', ga)
    print(json.dumps(dict(backed_up=len(record), preview=str(OUT))))

if __name__ == '__main__':
    main()
