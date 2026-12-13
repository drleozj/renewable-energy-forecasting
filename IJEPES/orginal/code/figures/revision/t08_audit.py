"""T08 exact-PDF/source preflight and preview rendering (no data changes)."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
OUT = ROOT / 'revision/results/figures/T08_preview'
MS = ROOT / 'revision/manuscript'
SKILL = Path.home() / '.codex/skills/nature-figure/scripts'
FILES = {'Figure_1': 'fig01_overview.py', 'Figure_2': 'fig02_protocol.py',
         'Figure_3':'fig03_architectures.py', 'Figure_4':'fig04_elia_matrix.py',
         'Figure_7':'fig07_normalization.py', 'Figure_10':'fig10_gefcom_prob.py',
         'Figure_12':'fig12_localdata_fewshot.py', 'Figure_13':'fig13_decision.py',
         'graphical-abstract':'make_graphical_abstract.py'}
EXTRA_FILES = {'Figure_5':'fig05_examples.py', 'Figure_6':'fig06_wind_hero.py',
               'Figure_8':'fig08_context_scan.py', 'Figure_9':'fig09_scale.py'}


def main():
    ap = argparse.ArgumentParser()
    sources = FILES | EXTRA_FILES
    ap.add_argument('names',nargs='*',choices=list(sources))
    names = ap.parse_args().names or list(FILES)
    results = []
    for name in names:
        p = MS / (name+'.pdf')
        row = dict(name=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        # The validator is static and does not follow imports. Audit the actual
        # shared style/export implementation together with its actual caller.
        # This is an audit-only source snapshot, never an executable substitute.
        source = HERE / sources[name]
        shared = HERE / 'figstyle.py'
        bundle = OUT / (name+'.source-bundle.py')
        bundle.write_text('# Audit-only concatenated dependency snapshot; do not execute.\n'
                          +shared.read_text(encoding='utf-8-sig')+'\n\n'
                          +source.read_text(encoding='utf-8-sig'),encoding='utf-8')
        row['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        row['shared_style_sha256']=hashlib.sha256(shared.read_bytes()).hexdigest()
        for key,script,args in [
            ('source','validate_figure.py',[str(bundle),'--json']),
            ('text','audit_pdf_text.py',[str(p),'--min-pt','7','--json']),
            ('collision','audit_figure_collisions.py',[str(p),'--json-out',str(OUT/(name+'.collision-audit.json'))])]:
            r = subprocess.run([sys.executable,'-B',str(SKILL/script),*args],capture_output=True,text=True,encoding='utf-8',errors='replace')
            (OUT/(name+'.'+key+'-audit.log')).write_text(r.stdout+r.stderr,encoding='utf-8')
            if key != 'collision':
                try:
                    data=json.loads(r.stdout)
                    (OUT/(name+'.'+key+'-audit.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
                except json.JSONDecodeError:
                    pass
            row[key+'_exit_code']=r.returncode
        with fitz.open(p) as doc:
            assert len(doc)==1
            page=doc[0]
            page.get_pixmap(dpi=170).save(OUT/(name+'.pdf-preview.png'))
            (OUT/(name+'.pdf-text.txt')).write_text(page.get_text(),encoding='utf-8')
            row['page_size_pt']=list(page.rect)[2:]
            row['embedded_images']=len(page.get_images())
        (OUT/(name+'.pdf-qa.json')).write_text(json.dumps(row,indent=2),encoding='utf-8')
        results.append(row)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
