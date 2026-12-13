"""Accept exact follow-up PDFs after independent source/data and direct visual QA."""
import json,hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import fitz
from PIL import Image
from figstyle import ROOT,PREVIEW,OUT
from t08_audit import FILES,EXTRA_FILES
from t08_reinspection_verify import main as verify_data
HERE=Path(__file__).resolve().parent
RES=ROOT/'revision/results';REVIEW=RES/'figures/T08_reinspection'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    verify_data()
    evidence=read(REVIEW/'data_and_preservation_checks.json');assert evidence['status']=='passed'
    visual=read(RES/'T08_reinspection_visual_review.json');assert len(visual['figures'])==16
    export={r['name']:r for r in read(REVIEW/'final_export_checks.json')}
    sources=FILES|EXTRA_FILES;rows=[]
    for v in visual['figures']:
        n=v['name'];r=export[n];p=OUT/(n+'.pdf')
        assert v['status']=='passed' and v['sha256']==r['sha256']==sha(p)
        c=read(REVIEW/(n+'.collision-audit.json'));t=read(REVIEW/(n+'.text-audit.json'))
        assert c['auditable'] and c['summary']['fail']==c['summary']['warn']==0
        assert t['below_minimum_count']==0
        with fitz.open(p) as d:
            assert len(d)==1 and not d[0].get_images()
            page=list(d[0].rect)[2:]
        row=dict(name=n,sha256=sha(p),changed=v['changed'],min_glyph_pt=t['minimum_found_pt'],page_mm=[z/72*25.4 for z in page],collision=c['summary'],visual_pass=True)
        if n in sources:
            q=read(PREVIEW/(n+'.pdf-qa.json'))
            assert q['sha256']==sha(p) and q['source_sha256']==sha(HERE/sources[n])
            assert q['shared_style_sha256']==sha(HERE/'figstyle.py')
            assert all(q[k+'_exit_code']==0 for k in ['source','text','collision'])
            s=read(PREVIEW/(n+'.source-audit.json'))
            row['source_warnings']=[x['check_id'] for x in s['findings'] if x['level']=='WARN']
            with Image.open(PREVIEW/(n+'.png')) as im:
                assert min(im.info['dpi'])>599;row['png_dpi']=list(im.info['dpi'])
            assert '<text' in (PREVIEW/(n+'.svg')).read_text(encoding='utf-8')
        if n in ['Figure_2','Figure_3','Figure_5','Figure_6','Figure_9','Figure_10','Figure_12']:
            a=read(PREVIEW/(n+'.alignment.json'))
            assert a['verdict']=='PASS' and a['tolerances']['alignment_pt']==1.5
            row['alignment']='PASS'
        rows.append(row)
    record=dict(status='passed',completed_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),figures=rows,
        visual_review='revision/results/T08_reinspection_visual_review.json',data_checks='revision/results/figures/T08_reinspection/data_and_preservation_checks.json',
        scope='Exact standalone PDF inspection, not compiled manuscript float/caption acceptance',
        figure_count=16,revised_count=sum(r['changed'] for r in rows),
        source_warning_disposition={
            'EXPORT-RASTER':'Vector PDF required; PNG preview provided, TIFF not required.',
            'RASTER-DPI':'Shared exporter sets 600 dpi; actual PNG metadata verified.',
            'FINAL-WIDTH':'Physical PDF MediaBox measured; 180 mm revised full-width and 90 mm single-column; unchanged T01 190 mm.',
            'ROTATION-ANCHOR':'Figure 5 explicitly uses zero-rotation tick labels; visible labels audited. Figure 4 vertical group labels reviewed.',
            'DEMO-DATA':'Figure 6 seeded uniform draws jitter x positions only; all 40 y values independently checked against audited source.',
            'UNCERTAINTY-ENCODING':'Figure 6 is explicitly archived seed 42, zone spread shown by dots; no five-seed aggregate. Figure 12 is archived descriptive comparison; schematics have no empirical uncertainty.'},
        font_scope='T08 original nine and four newly revised plots >=7 pt. Unchanged Figure 11 minimum6 pt, Figure 14 minimum6.5 pt, Figure 15 minimum7 pt.',
        preservation=evidence['preservation'],main_tex_never_edited=True)
    (RES/'T08_reinspection_acceptance.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k not in ['figures','source_warning_disposition']},indent=2))
if __name__=='__main__':main()
