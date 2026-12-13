"""Independent final T08 acceptance: immutable inputs, delivered facts, exact PDFs."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import re
import numpy as np
import pandas as pd
import fitz
from figstyle import ROOT, PREVIEW, OUT, RESULTS
from t08_audit import FILES


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    result = ROOT / 'revision/results'
    backup = OUT / 'history/figs_before_T08'
    saved = read(backup / 'manifest.json')
    for item in saved['pdf_backups']:
        assert sha(backup/item['file']) == item['backup_sha256']
    for item in saved['original_scripts']:
        assert sha(ROOT/item['path']) == item['sha256']
    prior = read(result/'T01_final_manifest.json')
    for item in prior['files']:
        assert sha(ROOT/item['path']) == item['sha256'], item['path']
    pdfs=[]
    visuals=read(result/'T08_visual_review.json')
    required = {
        'Figure_1':['5 sources','6 deterministic series','730','731','365','0.2M','5 seeds for sampling-based models'],
        'Figure_2':['730','731','365'],
        'Figure_3':['Sampling-based','Quantile-head','0.2M'],
        'Figure_4':['0.2M','seed 42'],
        'Figure_7':['near-identical','0.002 MW'],
        'Figure_10':['10 zones','five fresh CPU seeds','sample SD','pretraining'],
        'Figure_12':['0.2M','32/36'],
        'Figure_13':['3–6 months','2023','3/5','Benchmark-scoped; see Section 5.3 for limitations'],
        'graphical-abstract':['multi-region benchmark','730–731','365','0.2M','mechanism'],
    }
    for name, script in FILES.items():
        p=OUT/(name+'.pdf')
        q=read(PREVIEW/(name+'.pdf-qa.json'))
        assert q['sha256']==sha(p)
        assert q['source_sha256']==sha(Path(__file__).parent/script)
        assert q['shared_style_sha256']==sha(Path(__file__).parent/'figstyle.py')
        assert all(q[k+'_exit_code']==0 for k in ('source','text','collision')), name
        assert visuals[name]['sha256']==sha(p) and visuals[name]['status']=='passed', name
        t=read(PREVIEW/(name+'.text-audit.json'))
        assert t['minimum_found_pt']>=7 and t['below_minimum_count']==0
        collision=read(PREVIEW/(name+'.collision-audit.json'))
        assert collision['summary']['fail']==0
        if collision['summary']['warn']:
            assert visuals[name]['collision_warning_disposition']
        if name in ('Figure_2','Figure_3','Figure_10','Figure_12'):
            a=read(PREVIEW/(name+'.alignment.json'))
            assert a['applicable'] and a['verdict']=='PASS'
            assert a['tolerances']['alignment_pt']==1.5
        with fitz.open(p) as doc:
            page=doc[0]
            txt=' '.join(page.get_text().split())
            assert len(doc)==1
            for value in required[name]:
                assert value in txt, (name,value)
            assert '0.1M' not in txt and 'three-continent' not in txt and 'bit-identical' not in txt
            if name in ('Figure_1','Figure_13','graphical-abstract'):
                assert not page.get_images(), name
        assert '<text' in (PREVIEW/(name+'.svg')).read_text(encoding='utf-8')
        pdfs.append(q)

    # Recompute every figure-10 displayed aggregate and zone mean/SD from tables.
    data=pd.read_csv(PREVIEW/'Figure_10_source.csv')
    raw=pd.read_csv(result/'gefcom_multiseed_raw.csv')
    fixed=pd.read_csv(result/'e5_gefcom_recomputed.csv')
    for row in data.itertuples():
        if row.model.startswith('chronos'):
            g=raw[(raw.model==row.model)&(raw.track==row.track)]
            assert g.seed.nunique()==5
            if row.panel=='aggregate':
                perseed=g.groupby('seed').pinball_skill.mean()
            else:
                perseed=g[g.zone==row.zone].pinball_skill
            np.testing.assert_allclose([row.mean,row.sd],[perseed.mean(),perseed.std(ddof=1)],rtol=0,atol=1e-14)
        else:
            g=fixed[(fixed.model==row.model)&(fixed.track==row.track)]
            if row.panel!='aggregate':
                g=g[g.zone==row.zone]
            assert g.pinball_skill.notna().all()
            np.testing.assert_allclose(row.mean,g.pinball_skill.mean(),rtol=0,atol=1e-14)
    for model in data.model.unique():
        assert len(data[(data.panel=='zone')&(data.model==model)&(data.track=='wind')])==10

    # Archived figure 4/7 remain archived values, not silently replaced seed means.
    master=pd.read_csv(RESULTS/'master_deterministic.csv')
    m=master[(master.variant=='raw')&(master.ctx==168)]
    f4=pd.read_csv(PREVIEW/'Figure_4_source.csv')
    for row in f4.itertuples():
        g=m[(m.model==row.model)&(m.task==row.task)&(m.year==row.year)]
        if g.empty:
            assert pd.isna(row.skill)
        else:
            np.testing.assert_allclose(row.skill,g.skill.iloc[0],rtol=0,atol=1e-14)
            assert bool(row.star)==bool(row.skill>0 and row.dm_p<.05)
    f7=pd.read_csv(PREVIEW/'Figure_7_source.csv')
    np.testing.assert_allclose(f7.delta_skill,f7.instnorm_skill-f7.raw_skill,rtol=0,atol=1e-14)
    few=pd.read_csv(PREVIEW/'Figure_12_fewshot_source.csv')
    original_few=pd.read_csv(RESULTS/'summary_fewshot_2024.csv')
    pd.testing.assert_frame_equal(few,original_few,check_dtype=False,rtol=1e-14,atol=1e-14)
    assert len(few)==36 and (few.improvement_pct<0).sum()==32

    # Cross-check the six-row paper summary, all cutoffs, and all four comparators.
    e3=result/'T08_E3'
    em=read(e3/'manifest.json')
    for field in ('input_sha256','output_sha256'):
        for name,digest in em[field].items():
            assert sha(ROOT/name)==digest,name
    assert read(e3/'verification.json')['status']=='passed'
    paper=pd.read_csv(result/'contamination_summary_for_paper.csv')
    cutoff=pd.read_csv(e3/'cutoff_summary.csv')
    annual=pd.read_csv(e3/'annual_did_unchanged.csv')
    seasonal=pd.read_csv(e3/'seasonal_did_cutoff_sensitivity.csv')
    assert len(paper)==6 and len(cutoff)==18 and cutoff.skill_postrelease.gt(0).all()
    assert sha(e3/'annual_did_unchanged.csv')==sha(result/'contamination_did.csv')
    valid=annual[annual.status=='computed']
    assert len(valid)==20 and ((valid.did_ci_lo<=0)&(valid.did_ci_hi>=0)).all()
    for row in paper.itertuples():
        c=cutoff[(cutoff.series==row.series)&(cutoff.cutoff_label=='official_release')].iloc[0]
        np.testing.assert_allclose([row.timesfm_2025_full_year_skill,row.timesfm_official_postrelease_skill],
                                  [c.skill_full,c.skill_postrelease],rtol=0,atol=1e-14)
        assert row.n_days_official_postrelease==c.n_days_postrelease
        for model in ('chronos-small','chronos-base','bolt-small','bolt-base'):
            a=annual[(annual.series==row.series)&(annual.comparator==model)].iloc[0]
            suffix=model.replace('-','_')
            np.testing.assert_allclose([getattr(row,'annual_did_vs_'+suffix),getattr(row,'annual_did_ci_lo_vs_'+suffix),
                                       getattr(row,'annual_did_ci_hi_vs_'+suffix)],
                                      [a.did_skill,a.did_ci_lo,a.did_ci_hi],rtol=0,atol=1e-14,equal_nan=True)
    s=seasonal[seasonal.status=='computed']
    excluded=s[(s.seasonal_did_ci_lo>0)|(s.seasonal_did_ci_hi<0)]
    assert len(s)==60 and len(excluded)==2
    assert excluded.cutoff_date.eq('2025-09-02').all() and excluded.seasonal_did_ci_hi.lt(0).all()

    tex=(OUT/'main.tex').read_text(encoding='utf-8')
    mapping={}
    for no,line in enumerate(tex.splitlines(),1):
        match=re.search(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',line)
        if match and Path(match[1]).stem in FILES:
            mapping[Path(match[1]).stem]=dict(includegraphics=match[1],line=no)
    assert len(mapping)==8
    record=dict(status='passed',completed_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),
                figures=pdfs,backup_pdfs_verified=len(saved['pdf_backups']),
                original_scripts_unchanged=len(saved['original_scripts']),
                frozen_T01_files_unchanged=len(prior['files']),
                figure10_cells_independently_recomputed=len(data),figure4_cells_checked=len(f4),
                fewshot_count=36,fewshot_worse=32,fewshot_min_percent=float(few.improvement_pct.min()),
                paper_summary_rows=6,positive_postrelease_results=18,annual_DID_CIs_including_zero=20,
                exploratory_seasonal_DID_count=60,exploratory_negative_CI_exclusions=2,
                manuscript_includes_at_acceptance=mapping,
                main_tex_never_edited_by_T08=True,
                main_tex_current_sha256=sha(OUT/'main.tex'),
                main_tex_same_as_start=sha(OUT/'main.tex')==saved['main_tex_at_start'])
    (result/'T08_final_acceptance.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k not in ('figures','manuscript_includes_at_acceptance')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
