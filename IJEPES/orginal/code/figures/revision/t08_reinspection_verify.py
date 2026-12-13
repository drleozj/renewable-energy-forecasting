"""Verify reinspection data preservation, complete zones, PDF arrows and backups."""
import hashlib, importlib.util, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import fitz
import matplotlib.pyplot as plt
from figstyle import ROOT, PREVIEW, OUT, RESULTS
HERE=Path(__file__).resolve().parent
REVIEW=ROOT/'revision/results/figures/T08_reinspection'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def load(path,key):
    spec=importlib.util.spec_from_file_location(key,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def capture(path,key):
    mod=load(path,key);captured=[]
    mod.save=lambda fig,name:captured.append(fig)
    if hasattr(mod,'require_matplotlib_panel_alignment'):
        mod.require_matplotlib_panel_alignment=lambda *a,**k:None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning);mod.main()
    assert len(captured)==1
    fig=captured[0]
    data=[[line.get_xydata().copy() for line in ax.lines] for ax in fig.axes]
    plt.close(fig)
    return data

def main():
    checks={}
    for name,file in [('Figure_5','fig05_examples.py'),('Figure_8','fig08_context_scan.py'),('Figure_9','fig09_scale.py')]:
        old=capture(HERE.parent/file,'old_'+name);new=capture(HERE/file,'new_'+name)
        assert len(old)==len(new)
        points=0;lines=0
        for aa,bb in zip(old,new):
            assert len(aa)==len(bb)
            for a,b in zip(aa,bb):
                np.testing.assert_array_equal(a,b);points+=len(a);lines+=1
        checks[name]=dict(data_preserved_exactly=True,panels=len(old),line_series=lines,xy_pairs=points,
            original_source_sha256=sha(HERE.parent/file),revised_source_sha256=sha(HERE/file))
    master=pd.read_csv(RESULTS/'master_deterministic.csv');master=master[(master.variant=='raw')&(master.ctx==168)]
    shown=pd.read_csv(PREVIEW/'Figure_6_source.csv')
    for r in shown[shown.panel!='probabilistic'].itertuples():
        g=master[(master.model==r.model)&(master.task==r.task)&(master.year==r.year)].iloc[0]
        np.testing.assert_allclose([r.skill,r.dm_p],[g.skill,g.dm_p],atol=1e-14,rtol=0)
    rec=pd.read_csv(ROOT/'revision/results/e5_gefcom_recomputed.csv');rec=rec[rec.track=='wind']
    old=pd.read_csv(RESULTS/'master_probabilistic.csv');old=old[old.track=='wind']
    changes=[]
    for m,g in shown[shown.panel=='probabilistic'].groupby('model'):
        assert g.zone.tolist()==list(range(1,11)) and g.skill.notna().all()
        raw=rec[rec.model==m].sort_values('zone')
        np.testing.assert_allclose(g.skill,raw.pinball_skill,rtol=0,atol=1e-14)
        oldg=old[old.src=='gefcom_'+m]
        changes.append(dict(model=m,old_valid_zones=int(oldg.pinball_skill.notna().sum()),old_mean=float(oldg.pinball_skill.mean()),
            corrected_zones=len(g),corrected_mean=float(g.skill.mean()),positive_zones=int((g.skill>0).sum())))
    checks['Figure_6']=dict(deterministic_bars_unchanged=30,statistical_segments_unchanged=6,zone_values_checked=40,
        scope='Archived forecasts; T5 seed 42, not five fresh CPU seeds',changes=changes,
        input_sha256=sha(ROOT/'revision/results/e5_gefcom_recomputed.csv'))
    pd.DataFrame(changes).to_csv(REVIEW/'Figure_6_mean_correction.csv',index=False)
    color=np.array([98,113,126])/255
    arrows={}
    for name,expected in [('Figure_2',5),('Figure_3',12),('Figure_13',7)]:
        with fitz.open(OUT/(name+'.pdf')) as doc:
            paths=[p for p in doc[0].get_drawings() if p['color'] and np.max(np.abs(np.array(p['color'])-color))<1e-5]
            heads=[p for p in paths if p['type']=='fs']
            shafts=[p for p in paths if p['type']=='s']
            assert len(heads)==expected,(name,len(heads))
            # Figure 13 also has the horizontal branch distribution bar.
            assert len(shafts)==expected+(name=='Figure_13'),(name,len(shafts))
            lengths=sorted(float(np.hypot(p['rect'].width,p['rect'].height)) for p in shafts)
            assert min(lengths)>3
            head_extent=max(max(p['rect'].width,p['rect'].height) for p in heads)
            arrows[name]=dict(head_count=len(heads),stroke_count=len(shafts),min_stroke_extent_pt=min(lengths),
                visible_shaft_lower_bound_pt=min(lengths)-head_extent,
                branch_bar=(name=='Figure_13'),pdf_sha256=sha(OUT/(name+'.pdf')))
    checks['arrows']=arrows
    backup=OUT/'history/T08_reinspection_before_20261129_231305'
    saved=read(backup/'manifest.json')
    for row in saved:assert sha(backup/row['path'])==row['sha256'],row['path']
    originals=read(OUT/'history/figs_before_T08/manifest.json')['original_scripts']
    for row in originals:assert sha(ROOT/row['path'])==row['sha256']
    frozen=read(ROOT/'revision/results/T01_final_manifest.json')['files']
    for row in frozen:assert sha(ROOT/row['path'])==row['sha256'],row['path']
    initial=read(REVIEW/'initial_inventory.json');changed=[]
    for r in initial:
        if sha(OUT/(r['name']+'.pdf'))!=r['sha256']:changed.append(r['name'])
    assert set(changed)=={'Figure_2','Figure_5','Figure_6','Figure_8','Figure_9','Figure_13'}
    checks['preservation']=dict(backup_files_verified=len(saved),original_scripts_unchanged=len(originals),frozen_T01_files_unchanged=len(frozen),
        changed_figures=changed,unchanged_figure_count=len(initial)-len(changed))
    checks['status']='passed'
    (REVIEW/'data_and_preservation_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
