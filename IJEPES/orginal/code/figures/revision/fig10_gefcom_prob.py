"""Figure 10: GEFCom aggregate and zone skill with all ten wind denominators.

T5 uses five fresh CPU runs (mean +/- sample SD). Fixed-head results retain
archived forecasts with recomputed complete climatological denominators.
Four model choices match the original figure; Bolt-base remains outside this
figure, as in the original, and is available in the full numerical tables.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import C, ROOT, PREVIEW, W_FULL, apply_style, save
sys.path.insert(0, str(Path.home() / '.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment
MODELS=['chronos-small','chronos-base','bolt-small','timesfm25']
NAMES=['Chronos-T5 small','Chronos-T5 base','Chronos-Bolt small','TimesFM 2.5']
TRACKS=['wind','solar','load','price']
MARKERS=['o','s','D','^']

def main():
    apply_style(8)
    result=ROOT/'revision/results'
    summary=pd.read_csv(result/'gefcom_multiseed_summary.csv')
    raw=pd.read_csv(result/'gefcom_multiseed_raw.csv')
    fixed=pd.read_csv(result/'e5_gefcom_recomputed.csv')
    source=[]
    for model in MODELS:
        for track in TRACKS:
            nz={'wind':10,'solar':3,'load':1,'price':1}[track]
            if model.startswith('chronos'):
                r=summary[(summary.model==model)&(summary.track==track)].iloc[0]
                assert r.n_seeds==5 and bool(r.complete_5_seeds)
                g=raw[(raw.model==model)&(raw.track==track)]
                assert len(g)==5*nz and g.zone.nunique()==nz
                # Average the zone skills within each seed before estimating SD.
                means=g.groupby('seed').pinball_skill.mean()
                np.testing.assert_allclose([means.mean(),means.std(ddof=1)],
                                           [r.pinball_skill_mean,r.pinball_skill_sd],rtol=1e-10,atol=1e-12)
                source.append(dict(panel='aggregate',model=model,track=track,zone=0,n_seeds=5,
                                   mean=r.pinball_skill_mean,sd=r.pinball_skill_sd))
                for zone,z in g.groupby('zone'):
                    assert len(z)==5
                    source.append(dict(panel='zone',model=model,track=track,zone=int(zone),n_seeds=5,
                                       mean=z.pinball_skill.mean(),sd=z.pinball_skill.std(ddof=1)))
            else:
                g=fixed[(fixed.model==model)&(fixed.track==track)]
                assert len(g)==nz and np.isfinite(g.pinball_skill).all()
                source.append(dict(panel='aggregate',model=model,track=track,zone=0,n_seeds=1,
                                   mean=g.pinball_skill.mean(),sd=np.nan))
                for r in g.itertuples():
                    source.append(dict(panel='zone',model=model,track=track,zone=int(r.zone),n_seeds=1,
                                       mean=r.pinball_skill,sd=np.nan))
    data=pd.DataFrame(source)
    data.to_csv(PREVIEW/'Figure_10_source.csv',index=False)
    fig=plt.figure(figsize=(W_FULL,148/25.4))
    gs=fig.add_gridspec(2,2,left=.09,right=.98,bottom=.18,top=.84,
                        height_ratios=[1,1.05],hspace=.46,wspace=.25)
    ax=fig.add_subplot(gs[0,:]); aw=fig.add_subplot(gs[1,0]); az=fig.add_subplot(gs[1,1])
    for i,m in enumerate(MODELS):
        sub=data[(data.panel=='aggregate')&(data.model==m)].set_index('track').loc[TRACKS]
        x=np.arange(4)+(i-1.5)*.15
        ax.errorbar(x,sub['mean'],yerr=sub.sd if i<2 else None,
                    fmt=MARKERS[i],markersize=4.2,color=C[m],ecolor='#222222',
                    elinewidth=1.05,capsize=4,capthick=1.05,linestyle='none',zorder=3,barsabove=True)
        if m=='timesfm25':
            ax.annotate('†',(x[2],sub.loc['load','mean']),xytext=(6,0),textcoords='offset points',
                        fontsize=9,va='center')
    ax.set_xticks(range(4),['Wind (10 zones)','Solar (3 plants)','Load','Price'])
    ax.set_ylabel('Mean zone pinball skill')
    ax.set_ylim(-.23,.59)
    ax.axhline(0,color='#555555',lw=.8)
    ax.grid(axis='y',color='#E8E8E8',lw=.5)
    ax.set_axisbelow(True)
    ax.text(-.07,1.04,'a',transform=ax.transAxes,fontsize=10,fontweight='bold')
    ax.set_title('All four tracks',fontsize=9,loc='left',pad=8)
    for axis,track,letter,title in [(aw,'wind','b','Wind: all ten zones'),(az,'solar','c','Solar: all three plants')]:
        for i,m in enumerate(MODELS):
            sub=data[(data.panel=='zone')&(data.track==track)&(data.model==m)].sort_values('zone')
            x=sub.zone.to_numpy()+(i-1.5)*.14
            axis.errorbar(x,sub['mean'],yerr=sub.sd if i<2 else None,
                          fmt=MARKERS[i],markersize=3.4,color=C[m],ecolor='#222222',
                          elinewidth=.8,capsize=2.2,capthick=.8,linestyle='none',zorder=3,barsabove=True)
        nz=10 if track=='wind' else 3
        axis.set_xticks(range(1,nz+1));axis.set_xlim(.5,nz+.5)
        axis.set_xlabel('Zone' if track=='wind' else 'Plant')
        axis.set_ylim(-.56,.52);axis.axhline(0,color='#555555',lw=.8)
        axis.grid(axis='y',color='#E8E8E8',lw=.5);axis.set_axisbelow(True)
        axis.set_title(title,fontsize=9,loc='left',pad=8)
        axis.text(-.155,1.04,letter,transform=axis.transAxes,fontsize=10,fontweight='bold')
    aw.set_ylabel('Zone pinball skill')
    handles=[Line2D([],[],marker=mk,color=C[m],ls='none',markersize=4,label=lab)
             for m,mk,lab in zip(MODELS,MARKERS,NAMES)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.945),
               ncol=4,fontsize=7.5,columnspacing=1.1,handletextpad=.4)
    fig.text(.5,.98,'GEFCom2014 probabilistic evaluation',ha='center',fontsize=10,fontweight='bold')
    fig.text(.52,.080,'T5: five fresh CPU seeds, mean ± sample SD (some bars narrower than markers).',
             ha='center',fontsize=7.5)
    fig.text(.52,.048,'Fixed-head models: archived runs · † TimesFM load was exposed in pretraining.',
             ha='center',fontsize=7.5)
    fig.text(.52,.016,'Skill relative to climatological quantiles; zero indicates equal pinball loss.',
             ha='center',fontsize=7.5)
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/'Figure_10.alignment.json',
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    (PREVIEW/'Figure_10.metadata.json').write_text(json.dumps({
        'tracks':TRACKS,'models':MODELS,'wind_zones':10,'T5_seeds':[42,1,2,3,4],
        'T5_uncertainty':'sample SD across 5 fresh CPU runs; no standard error or ensemble',
        'aggregate':'unweighted arithmetic mean of per-zone skill within each seed',
        'fixed_heads':'archived per-zone predictions, complete recomputed denominators',
        'dagger':'TimesFM 2.5 load pretraining exposure; not applied to other tracks',
        'source_rows':len(data),'plotted_aggregate_cells':16,'plotted_zone_cells':52
    },indent=2),encoding='utf-8')
    save(fig,'Figure_10')
if __name__=='__main__':main()

