"""Figure 6: archived wind results, with the complete ten-zone denominator."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from figstyle import C, ROOT, PREVIEW, W_FULL, apply_style, master, save

sys.path.insert(0, str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

TSFMS = ['chronos-small','chronos-base','bolt-small','bolt-base','timesfm25']
LABELS = ['Chronos-T5-small','Chronos-T5-base','Chronos-Bolt-small','Chronos-Bolt-base','TimesFM 2.5']
GROUPS = [('wind',2024,'Elia offshore\n2024'),('wind',2025,'Elia offshore\n2025'),
          ('wind_total',2024,'Elia total\n2024'),('wind_total',2025,'Elia total\n2025'),
          ('aemo_wind',2024,'AEMO farm\n2024'),('aemo_wind',2025,'AEMO farm\n2025')]
BEST_STAT = {'wind':'mstl-autoarima','wind_total':'mstl-autoarima','aemo_wind':'climatology'}

def main():
    apply_style(8)
    df=master()
    df=df[(df.variant=='raw')&(df.ctx==168)]
    fig,(ax,axp)=plt.subplots(1,2,figsize=(W_FULL,115/25.4),
        gridspec_kw={'width_ratios':[2.6,1],'wspace':.43,'left':.10,'right':.98,'bottom':.25,'top':.76})
    x=np.arange(len(GROUPS));w=.15;source=[]
    for k,m in enumerate(TSFMS):
        vals=[]
        for j,(t,y,_) in enumerate(GROUPS):
            r=df[(df.model==m)&(df.task==t)&(df.year==y)].iloc[0]
            vals.append(r.skill)
            source.append(dict(panel='deterministic',model=m,task=t,year=y,zone=np.nan,skill=r.skill,dm_p=r.dm_p))
            if r.dm_p<.01:
                baseline=df[(df.model==BEST_STAT[t])&(df.task==t)&(df.year==y)].skill.iloc[0]
                ax.text(j+(k-2)*w,max(r.skill,baseline)+.012,'*',ha='center',va='bottom',fontsize=7)
        ax.bar(x+(k-2)*w,vals,width=w*.92,color=C[m],edgecolor='white',linewidth=.4,label=LABELS[k])
    for j,(t,y,_) in enumerate(GROUPS):
        r=df[(df.model==BEST_STAT[t])&(df.task==t)&(df.year==y)].iloc[0]
        ax.plot([j-.38,j+.38],[r.skill]*2,color='#4D4D4D',lw=1.1,ls=(0,(4,2)),label='Best statistical baseline' if j==0 else None)
        source.append(dict(panel='statistical',model=BEST_STAT[t],task=t,year=y,zone=np.nan,skill=r.skill,dm_p=r.dm_p))
    ax.axhline(0,color='#272727',lw=.9)
    ax.set_xticks(x,[g[2] for g in GROUPS],fontsize=7)
    ax.set_ylabel('Skill vs. 24-h persistence')
    ax.set_ylim(-.02,.40)
    ax.set_title('Archived point forecasts',fontsize=8,pad=10)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.53,.97),fontsize=7.5,columnspacing=1.2,handlelength=1.6)
    pr=pd.read_csv(ROOT/'revision/results/e5_gefcom_recomputed.csv')
    pr=pr[pr.track=='wind']
    models=['chronos-small','chronos-base','bolt-small','timesfm25']
    rng=np.random.default_rng(0)
    for k,m in enumerate(models):
        sub=pr[pr.model==m].sort_values('zone')
        assert sub.zone.tolist()==list(range(1,11)) and sub.pinball_skill.notna().all()
        z=sub.pinball_skill.to_numpy()
        axp.scatter(k+rng.uniform(-.10,.10,len(z)),z,s=12,color=C[m],alpha=.85,linewidths=0)
        axp.plot([k-.22,k+.22],[z.mean()]*2,color='#272727',lw=1.2)
        for r in sub.itertuples():
            source.append(dict(panel='probabilistic',model=m,task='wind',year=np.nan,zone=r.zone,skill=r.pinball_skill,dm_p=np.nan))
    axp.axhline(0,color='#272727',lw=.9)
    axp.set_xticks(range(4),['T5-S','T5-B','Bolt-S','TFM'],fontsize=7)
    axp.set_ylabel('Pinball skill')
    axp.set_title('GEFCom wind: 10 zones',fontsize=8,pad=10)
    for label,axis in zip('ab',(ax,axp)):
        axis.text(-27/(axis.get_position().width*W_FULL*72),1.045,label,transform=axis.transAxes,fontsize=10,fontweight='bold',va='bottom')
    fig.text(.5,.125,'Archived predictions (Chronos-T5 seed 42); b uses all 10 zones with corrected baselines.',ha='center',fontsize=7.5)
    fig.text(.5,.075,'a: * unadjusted DM p < 0.01 vs. persistence.  b: dots = zones; black bars = mean across zones.',ha='center',fontsize=7.5)
    pd.DataFrame(source).to_csv(PREVIEW/'Figure_6_source.csv',index=False)
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/'Figure_6.alignment.json',tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True,
        exemptions=[{'panels':['a','b'],'checks':['panel-width'],'reason':'Six grouped series/year comparisons need more width than four zone distributions.'}])
    save(fig,'Figure_6')

if __name__=='__main__':main()
