"""Compiled Fig. 13. Annual winners among nine. Only LSTM bars carry seed SDs."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import C, RESULTS, PREVIEW, ROOT, W_FULL, apply_style, master, save
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

def main():
    apply_style(8)
    data=ROOT/'revision/results/ER1/supplement/supplement_data'
    lc=pd.read_csv(data/'lstm_learning_curve.csv').query('train_months==36')
    df=pd.read_csv(data/'point_seed.csv')
    base=pd.read_csv(ROOT/'revision/results/T15/B/tables/baselines_unclipped.csv').query('model=="mstl-autoarima"')
    annual=[];seeds=[]
    for task,g in lc.groupby('series'):
        paired=g.pivot(index='seed',columns='year',values='skill')
        assert paired.index.tolist()==[1,2,3,4,42] and paired.columns.tolist()==[2024,2025] and not paired.isna().any().any()
        for i,r in paired.iterrows():
            seeds.append([task,i,r[2024],r[2025],r.mean()])
        for year in (2024,2025):
            per=df[(df.series==task)&(df.year==year)].groupby('model').agg(skill=('skill','mean'),rmse=('rmse','mean'),n=('seed','nunique'))
            assert len(per)==9 and per.n.sum()==25
            choice=per.rmse.idxmin()
            assert choice==per.skill.idxmax()
            annual.append([task,year,paired[year].mean(),choice,per.at[choice,'skill'],base[(base.series==task)&(base.year==year)].skill.item()])
    seed=pd.DataFrame(seeds,columns=['series','seed','skill_2024','skill_2025','two_year_mean'])
    ref=pd.DataFrame(annual,columns=['series','year','lstm_mean','winner','best_nine','mstl'])
    for tag,table in [('year',ref),('seed',seed)]:table.to_csv(PREVIEW/f'Figure_12_{tag}.csv',index=False)
    fig,(a,b)=plt.subplots(1,2,figsize=(W_FULL,115/25.4))
    fig.subplots_adjust(left=.09,right=.98,bottom=.32,top=.90,wspace=.33)
    tasks=['solar','wind','wind_total','load']
    x=np.arange(4);w=.25
    source=[]
    groups=[('lstm_mean','UnivarLSTM (36 months)',C['univarlstm']),
            ('best_nine','Best of nine TSFMs by year',C['bolt-base']),
            ('mstl','MSTL+AutoARIMA',C['mstl-autoarima'])]
    for k,(key,label,color) in enumerate(groups):
        vals=ref.groupby('series')[key].mean().loc[tasks]
        sd=seed.groupby('series').two_year_mean.std(ddof=1).loc[tasks] if k==0 else None
        if k==0:np.testing.assert_allclose(vals,seed.groupby('series').two_year_mean.mean().loc[tasks])
        for task in tasks:
            source.append(dict(series=task,group=key,skill_mean_2024_2025=vals[task],seed_sd=sd[task] if k==0 else None))
        a.bar(x+(k-1)*w,vals,width=w*.9,color=color,edgecolor='white',linewidth=.4,label=label,
              yerr=sd,error_kw={'ecolor':'#302B28','elinewidth':.85,'capsize':2.9,'capthick':.85,'zorder':5})
    pd.DataFrame(source).to_csv(PREVIEW/'Figure_12_local_source.csv',index=False)
    a.axhline(0,color='#333333',lw=.8)
    a.set_xticks(x,['Solar','Offshore\nwind','Total\nwind','Load'])
    a.set_ylabel('Skill vs. 24-h persistence')
    a.set_ylim(-.03,.60)
    a.set_title('Mean skill in 2024–2025',fontsize=9,loc='left',pad=9)
    a.legend(loc='upper left',bbox_to_anchor=(-.02,-.19),fontsize=7.5)
    a.text(-.15,1.04,'a',transform=a.transAxes,fontsize=10,fontweight='bold')
    fs=pd.read_csv(RESULTS/'summary_fewshot_2024.csv')
    assert len(fs)==36 and int((fs.improvement_pct<0).sum())==32
    fs.to_csv(PREVIEW/'Figure_12_fewshot_source.csv',index=False)
    task_color={'solar':'#C7740D','wind':'#187E87','load':'#9A4D8E'}
    styles={'chronos-small':'-','bolt-small':'--','timesfm25':':'}
    for (m,t),g in fs.groupby(['model','task']):
        g=g.sort_values('K')
        assert g.K.tolist()==[1,3,7,30]
        b.plot(range(4),g.improvement_pct,color=task_color[t],ls=styles[m],lw=1.1,marker='o',ms=3)
    lo=min(-5,float(fs.improvement_pct.min())*1.3);hi=max(12,float(fs.improvement_pct.max())+7)
    b.axhspan(lo,0,color='#FBEAE8',zorder=0)
    b.axhline(0,color='#333333',lw=.8)
    b.set_xticks(range(4),['1','3','7','30'])
    b.set_yscale('symlog',linthresh=10,linscale=1)
    b.set(xlabel='Adaptation window (days)',ylabel='RMSE improvement over zero-shot (%)',ylim=(lo,hi))
    b.set_yticks([-1000,-100,-10,0,10],['−1000','−100','−10','0','10'])
    b.minorticks_off()
    worst=fs.loc[fs.improvement_pct.idxmin()]
    b.annotate(f'{worst.improvement_pct:.0f}%',xy=(0,worst.improvement_pct),
               xytext=(13,0),textcoords='offset points',fontsize=7.5,va='center')
    b.set_title('Few-shot correction: 32/36 worse',fontsize=9,loc='left',pad=9)
    handles=[Line2D([],[],color=c,lw=1.2,label=t.capitalize()) for t,c in task_color.items()]
    handles += [Line2D([],[],color='#444444',ls=ls,lw=1.2,label=lab)
                for (m,ls),lab in zip(styles.items(),['T5-small','Bolt-small','TimesFM 2.5'])]
    b.legend(handles=handles,loc='upper left',bbox_to_anchor=(-.02,-.19),ncol=2,fontsize=7.5,
             columnspacing=.9,handlelength=1.6)
    b.text(-.15,1.04,'b',transform=b.transAxes,fontsize=10,fontweight='bold')
    fig.text(.5,.055,'For each of five UnivarLSTM seeds, we averaged both years. Whiskers show ±1 sample SD across seeds.',
             ha='center',fontsize=7.5)
    fig.text(.5,.022,'Panel b shows all 36 corrections in 2024. The symmetric log scale is linear within ±10%.',
             ha='center',fontsize=7.5)
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/'Figure_12.alignment.json',
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    save(fig,'Figure_12',metadata={'seed_sd':'sample SD over five paired two-year means','tsfm':'min mean RMSE by series and year among nine','fewshot':36,'worse':32})

if __name__=='__main__':main()
