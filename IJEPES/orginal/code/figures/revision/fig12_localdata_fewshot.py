"""Figure 12: archived local-model comparison and all 36 few-shot outcomes.

Kept separate from the new E4 five-seed learning curve. No archived point is
replaced by a new-run result, and no outcome is clipped for display.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import C, RESULTS, PREVIEW, W_FULL, apply_style, master, save
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

def main():
    apply_style(8)
    df=master();df=df[(df.variant=='raw')&(df.ctx==168)]
    fig,(a,b)=plt.subplots(1,2,figsize=(W_FULL,115/25.4))
    fig.subplots_adjust(left=.09,right=.98,bottom=.32,top=.85,wspace=.33)
    tasks=['solar','wind','wind_total','load']
    x=np.arange(4);w=.25
    source=[]
    groups=[('univarlstm','UnivarLSTM (0.2M)',C['univarlstm']),
            ('best_tsfm','Best archived TSFM',C['bolt-base']),
            ('mstl-autoarima','MSTL+AutoARIMA',C['mstl-autoarima'])]
    for k,(key,label,color) in enumerate(groups):
        vals=[]
        for task in tasks:
            if key=='best_tsfm':
                sub=df[(df.task==task)&df.model.isin(['chronos-small','chronos-base','bolt-small','bolt-base','timesfm25'])]
                averaged=sub.groupby('model').skill.mean()
                chosen=averaged.idxmax();value=averaged.max()
            else:
                chosen=key;value=df[(df.task==task)&(df.model==key)].skill.mean()
            vals.append(value);source.append(dict(task=task,group=key,chosen_model=chosen,skill_mean_2024_2025=value))
        a.bar(x+(k-1)*w,vals,width=w*.9,color=color,edgecolor='white',linewidth=.4,label=label)
    pd.DataFrame(source).to_csv(PREVIEW/'Figure_12_local_source.csv',index=False)
    a.axhline(0,color='#333333',lw=.8)
    a.set_xticks(x,['Solar','Offshore\nwind','Total\nwind','Load'])
    a.set_ylabel('Skill vs. 24-h persistence')
    a.set_ylim(-.03,.60)
    a.set_title('Archived local comparison',fontsize=9,loc='left',pad=9)
    a.legend(loc='upper left',bbox_to_anchor=(-.02,-.22),fontsize=7.5)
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
    b.legend(handles=handles,loc='upper left',bbox_to_anchor=(-.02,-.22),ncol=2,fontsize=7.5,
             columnspacing=.9,handlelength=1.6)
    b.text(-.15,1.04,'b',transform=b.transAxes,fontsize=10,fontweight='bold')
    fig.text(.5,.96,'Local training and post-hoc correction in the archived benchmark',
             ha='center',fontsize=10,fontweight='bold')
    fig.text(.5,.055,'a: mean of 2024/2025; original 3-year local training + 2023 validation; T5 seed 42.',
             ha='center',fontsize=7.5)
    fig.text(.5,.022,'b: all 36 archived 2024 corrections; symlog axis, linear within ±10%. Separate from new E4 curves.',
             ha='center',fontsize=7.5)
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/'Figure_12.alignment.json',
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    (PREVIEW/'Figure_12.metadata.json').write_text(json.dumps({
        'local_protocol':'Archived original 3-year local model; no five-seed E4 substitution',
        'best_Tsfm_selection':'highest two-year mean skill among 5 archived TSFMs',
        'fewshot_total':36,'fewshot_worse':32,'fewshot_plot_limits':[lo,hi],
        'fewshot_scale':'symlog, linthresh=10, linscale=1; ticks show actual percent',
        'fewshot_min':float(fs.improvement_pct.min()),'fewshot_max':float(fs.improvement_pct.max())
    },indent=2),encoding='utf-8')
    save(fig,'Figure_12')
if __name__=='__main__':main()

