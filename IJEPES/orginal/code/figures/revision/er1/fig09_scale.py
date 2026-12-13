"""T15 adaptation: paired scale effects, not universal scale neutrality."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import *
FAMILIES=['Chronos_T5','Chronos_Bolt','MOIRAI']
FC=['#0F4D92','#2B8A94','#76571C']

def main():
    apply_style(8); p=frame('scale_point_seed'); q=frame('scale_probability_seed')
    series=['solar','wind','wind_total','load','aemo_wind','dkasc_solar'];tracks=['wind','solar','load','price']; rows=[]
    fig,axes=plt.subplots(1,2,figsize=(W_FULL,115/25.4),gridspec_kw={'left':.185,'right':.98,'top':.75,'bottom':.25,'wspace':.42})
    for k,f in enumerate(FAMILIES):
        for j,s in enumerate(series):
            d=p[(p.family==f)&(p.series==s)].groupby('seed').delta_skill_base_minus_small.mean()
            assert len(d)==(1 if f=='Chronos_Bolt' else 5)
            mean=d.mean();sd=d.std(ddof=1)
            axes[0].errorbar(mean,j+(k-1)*.22,xerr=sd if len(d)>1 else None,fmt=['o','s','D'][k],color=FC[k],ms=4,capsize=2)
            rows.append(dict(panel='point',family=f,task=s,mean=mean,sd=sd,n_seeds=len(d),aggregation='years within seed, then seeds'))
        for j,t in enumerate(tracks):
            d=q[(q.family==f)&(q.track==t)].set_index('seed').delta_pinball_skill_base_minus_small
            assert len(d)==(1 if f=='Chronos_Bolt' else 5)
            mean=d.mean();sd=d.std(ddof=1)
            axes[1].errorbar(mean,j+(k-1)*.22,xerr=sd if len(d)>1 else None,fmt=['o','s','D'][k],color=FC[k],ms=4,capsize=2)
            rows.append(dict(panel='probability',family=f,task=t,mean=mean,sd=sd,n_seeds=len(d)))
    axes[0].set(yticks=range(6),yticklabels=[('Elia '+TASK_LABEL[s].lower() if i<4 else TASK_LABEL[s]) for i,s in enumerate(series)],title='Point forecasts',xlabel='Base − small point skill')
    axes[1].set(yticks=range(4),yticklabels=[t.title() for t in tracks],title='GEFCom probabilistic forecasts',xlabel='Base − small pinball skill')
    for ax,l in zip(axes,'ab'):
        ax.invert_yaxis();ax.axvline(0,color='#555555',lw=.9);ax.grid(axis='x',lw=.5,color='#E8E8E8');ax.set_axisbelow(True);panel_label(ax,l)
    fig.legend(handles=[Line2D([],[],marker=mk,ls='none',color=c,label=lab) for mk,c,lab in zip(['o','s','D'],FC,['Chronos-T5: 46.15 → 201.37M','Chronos-Bolt: 47.72 → 205.29M','MOIRAI: 13.83 → 91.36M'])],loc='upper center',bbox_to_anchor=(.54,.97),ncol=1,fontsize=7.5,labelspacing=.6)
    fig.text(.53,.13,'T5 and MOIRAI show paired mean differences ± sample SD across five seeds.',ha='center',fontsize=7.3)
    fig.text(.53,.08,'Point scores average years within seeds. DKASC covers 2025 only. Bolt uses one run.',ha='center',fontsize=7.3)
    fig.text(.53,.03,'Positive differences favor the larger checkpoint.',ha='center',fontsize=7.3)
    source('Figure_9',pd.DataFrame(rows));save(fig,'Figure_9',axes=axes,metadata={'paired_point_groups':18,'paired_probability_groups':12,'integration':'full-width figure* required'})
if __name__=='__main__':main()
