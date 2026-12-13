"""Figure 7: archived normalization sensitivity; Bolt difference is measured."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from figstyle import C, W_COL, PREVIEW, apply_style, master, save
sys.path.insert(0, str(Path.home() / '.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment
TASKS = ['solar','wind','wind_total','load']
def main():
    apply_style(8)
    df=master()
    rows=[]
    for model in ['chronos-small','chronos-base']:
        for task in TASKS:
            for year in [2024,2025]:
                r=df[(df.model==model)&(df.task==task)&(df.year==year)&(df.ctx==168)]
                raw=r[r.variant=='raw'].skill.iloc[0]
                inn=r[r.variant=='instnorm'].skill.iloc[0]
                rows.append(dict(model=model,task=task,year=year,raw_skill=raw,
                                 instnorm_skill=inn,delta_skill=inn-raw))
    data=pd.DataFrame(rows); data.to_csv(PREVIEW/'Figure_7_source.csv',index=False)
    fig,ax=plt.subplots(figsize=(W_COL,112/25.4))
    fig.subplots_adjust(left=.18,right=.98,bottom=.29,top=.79)
    x=np.arange(4); w=.34
    for k,m in enumerate(['chronos-small','chronos-base']):
        d24=[data[(data.model==m)&(data.task==t)&(data.year==2024)].delta_skill.iloc[0] for t in TASKS]
        d25=[data[(data.model==m)&(data.task==t)&(data.year==2025)].delta_skill.iloc[0] for t in TASKS]
        xs=x+(k-.5)*w
        ax.bar(xs,d24,width=w*.9,color=C[m],edgecolor='white',linewidth=.4)
        ax.scatter(xs,d25,marker='o',s=18,facecolor='white',edgecolor='#222222',linewidth=.8,zorder=4)
    ax.axhline(0,color='#333333',lw=.8)
    ax.set_xticks(x,['Solar','Offshore\nwind','Total\nwind','Load'])
    ax.set_ylabel('Δ skill (InstNorm − raw)')
    ax.set_ylim(-.68,.15)
    handles=[Patch(facecolor=C['chronos-small'],label='T5-small: 2024'),
             Patch(facecolor=C['chronos-base'],label='T5-base: 2024'),
             Line2D([],[],marker='o',linestyle='none',markerfacecolor='white',
                    markeredgecolor='#222222',markersize=4,label='2025 (both models)')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,.91),fontsize=7.5,
               ncol=1,labelspacing=.3,handlelength=1.7)
    fig.text(.5,.97,'Per-window normalization on Elia',ha='center',fontsize=9,fontweight='bold')
    fig.text(.53,.16,'Bolt: near-identical outputs\n(max Δ = 0.002 MW, measured).',
             ha='center',va='center',fontsize=8,color='#225F32')
    fig.text(.53,.065,'Archived runs; not a universal\naffine-invariance claim for TSFMs.',
             ha='center',va='center',fontsize=7.5)
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/'Figure_7.alignment.json',
                                      tolerance_pt=1.5,strict=True)
    save(fig,'Figure_7')
if __name__=='__main__':main()

