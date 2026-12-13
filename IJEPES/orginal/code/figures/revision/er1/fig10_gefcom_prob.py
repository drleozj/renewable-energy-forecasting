"""T15 adaptation: nine models, complete GEFCom track and zone coverage."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from figstyle import *

def main():
    apply_style(8); t=frame('gefcom_track_summary');z=frame('gefcom_zone_summary');rows=[]
    fig,axes=plt.subplots(3,1,figsize=(W_FULL,205/25.4),gridspec_kw={'left':.11,'right':.98,'top':.84,'bottom':.12,'hspace':.62})
    legend(fig,.99,dagger=True)
    for k,m in enumerate(MODELS):
        for a,task in enumerate([None,'wind','solar']):
            sub=t[t.model==m].set_index('track').loc[['wind','solar','load','price']].reset_index() if task is None else z[(z.model==m)&(z.track==task)].sort_values('zone')
            assert len(sub)==[4,10,3][a]
            x=np.arange(len(sub))+(k-4)*.078
            axes[a].errorbar(x,sub.pinball_skill_mean,yerr=sub.pinball_skill_sd if m in STOCHASTIC else None,fmt=MARKER[m],ms=3.5,color=C[m],capsize=1.3,elinewidth=.7)
            rows.extend(dict(panel=['track','wind_zones','solar_plants'][a],model=m,track=r.track,zone=getattr(r,'zone',0),mean=r.pinball_skill_mean,sd=r.pinball_skill_sd,n_seeds=r.n_seeds) for r in sub.itertuples())
    for a,(ax,title,labels) in enumerate(zip(axes,['All four tracks','Wind: all ten zones','Solar: all three plants'],[['Wind (10 zones)','Solar (3 plants)','Load†','Price'],[str(i) for i in range(1,11)],['1','2','3']])):
        ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Pinball skill',title=title);ax.axhline(0,color='#555555',lw=.7);ax.grid(axis='y',color='#E8E8E8',lw=.5);ax.set_axisbelow(True);panel_label(ax,'abc'[a])
    axes[1].set_xlabel('Zone');axes[2].set_xlabel('Plant')
    fig.text(.54,.065,'T5 and MOIRAI show the mean ± sample SD over five seeds.',ha='center',fontsize=7.3)
    fig.text(.54,.035,'† Known load pretraining exposure: TimesFM 2.5 and both MOIRAI sizes (load only).',ha='center',fontsize=7.3)
    fig.text(.54,.009,'Track values average zones equally within each seed. Zero denotes climatological skill.',ha='center',fontsize=7.3)
    source('Figure_10',pd.DataFrame(rows));save(fig,'Figure_10',axes=axes,metadata={'track_cells':36,'wind_zone_cells':90,'solar_plant_cells':27})
if __name__=='__main__':main()
