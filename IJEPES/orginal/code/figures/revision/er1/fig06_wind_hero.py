"""T15 adaptation: complete nine-checkpoint wind comparison."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from figstyle import *

def main():
    apply_style(8)
    point=frame('point_summary'); zone=frame('gefcom_zone_summary'); track=frame('gefcom_track_summary'); b=baselines()
    groups=[('wind',2024,'Elia offshore\n2024'),('wind',2025,'Elia offshore\n2025'),('wind_total',2024,'Elia total\n2024'),('wind_total',2025,'Elia total\n2025'),('aemo_wind',2024,'AEMO wind\n2024'),('aemo_wind',2025,'AEMO wind\n2025')]
    fig,axes=plt.subplots(2,1,figsize=(W_FULL,158/25.4),gridspec_kw={'left':.11,'right':.98,'top':.79,'bottom':.14,'hspace':.60})
    legend(fig,.98); rows=[]
    for k,m in enumerate(MODELS):
        for j,(s,y,_) in enumerate(groups):
            r=point[(point.model==m)&(point.series==s)&(point.year==y)].iloc[0]
            axes[0].errorbar(j+(k-4)*.085,r.skill_mean,yerr=r.skill_sd if r.n_seeds==5 else None,fmt=MARKER[m],color=C[m],ms=3.6,capsize=1.6,elinewidth=.8)
            rows.append(dict(panel='point',model=m,series=s,year=y,mean=r.skill_mean,sd=r.skill_sd,n_seeds=r.n_seeds))
        z=zone[(zone.model==m)&(zone.track=='wind')].sort_values('zone')
        assert z.zone.tolist()==list(range(1,11))
        axes[1].scatter(k+np.linspace(-.18,.18,10),z.pinball_skill_mean,s=15,color=C[m],marker=MARKER[m],alpha=.8,linewidths=.4)
        r=track[(track.model==m)&(track.track=='wind')].iloc[0]
        axes[1].errorbar(k,r.pinball_skill_mean,yerr=r.pinball_skill_sd if r.n_seeds==5 else None,fmt='_',ms=16,color='#222222',capsize=4,elinewidth=1.3,zorder=5)
        rows.extend(dict(panel='zone',model=m,zone=q.zone,mean=q.pinball_skill_mean,sd=q.pinball_skill_sd,n_seeds=q.n_seeds) for q in z.itertuples())
        rows.append(dict(panel='track',model=m,mean=r.pinball_skill_mean,sd=r.pinball_skill_sd,n_seeds=r.n_seeds))
    for j,(s,y,_) in enumerate(groups):
        q=b[(b.series==s)&(b.year==y)&(b.model.isin(['mstl-autoarima','climatology','seasonal-naive-168h']))].sort_values('skill',ascending=False).iloc[0]
        axes[0].plot([j-.41,j+.41],[q.skill]*2,ls='--',color='#444444',lw=1)
        rows.append(dict(panel='statistical',model=q.model,series=s,year=y,mean=q.skill))
    axes[0].set(xticks=np.arange(6),xticklabels=[g[2] for g in groups],ylabel='Skill vs. 24-h persistence',title='Wind point forecasts across systems')
    axes[1].set(xticks=np.arange(9),xticklabels=[SHORT[m] for m in MODELS],ylabel='Pinball skill',title='GEFCom wind: all ten zones')
    for ax,l in zip(axes,'ab'):
        ax.axhline(0,color='#555555',lw=.7);ax.grid(axis='y',color='#E8E8E8',lw=.5);ax.set_axisbelow(True);panel_label(ax,l)
    fig.text(.54,.065,'Dashed segments show the best statistical baseline (MSTL+AutoARIMA).',ha='center',fontsize=7.5)
    fig.text(.54,.032,'Points show zone means. Black bars show track means ± seed SD for T5 and MOIRAI.',ha='center',fontsize=7.5)
    source('Figure_6',pd.DataFrame(rows));save(fig,'Figure_6',axes=axes,metadata={'point_cells':54,'zone_cells':90,'track_cells':9,'statistical_cells':6})
if __name__=='__main__':main()
