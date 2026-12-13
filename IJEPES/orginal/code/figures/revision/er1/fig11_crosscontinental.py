"""T15 adaptation: Australian transfer, with MOIRAI failures retained."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from figstyle import *

def main():
    apply_style(8);df=frame('point_summary');b=baselines();models=MODELS+['seasonal-naive-168h','climatology','mstl-autoarima','physics-ghi'];rows=[]
    fig,axes=plt.subplots(1,3,figsize=(W_FULL,145/25.4),sharey=True,gridspec_kw={'left':.24,'right':.98,'top':.84,'bottom':.21,'wspace':.22})
    for a,(s,y,title) in enumerate([('dkasc_solar',2025,'DKASC solar\n2025'),('aemo_wind',2024,'AEMO wind\n2024'),('aemo_wind',2025,'AEMO wind\n2025')]):
        ax=axes[a]
        for j,m in enumerate(models):
            if m in MODELS:
                r=df[(df.model==m)&(df.series==s)&(df.year==y)].iloc[0];mean=r.skill_mean;sd=r.skill_sd;n=r.n_seeds
            else:
                sub=b[(b.model==m)&(b.series==s)&(b.year==y)];mean=sub.skill.iloc[0] if len(sub) else np.nan;sd=np.nan;n=1
            if np.isfinite(mean):ax.errorbar(mean,j,xerr=sd if n==5 else None,fmt=MARKER.get(m,'s'),ms=5,color=C[m],capsize=2,elinewidth=.9)
            else:ax.text(.68,j,'n/a',ha='center',va='center',transform=ax.get_yaxis_transform(),fontsize=7,color='#777777')
            rows.append(dict(model=m,series=s,year=y,mean=mean,sd=sd,n_seeds=n))
        ax.axvline(0,color='#555555',lw=.8);ax.axhline(8.5,color='#BBBBBB',lw=.7);ax.set(title=title,xlabel='Skill vs. persistence');ax.grid(axis='x',color='#E8E8E8',lw=.5);ax.set_axisbelow(True);ax.set_ylim(12.6,-.7);panel_label(ax,'abc'[a])
    axes[0].set_yticks(range(len(models)),[LABEL[m] for m in models]);axes[0].set_xlim(-.63,.23)
    for ax in axes[1:]:ax.set_xlim(-.23,.31)
    fig.text(.59,.11,'Seven checkpoints beat persistence on DKASC. MSTL beats persistence in both AEMO years.',ha='center',fontsize=7.3)
    fig.text(.59,.065,'T5 / MOIRAI: five-seed mean ± sample SD. Other checkpoints: one run.',ha='center',fontsize=7.3)
    fig.text(.59,.022,'The GHI reference applies only to solar. Error bars show seed variation.',ha='center',fontsize=7.3)
    source('Figure_11',pd.DataFrame(rows));save(fig,'Figure_11',axes=axes,metadata={'TSFM_cells':27,'baseline_or_na_cells':12})
if __name__=='__main__':main()
