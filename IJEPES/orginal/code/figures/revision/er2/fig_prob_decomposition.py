"""Revised figure for submission. rearranged interval diagnostics, distinct from raw scores."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from figstyle import *

def main():
    apply_style(8)
    df=pd.read_csv(FIX/'calibration_seed.csv')
    rows=[]
    fig,axes=plt.subplots(2,3,figsize=(W_FULL,156/25.4),gridspec_kw={'left':.11,'right':.98,'top':.79,'bottom':.165,'hspace':.44,'wspace':.37})
    legend(fig,.99)
    for col,(track,active,label) in enumerate([('wind',False,'Wind · all hours'),('solar',False,'Solar · all hours'),('solar',True,'Solar · active hours')]):
        for row,metric in enumerate(['coverage','width']):
            ax=axes[row,col]
            if row==0:
                ax.set_title(label,pad=8)
                ax.set_ylim(0,1.05)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                for j,level in enumerate([.50,.80]):
                    ax.plot([j-.445,j+.445],[level]*2,'--',color='#545962',lw=.7,zorder=1)
            for j,level in enumerate([50,80]):
                key=('active_hours_' if active else '')+f'{metric}{level}_rearranged'
                for k,m in enumerate(MODELS):
                    g=df[(df.model==m)&(df.track==track)][key]
                    v=g.mean();sd=g.std()
                    assert np.isfinite(v) and len(g)==(5 if m in STOCHASTIC else 1)
                    ax.errorbar(j+(k-4)*.094,v,yerr=sd if len(g)>1 else None,fmt=MARKER[m],color=C[m],ms=3.65,capsize=1.3,elinewidth=.8,markeredgewidth=.65,zorder=3)
                    rows.append(dict(model=m,track=track,active=active,metric=metric,level=level,mean=v,sd=sd,n_seeds=len(g),column=key))
            ax.set(xticks=[0,1],xticklabels=['50%','80%'],xlim=(-.53,1.53))
            if row==1:
                ax.set_ylim(bottom=0)
                ax.set_xlabel('Nominal interval')
            ax.grid(axis='y',color='#E8E8E8',lw=.5)
            ax.set_axisbelow(True)
            ax.text(-.255,1.08,'abcdef'[row*3+col],transform=ax.transAxes,fontweight='bold',fontsize=9)
    axes[0,0].set_ylabel('Empirical coverage')
    axes[1,0].set_ylabel('Mean interval width\n(normalized units)')
    fig.text(.54,.075,'Dashed lines mark nominal coverage. Points show equal-zone means after sorting the deciles.',ha='center',fontsize=7.2)
    fig.text(.54,.045,'Solar active hours exclude slots with zero output on all seven preceding days.',ha='center',fontsize=7.2)
    fig.text(.54,.015,'Bars show seed SD. TimesFM 2.5 deciles were regenerated for calibration.',ha='center',fontsize=7.2)
    source('Figure_14',pd.DataFrame(rows))
    save(fig,'Figure_14',axes=axes.ravel(),metadata={'diagnostic_cells':108,'TimesFM_NA':0})
if __name__=='__main__':main()
