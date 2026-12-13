"""T15 adaptation: rearranged interval diagnostics, distinct from raw scores."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from figstyle import *

def main():
    apply_style(8);df=frame('gefcom_track_summary');rows=[]
    fig,axes=plt.subplots(2,2,figsize=(W_FULL,165/25.4),gridspec_kw={'left':.11,'right':.97,'top':.80,'bottom':.17,'hspace':.55,'wspace':.32})
    legend(fig,.99)
    for col,track in enumerate(['wind','solar']):
        for k,m in enumerate(MODELS):
            r=df[(df.model==m)&(df.track==track)].iloc[0]
            for row,metric in enumerate(['coverage','width']):
                ax=axes[row,col]
                for j,level in enumerate([50,80]):
                    v=getattr(r,f'{metric}{level}_rearranged_mean');sd=getattr(r,f'{metric}{level}_rearranged_sd')
                    if m=='timesfm25':assert pd.isna(v)
                    else:
                        assert np.isfinite(v)
                        ax.errorbar(j+(k-4)*.078,v,yerr=sd if m in STOCHASTIC else None,fmt=MARKER[m],color=C[m],ms=3.8,capsize=1.6,elinewidth=.8)
                    rows.append(dict(model=m,track=track,metric=metric,level=level,mean=v,sd=sd,n_seeds=r.n_seeds,postprocessing='monotone rearrangement; diagnostics only'))
        for row,metric in enumerate(['coverage','width']):
            ax=axes[row,col];ax.set(xticks=[0,1],xticklabels=['50% interval','80% interval'],xlim=(-.52,1.52));ax.grid(axis='y',color='#E8E8E8',lw=.5);ax.set_axisbelow(True);panel_label(ax,'abcd'[row*2+col])
            if row==0:
                ax.set(title=track.title()+' (all hours)',ylim=(0,1.05));ax.yaxis.set_major_formatter(PercentFormatter(1))
                for j,nominal in enumerate([.5,.8]):ax.plot([j-.43,j+.43],[nominal]*2,'--',color='#555555',lw=.8)
            else:ax.set_ylim(bottom=0)
    axes[0,0].set_ylabel('Empirical coverage');axes[1,0].set_ylabel('Mean interval width\n(normalized target units)')
    fig.text(.54,.10,'TimesFM 2.5: NA (archived quantiles unavailable). Dashed = nominal coverage.',ha='center',fontsize=7.2)
    fig.text(.54,.065,'Monotone rearrangement is diagnostic only; raw pinball scores are unchanged.',ha='center',fontsize=7.2)
    fig.text(.54,.030,'Zone means, then seed mean ± SD. Solar includes fixed-zero nighttime hours.',ha='center',fontsize=7.2)
    source('Figure_14',pd.DataFrame(rows));save(fig,'Figure_14',axes=axes.ravel(),metadata={'diagnostic_cells':72,'TimesFM_NA':8,'solar_scope':'all hours including nighttime'})
if __name__=='__main__':main()
