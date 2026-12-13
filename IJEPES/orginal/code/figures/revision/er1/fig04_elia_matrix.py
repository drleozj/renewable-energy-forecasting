"""T15 structural adaptation: nine TSFMs, five-seed mean/SD and original comparators."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from figstyle import MODELS,STOCHASTIC,LABEL,W_FULL,apply_style,frame,baselines,source,save
ROWS=['seasonal-naive-168h','climatology','mstl-autoarima']+MODELS+['univarlstm','cnn_lstm','lstm_attn','cnn_lstm_oracle','lstm_attn_oracle']
TASKS=['solar','wind','wind_total','load']
def main():
    apply_style(8)
    points=frame('point_summary');refs=baselines();data=[]
    values=np.full((17,8),np.nan);sd=np.full_like(values,np.nan)
    for i,m in enumerate(ROWS):
        for j,(t,y) in enumerate((t,y) for t in TASKS for y in (2024,2025)):
            d=points if m in MODELS else refs
            sub=d[(d.model==m)&(d.series==t)&(d.year==y)]
            assert len(sub)<=1
            if len(sub):
                r=sub.iloc[0];values[i,j]=r.skill_mean if m in MODELS else r.skill
                if m in STOCHASTIC or m=="univarlstm":
                    assert r.n_seeds==5
                    sd[i,j]=r.skill_sd
            data.append({'model':m,'series':t,'year':y,'skill_mean':values[i,j],'sample_sd':sd[i,j],
                         'scope':'five-seed mean' if m in STOCHASTIC or m=="univarlstm" else 'single recorded run',
                         'alignment':sub.iloc[0].get('alignment','frozen common windows') if len(sub) else 'unavailable'})
    assert np.isfinite(values).all() and np.isfinite(sd).sum()==40
    source('Figure_4',pd.DataFrame(data))
    fig,ax=plt.subplots(figsize=(W_FULL,167/25.4));fig.subplots_adjust(left=.30,right=.88,bottom=.10,top=.94)
    norm=TwoSlopeNorm(vmin=min(-.7,np.nanmin(values)),vcenter=0,vmax=max(.55,np.nanmax(values)))
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#EDEDED')
    im=ax.pcolormesh(np.arange(9)-.5,np.arange(18)-.5,values,cmap=cmap,norm=norm,shading='flat',rasterized=False)
    for i in range(17):
        for j in range(8):
            v=values[i,j]
            text='NA' if np.isnan(v) else f'{v:+.3f}'+(f'\n±{sd[i,j]:.3f}' if np.isfinite(sd[i,j]) else '')
            ax.text(j,i,text,ha='center',va='center',fontsize=7.2,linespacing=1.25,
                    color='white' if np.isfinite(v) and abs(norm(v)-.5)>.30 else '#222222')
    ax.set_ylim(16.5,-.5);ax.set_xticks(range(8),[str(y) for t in TASKS for y in (2024,2025)])
    ax.set_yticks(range(17),[LABEL[m] for m in ROWS]);ax.tick_params(length=0,labelsize=7.5)
    for k,title in enumerate(['Solar','Offshore wind','Total wind','Load']):
        ax.text(2*k+.5,-.82,title,ha='center',va='bottom',fontsize=8,fontweight='bold')
        if k: ax.axvline(2*k-.5,color='white',lw=2)
    for yy in (2.5,11.5):ax.axhline(yy,color='white',lw=2)
    for start,n,name in [(0,3,'Statistical'),(3,9,'TSFM zero-shot'),(12,5,'Local DL')]:
        fig.text(.035,.94-(start+n/2)/17*(.94-.10),name,rotation=90,ha='center',va='center',fontsize=8,fontweight='bold')
    for sp in ax.spines.values():sp.set_visible(False)
    cax=fig.add_axes([.903,.10,.016,.84]);cb=fig.colorbar(im,cax=cax)
    cb.outline.set_visible(False);cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face')
    cb.set_label('Skill vs. 24-h persistence',fontsize=8)
    fig.text(.5,.047,'T5, MOIRAI and UnivarLSTM show the mean ± sample SD across five seeds.',ha='center',fontsize=7.2)
    fig.text(.5,.019,'All scores use the preceding 24 hours without clipping as the persistence reference.',ha='center',fontsize=7.2)
    save(fig,'Figure_4',axes=[ax],metadata={'n_cells':136,'TSFM_cells':72,'sampling':'five seeds; ddof1','baseline_alignment_limit':'four CNN/attention configurations have archived count-level evidence only'})
if __name__=='__main__':main()
