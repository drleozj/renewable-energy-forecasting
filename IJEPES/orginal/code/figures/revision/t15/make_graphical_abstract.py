"""T15 deterministic vector adaptation: data, mechanisms and qualified findings."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle,Ellipse
from figstyle import *

def box(ax,x,y,w,h,text,face,edge,fs=7.4,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.004,rounding_size=.012',facecolor=face,edgecolor=edge,lw=.8))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,linespacing=1.5,fontweight='bold' if bold else 'normal',color='#263747')
def main():
    apply_style(8);fig,ax=plt.subplots(figsize=(W_FULL,105/25.4));fig.subplots_adjust(left=0,right=1,bottom=0,top=1);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.5,.952,'Zero-shot time-series foundation models for energy forecasting',ha='center',fontsize=10,fontweight='bold',color='#16324A')
    ax.text(.5,.90,'A multi-region benchmark · matched 168-h context / 24-h horizon',ha='center',fontsize=8,color='#56616B')
    for x,t in [(.17,'DATA'),(.5,'9 CHECKPOINTS'),(.83,'FINDINGS')]:ax.text(x,.82,t,ha='center',fontsize=8.5,fontweight='bold',color='#56616B')
    # Original globe motif retained as explicitly schematic vector geometry.
    cx,cy=.17,.65;rx,ry=.082,.13
    globe=Ellipse((cx,cy),2*rx,2*ry,facecolor='#E8F2FB',edgecolor='#0F4D92',lw=1.2);ax.add_patch(globe)
    for f in [.4,.75]:ax.add_patch(Ellipse((cx,cy),2*rx*f,2*ry,fill=False,edgecolor='#7FA8D4',lw=.7))
    for f in [.4,.75]:ax.add_patch(Ellipse((cx,cy),2*rx,2*ry*f,fill=False,edgecolor='#7FA8D4',lw=.7))
    box(ax,.03,.22,.28,.27,'Belgium + Australia\n6 point-forecast series\nGEFCom: 4 probabilistic tracks\nCommon baselines and windows','#F4F8FC','#7FA8D4')
    box(ax,.36,.62,.28,.14,'Token sampling\nChronos-T5 small / base','#EDF3FA','#0F4D92')
    box(ax,.36,.405,.28,.18,'Quantile heads\nChronos-Bolt small / base\nTimesFM 2.5 · Chronos-2 · TiRex','#EEF7F6','#2B8A94')
    box(ax,.36,.22,.28,.145,'Mixture + sampling\nMOIRAI 1.1-R small / base','#FAF4E9','#76571C')
    box(ax,.69,.61,.28,.15,'96/99 positive point-skill means\nDKASC: 7/9 checkpoints\nMOIRAI exceptions retained','#F2F7F1','#3F7F48')
    box(ax,.69,.405,.28,.17,'Quantile heads rank higher\n72/80 track comparisons\n16/16 outside Chronos\nAssociation, not causation','#EEF7F6','#2B8A94')
    box(ax,.69,.22,.28,.145,'Wind: mean crossover at 3–12 months\nTotal wind 2025: 12 months\nMean crossing only; not significant','#FFF5E8','#E28E2C',fs=7)
    for x0,x1 in [(.316,.351),(.646,.681)]:ax.add_patch(FancyArrowPatch((x0,.5),(x1,.5),arrowstyle='-|>',mutation_scale=11,lw=1,color='#62717E'))
    ax.text(.5,.125,'T5 / MOIRAI: five seeds. Known load pretraining exposure: TimesFM / MOIRAI.',ha='center',fontsize=7.2)
    ax.text(.5,.075,'Local learning curves use an additional full validation year; conclusions are benchmark-scoped.',ha='center',fontsize=7.2)
    ax.text(.5,.028,'Schematic vector artwork; all quantitative findings are tied to the reported evaluation data.',ha='center',fontsize=7.2,color='#56616B')
    save(fig,'graphical-abstract',metadata={'nine_checkpoints':9,'positive_point_cells':'96/99','positive_DKASC':'7/9','mechanism':'72/80; outside Chronos 16/16'})
if __name__=='__main__':main()
