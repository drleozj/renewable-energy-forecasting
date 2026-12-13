"""T15 adaptation of the supplied manuscript style; data and vector QA only."""
from pathlib import Path
import hashlib,inspect,json,subprocess,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
REPO=Path(__file__).resolve().parents[3]
ROOT=REPO.parents[2]
RESULTS=REPO/'data/results_extended'
DATA=ROOT/'revision/results/p2/analysis'
PREVIEW=ROOT/'revision/results/ER1/figures'
OUT=PREVIEW
PREVIEW.mkdir(parents=True,exist_ok=True)
QA=Path.home()/'.codex/skills/nature-figure/scripts'
sys.path.insert(0,str(QA))
from audit_panel_alignment import require_matplotlib_panel_alignment
W_FULL=180/25.4
W_COL=90/25.4
MODELS=['chronos-small','chronos-base','bolt-small','bolt-base','timesfm25','chronos2','tirex','moirai-small','moirai-base']
STOCHASTIC={'chronos-small','chronos-base','moirai-small','moirai-base'}
C={'chronos-small':'#7FA8D4','chronos-base':'#0F4D92','bolt-small':'#7FC8CE','bolt-base':'#2B8A94',
   'timesfm25':'#9A4D8E','chronos2':'#17684B','tirex':'#B3523D','moirai-small':'#C79A49','moirai-base':'#76571C',
   'univarlstm':'#E28E2C','cnn_lstm':'#C4A46A','lstm_attn':'#A08556','persistence':'#4D4D4D',
   'mstl-autoarima':'#767676','climatology':'#9E9E9E','seasonal-naive-168h':'#BDBDBD','physics-ghi':'#8D6E63',
   'pos':'#2E9E44','neg':'#D24B40','band':'#F2F2F2'}
LABEL=dict(zip(MODELS,['Chronos-T5 small','Chronos-T5 base','Chronos-Bolt small','Chronos-Bolt base','TimesFM 2.5','Chronos-2','TiRex','MOIRAI small','MOIRAI base']))
LABEL.update({'univarlstm':'UnivarLSTM (0.2M)','cnn_lstm':'CNN-LSTM','lstm_attn':'LSTM-Attn',
 'cnn_lstm_oracle':'CNN-LSTM (oracle wx)','lstm_attn_oracle':'LSTM-Attn (oracle wx)',
 'persistence':'Persistence 24 h','mstl-autoarima':'MSTL+AutoARIMA','climatology':'Climatology',
 'seasonal-naive-168h':'Seasonal-naive 168 h','physics-ghi':'Physics (GHI slope)'})
SHORT=dict(zip(MODELS,['T5-S','T5-B','Bolt-S','Bolt-B','TFM','C2','TiRex','MO-S','MO-B']))
MARKER=dict(zip(MODELS,['o','s','^','v','D','P','X','<','>']))
TASK_LABEL={'solar':'Solar','wind':'Offshore wind','wind_total':'Total wind','load':'Load','aemo_wind':'AEMO wind','dkasc_solar':'DKASC solar'}
def apply_style(font_size=8):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'font.size':font_size,
        'axes.titlesize':font_size,'axes.labelsize':font_size,'xtick.labelsize':max(7,font_size-.5),
        'ytick.labelsize':max(7,font_size-.5),'legend.fontsize':max(7,font_size-.5),
        'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,
        'xtick.major.width':.7,'ytick.major.width':.7,'legend.frameon':False,'figure.dpi':110})
def master(): return pd.read_csv(RESULTS/'master_deterministic.csv')
FIX=ROOT/'revision/results/ER1/tables'
def baselines():
    df=pd.read_csv(ROOT/'revision/results/T15/B/tables/baselines_unclipped.csv')
    lstm=pd.read_csv(FIX/'lstm36.csv').assign(model='univarlstm',n_seeds=5,alignment='five seeds, common windows')
    au=pd.read_csv(FIX/'australia.csv').assign(alignment='common windows')
    return pd.concat([df[df.model!='univarlstm'],lstm,au],ignore_index=True)

def frame(name): return pd.read_csv(DATA/(name+'.csv'))
def panel_label(ax,s,x=None,y=None):
    if x is not None:
        ax.text(x,y if y is not None else 1.04,s,transform=ax.transAxes,fontsize=9,fontweight='bold',ha='left',va='bottom')
        return
    ax.annotate(s,xy=(0,1),xycoords='axes fraction',xytext=(-21,7),textcoords='offset points',
                fontsize=9,fontweight='bold',va='bottom',ha='left',annotation_clip=False)
def legend(fig,y=.96,dagger=False):
    handles=[Line2D([],[],marker=MARKER[m],color=C[m],linestyle='none',markersize=4,
                    label=LABEL[m]+('†' if dagger and m in ('timesfm25','moirai-small','moirai-base') else '')) for m in MODELS]
    return fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,y),ncol=3,
                      fontsize=7.5,columnspacing=1.9,handletextpad=.45,labelspacing=.6)
def source(name,data): data.to_csv(PREVIEW/(name+'_source.csv'),index=False)
def save(fig,name,axes=None,exemptions=None,metadata=None,dpi=600):
    """Candidate export only; manuscript replacement follows separate visual review."""
    fig.canvas.draw()
    kwargs={'axes':axes} if axes is not None else {}
    require_matplotlib_panel_alignment(fig,json_out=PREVIEW/(name+'.alignment.json'),
        overlay_svg=PREVIEW/(name+'.alignment.svg'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,
        strict=True,exemptions=exemptions or [],**kwargs)
    fig.savefig(PREVIEW/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(PREVIEW/(name+'.svg'))
    fig.savefig(PREVIEW/(name+'.png'),dpi=dpi)
    plt.close(fig)
    script=Path(inspect.stack()[1].filename)
    bundle=PREVIEW/(name+'.source-bundle.py')
    bundle.write_text(Path(__file__).read_text('utf-8')+'\n\n'+script.read_text('utf-8'),encoding='utf-8')
    audits=[]
    for tool,args,suffix in [
        ('validate_figure.py',[bundle,'--json'],'source-audit'),
        ('audit_pdf_text.py',[PREVIEW/(name+'.pdf'),'--min-pt','7','--json'],'text-audit'),
        ('audit_figure_collisions.py',[PREVIEW/(name+'.pdf'),'--json-out',PREVIEW/(name+'.collision-audit.json'),'--overlay-pdf',PREVIEW/(name+'.collision-audit.pdf')],'collision-log')]:
        run=subprocess.run([sys.executable,'-B',str(QA/tool),*map(str,args)],capture_output=True,text=True,encoding='utf-8',errors='replace')
        (PREVIEW/(name+'.'+suffix+'.txt')).write_text(run.stdout+'\n'+run.stderr,encoding='utf-8')
        audits.append({'tool':tool,'exit_code':run.returncode})
    data={'name':name,'source_script':str(script.relative_to(ROOT)),'source_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
          'pdf_sha256':hashlib.sha256((PREVIEW/(name+'.pdf')).read_bytes()).hexdigest(),'audits':audits,
          'visual_review':'required on exact PDF','metadata':metadata or {}}
    (PREVIEW/(name+'.metadata.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(name,json.dumps(audits),flush=True)
    if any(x['exit_code']!=0 for x in audits): raise RuntimeError('Figure QA requires repair: '+name)
