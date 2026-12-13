"""Create table fragments, supplement inputs and a sensitivity register."""
from pathlib import Path
import pandas as pd,numpy as np,shutil,re
D=Path('revision/results/ER1');O=D/'tables';T=Path('revision/manuscript/tables_v2')
def read(n):return pd.read_csv(O/(n+'.csv'),float_precision='round_trip')
def save(f,n):f.to_csv(O/(n+'.csv'),index=False)
def write(n,fn):
    path=T/(n+'.tex')
    bk=D/'before/tables_v2'/path.name;bk.parent.mkdir(parents=True,exist_ok=True)
    if not bk.exists():shutil.copy2(path,bk)
    a=bk.read_text(encoding='utf8')
    b=fn(a)
    assert path.read_text('utf8') in (a,b)
    (D/'tables'/path.name).write_text(b,encoding='utf8')
    if path.read_text('utf8')!=b:path.write_text(b,encoding='utf8')
for year in (2024,2025):
    df=read('lstm36').query('year==@year').set_index('series')
    def update(tex):
        line='UnivarLSTM'
        for s in ['solar','wind','wind_total','load']:
            r=df.loc[s]
            line+=fr' & ${r.rmse:.1f}\pm{r.rmse_sd:.1f}$ & ${r.skill:+.3f}\pm{r.skill_sd:.3f}$'
        assert tex.count('UnivarLSTM &')==1
        tex=re.sub('(?m)^UnivarLSTM &.*$',lambda _:line+r' \\',tex)
        return tex.replace('T5 and MOIRAI show','T5, MOIRAI and UnivarLSTM (36-month schedule) show').replace('Archived statistical/local RMSE values are retained; their skill is re-denominated consistently. ','')
    write(f'elia_{year}',update)
def australia(tex):
    lines=[]
    for m,label in [('seasonal-naive-168h','Seasonal-naive 168 h'),('mstl-autoarima','MSTL+AutoARIMA')]:
        line=label;df=read('australia').query('model==@m').set_index(['series','year'])
        for idx in [('dkasc_solar',2025),('aemo_wind',2024),('aemo_wind',2025)]:
            r=df.loc[idx];line+=fr' & ${r.rmse:.2f}$ & ${r.skill:+.3f}$'
        lines.append(line+r' \\')
    assert tex.count('Climatology &')==1
    return tex.replace('Climatology &','\n'.join(lines)+'\nClimatology &').replace('the applicable archived baselines','statistical and physical baselines').replace('Missing Australian MSTL/local-network evaluations are not inferred.','MSTL+AutoARIMA uses a rolling 1,344-h history. Local neural networks were not evaluated here.')
write('crosscontinent',australia)
d=read('daily_dm')
unique=d.drop_duplicates('paired_key')
save(unique[unique.flip1],'changes_unique')
a=d.query('group=="point" and reference=="persistence_unclipped" and series in ["solar","wind","wind_total","load"]').copy()
for k in ['24','1','1_k0']:a['reject_'+k]=a['p'+k]<.05/72
a['changed']=a.reject_24!=a.reject_1
save(a,'bonferroni72')
s=read('calibration_check').groupby('track')[['primary','check_loss']].mean().reset_index()
s['difference']=s.check_loss-s.primary
save(s,'calibration_check_track')
z=read('rearrangement').groupby('model')[['skill','sorted_skill']].mean()
z['delta']=z.sorted_skill-z.skill
save(z.reset_index(),'macro_rearrangement')
print(a.loc[a.changed,['model','series','year','seed']])
print(z.delta.abs().max())
