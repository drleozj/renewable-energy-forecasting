"""Independent T15 table checks: source arithmetic, printed cells, PDF bounds."""
from pathlib import Path
from datetime import datetime, timezone, date
import hashlib
import json
import re
import numpy as np
import pandas as pd
import fitz
from PIL import Image, ImageDraw

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'revision/tasks').is_dir())
AN=ROOT/'revision/results/p2/analysis'
DATA=ROOT/'revision/results/T15/B/tables'
DEST=ROOT/'revision/manuscript/tables_v2'
CHECKS=[]

def check(name,passed,**details):
    CHECKS.append(dict(name=name,passed=bool(passed),**details))

def close(name,a,b,**details):
    check(name,np.isclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True),actual=float(a),expected=float(b),**details)

def stats(values):
    v=np.asarray(values,float);mean=float(sum(v)/len(v))
    sd=float(np.sqrt(sum((float(a)-mean)**2 for a in v)/(len(v)-1))) if len(v)>1 else np.nan
    return mean,sd

def main():
    manifest=json.loads((DATA/'generation_manifest.json').read_text())
    for name,h in manifest['sources'].items():check('source_hash',hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,path=name)
    for a in manifest['tables']:
        t=(DEST/a['file']).read_text(encoding='utf-8')
        check('generated_hash',hashlib.sha256((DEST/a['file']).read_bytes()).hexdigest()==a['sha256'],file=a['file'])
        check('booktabs',all(k in t for k in [r'\toprule',r'\midrule',r'\bottomrule']),file=a['file'])
    inputs={}
    for j in json.loads((ROOT/'revision/results/p2/full/input/manifest.json').read_text())['jobs']:
        if j['domain']=='point':
            with np.load(ROOT/j['npz'],allow_pickle=False) as z:inputs[(j['series'],j['year'])]={k:z[k] for k in ['contexts','targets','persistence','origins']}
    for k,z in inputs.items():check('persistence_is_last24',np.array_equal(z['contexts'][:,-24:],z['persistence']),key=str(k))
    baseline=pd.read_csv(DATA/'baselines_unclipped.csv')
    for _,a in baseline.iterrows():
        z=inputs[(a.series,int(a.year))];e=z['contexts'][:,-24:]-z['targets'];den=np.sqrt(np.mean(np.square(e)))
        close('baseline_common_denominator',a.pers_rmse,den,model=a.model,series=a.series,year=int(a.year))
        close('baseline_skill_renormalized',a.skill,1-a.rmse/den,model=a.model,series=a.series,year=int(a.year))
    ps=pd.read_csv(AN/'point_seed.csv');p=pd.read_csv(AN/'point_summary.csv')
    for _,a in p.iterrows():
        g=ps[(ps.model==a.model)&(ps.series==a.series)&(ps.year==a.year)]
        check('point_n_seeds',len(g)==a.n_seeds,model=a.model,series=a.series,year=int(a.year))
        for met in ['rmse','skill','mae']:
            mean,sd=stats(g[met]);close('point_seed_mean',a[met+'_mean'],mean,metric=met);close('point_sample_sd',a[met+'_sd'],sd,metric=met)
    zones=pd.read_csv(AN/'gefcom_zone_seed.csv');pt=pd.read_csv(AN/'gefcom_track_seed.csv');pr=pd.read_csv(AN/'gefcom_track_summary.csv')
    for _,a in pt.iterrows():
        g=zones[(zones.model==a.model)&(zones.seed==a.seed)&(zones.track==a.track)]
        check('zone_denominator',len(g)=={'wind':10,'solar':3,'load':1,'price':1}[a.track],model=a.model,seed=int(a.seed),track=a.track)
        for met in ['pinball_dec','pinball_skill']:close('equal_zone_aggregation',a[met],sum(g[met])/len(g),metric=met)
    for _,a in pr.iterrows():
        g=pt[(pt.model==a.model)&(pt.track==a.track)]
        for met in ['pinball_dec','pinball_skill']:
            mean,sd=stats(g[met]);close('prob_seed_mean',a[met+'_mean'],mean);close('prob_sample_sd',a[met+'_sd'],sd)
    # Original Chronos post-release arithmetic is independently recomputed with
    # Python calendar dates and flattened squared errors, not imported helpers.
    posts=pd.read_csv(DATA/'postrelease_seed_all9.csv');post=pd.read_csv(DATA/'postrelease_cell_all9.csv')
    for _,a in posts[posts.evidence.str.startswith('T15')].iterrows():
        z=inputs[(a.series,int(a.year))];f=pd.read_csv(ROOT/a.source)
        orig=[datetime.fromisoformat(x).astimezone(timezone.utc).date() for x in f.origin]
        mask=np.asarray([x>date.fromisoformat(a.release_date) for x in orig]);pred=f[[f'h{i}' for i in range(24)]].to_numpy(float)
        err=(pred-z['targets'])[mask].ravel();pers=(z['contexts'][:,-24:]-z['targets'])[mask].ravel()
        rmse=np.sqrt(np.sum(err**2,dtype=np.float64)/len(err));den=np.sqrt(np.sum(pers**2,dtype=np.float64)/len(pers))
        check('own_release_window_count',sum(mask)==a.n_post,model=a.model,series=a.series,year=int(a.year))
        close('own_release_rmse',a.rmse,rmse);close('own_release_skill',a.skill,1-rmse/den)
    for _,a in post.iterrows():
        g=posts[(posts.model==a.model)&(posts.series==a.series)&(posts.year==a.year)]
        for met in ['rmse','skill']:
            mean,sd=stats(g[met]);close('postrelease_seed_mean',a[met+'_mean'],mean);close('postrelease_sample_sd',a[met+'_sd'],sd)
    for src,raw,metric in [('scale_point_summary.csv','scale_point_seed.csv','delta_skill_base_minus_small'),('scale_probability_summary.csv','scale_probability_seed.csv','delta_pinball_skill_base_minus_small')]:
        df=pd.read_csv(AN/src);seeds=pd.read_csv(AN/raw)
        keys=['family','series','year'] if 'point' in src else ['family','track']
        for _,a in df.iterrows():
            g=seeds
            for k in keys:g=g[g[k]==a[k]]
            mean,sd=stats(g[metric]);close('scale_paired_mean',a[metric+'_mean'],mean);close('scale_paired_sd',a[metric+'_sd'],sd)
    e4=pd.read_csv(AN/'e4_length_summary.csv');eraw=pd.read_csv(AN/'e4_seed_comparisons.csv');cross=pd.read_csv(AN/'e4_crossings.csv')
    for _,a in e4.iterrows():
        g=eraw[(eraw.series==a.series)&(eraw.year==a.year)&(eraw.train_len==a.train_len)]
        mean,sd=stats(g.delta_skill);close('e4_mean',a.delta_skill_mean,mean);close('e4_sd',a.delta_skill_sd,sd)
    for _,a in cross.iterrows():
        g=e4[(e4.series==a.series)&(e4.year==a.year)].sort_values('train_months');positive=g[g.delta_skill_mean>0]
        label='not_observed' if positive.empty else positive.iloc[0].train_len
        check('e4_crossing_rederived',label==a.nine_model_crossing,series=a.series,year=int(a.year))

    # Verify all 746 printed numeric cells, including their source row and SD.
    cells=json.loads((DATA/'table_cells.json').read_text());cache={}
    for c in cells:
        content=(DEST/c['file']).read_text(encoding='utf-8');check('printed_token_present',c['token'] in content,file=c['file'],key=c['key'],metric=c['metric'])
        src=c['source']
        if c['metric']=='macro_pinball_skill':
            values=pt[pt.model==c['key']['model']].groupby('seed').pinball_skill.mean()
            mean,sd=stats(values);close('macro_cell_mean',c['value'],mean)
            if c['sd'] is not None:close('macro_cell_sd',c['sd'],sd)
            continue
        if c['metric']=='equal_track_mean_group_delta':
            tracks=['wind','solar','price'] if c['key']['track_scope'].startswith('exclude') else ['wind','solar','load','price']
            heads=['timesfm25','tirex'];sampling=['moirai-small','moirai-base']
            if c['key']['scope'].startswith('all'):
                heads+=['bolt-small','bolt-base','chronos2'];sampling+=['chronos-small','chronos-base']
            g=pr[pr.track.isin(tracks)]
            close('mechanism_macro_recomputed',c['value'],g[g.model.isin(heads)].pinball_skill_mean.mean()-g[g.model.isin(sampling)].pinball_skill_mean.mean())
            continue
        if c['metric'] in ['skill_min','skill_max'] and src.endswith('_seed.csv'):
            g=pd.read_csv(AN/src);g=g[(g.model==c['key']['model'])&(g.release_date==c['key']['cutoff'])&(g.n_post>0)]
            close('release_sensitivity_range',c['value'],g.skill.min() if c['metric']=='skill_min' else g.skill.max())
            continue
        if src.endswith('.csv') and '/' not in src:
            path=(DATA/src) if (DATA/src).exists() else (AN/src)
            if src not in cache:cache[src]=pd.read_csv(path)
            g=cache[src]
            for k,v in c['key'].items():g=g[g[k]==v]
            check('cell_unique_source_key',len(g)==1,file=c['file'],key=c['key'])
            if len(g)==1:
                close('cell_source_value',c['value'],g.iloc[0][c['metric']],file=c['file'],key=c['key'])
                sdcol=c['metric'][:-5]+'_sd' if c['metric'].endswith('_mean') else None
                if c['sd'] is not None and sdcol in g:close('cell_source_sd',c['sd'],g.iloc[0][sdcol],file=c['file'],key=c['key'])
    gef=(DEST/'gefcom.tex').read_text();daggerlines=[l for l in gef.splitlines() if '$^{\\dagger}$' in l and ' & ' in l]
    check('three_known_load_daggers',len(daggerlines)==3 and all('MOIRAI' in l or 'TimesFM' in l for l in daggerlines))
    check('all_nine_point_rows_per_year',all(sum((line.startswith('Chronos') or line.startswith('TimesFM') or line.startswith('TiRex') or line.startswith('MOIRAI')) for line in (DEST/f'elia_{yr}.tex').read_text().splitlines())==9 for yr in [2024,2025]))
    check('eight_best_tsfm_bold_rmse_cells',sum((DEST/f'elia_{yr}.tex').read_text().count(r'\textbf{\boldmath') for yr in [2024,2025])==8)
    check('gefcom_wind_not_offshore',r'Wind &' in (DEST/'scale_probability.tex').read_text() and 'Offshore wind' not in (DEST/'scale_probability.tex').read_text())
    check('negative_moirai_cells_retained',len(p[p.skill_mean<0])==3)
    check('postrelease_84_cells_9_checkpoints',len(post)==84 and post.model.nunique()==9)
    log=(DATA/'preview/tables_preview.log').read_text(encoding='utf-8',errors='replace')
    check('latex_no_overfull_or_missing_references',not any(x in log for x in ['Overfull','too large','undefined','Fatal error']))
    pdf=fitz.open(DATA/'preview/tables_preview.pdf');check('preview_one_page_per_table',len(pdf)==len(manifest['tables'])+1)
    pages=[];renderdir=DATA/'preview/rendered';renderdir.mkdir(exist_ok=True)
    for i,t in enumerate(manifest['tables']):
        page=pdf[i];spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if not (s['bbox'][1]>760 and s['text'].strip()==str(i+1))]
        boxes=[fitz.Rect(s['bbox']) for s in spans];bb=boxes[0]
        for b in boxes[1:]:bb|=b
        check('pdf_table_inside_page',bb.x0>=30 and bb.x1<=page.rect.width-25 and bb.y0>=20 and bb.y1<=page.rect.height-25,file=t['file'],bbox=list(bb))
        fonts=[s['size'] for s in spans if len(s['text'].strip())>4 and not (s['flags']&1)]
        check('normal_table_font_at_least7pt',min(fonts)>=6.95,file=t['file'],minimum_size=min(fonts))
        clip=fitz.Rect(max(0,bb.x0-5),max(0,bb.y0-5),min(page.rect.width,bb.x1+5),min(page.rect.height,bb.y1+5))
        path=renderdir/f'{i+1:02d}_{t["file"][:-4]}.png';page.get_pixmap(matrix=fitz.Matrix(2.0,2.0),clip=clip).save(path)
        pages.append(dict(page=i+1,file=t['file'],bbox=list(bb),image=path.relative_to(ROOT).as_posix(),minimum_body_font=min(fonts)))
    for start in range(0,len(pages),4):
        selected=pages[start:start+4];imgs=[]
        for a in selected:
            im=Image.open(ROOT/a['image']).convert('RGB');im.thumbnail((1050,1100));imgs.append((a,im))
        heights=[max(im.height for a,im in imgs[i:i+2])+35 for i in range(0,len(imgs),2)]
        board=Image.new('RGB',(2140,sum(heights)+20),'#eeeeee');draw=ImageDraw.Draw(board);y=10
        for row in range(0,len(imgs),2):
            for j,(a,im) in enumerate(imgs[row:row+2]):draw.text((10+j*1070,y),f"Page {a['page']} / {a['file']}",fill='black');board.paste(im,(10+j*1070,y+25))
            y+=heights[row//2]
        board.save(renderdir/f'contact_{start//4+1}.png')
    failed=[c for c in CHECKS if not c['passed']]
    payload=dict(status='passed_numeric_and_layout_structure' if not failed else 'failed',checks=len(CHECKS),failures=failed,numeric_display_cells=len(cells),pdf_sha256=hashlib.sha256((DATA/'preview/tables_preview.pdf').read_bytes()).hexdigest(),pages=pages,visual_review='pending visual inspection; structural pass is not visual acceptance',all_checks=CHECKS)
    (DATA/'table_validation.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(status=payload['status'],checks=len(CHECKS),failures=failed,pages=len(pdf)),ensure_ascii=False))
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
