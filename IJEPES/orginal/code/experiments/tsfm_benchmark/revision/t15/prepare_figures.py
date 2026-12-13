from pathlib import Path
import datetime,hashlib,json,shutil

root=Path(__file__).resolve().parents[7]
figroot=root/'IJEPES/orginal/code/figures'
target=figroot/'revision/t15'
backup=root/'revision/manuscript/history/figs_before_T15'
out=root/'revision/results/T15/B'
assert not target.exists() and not backup.exists()
target.mkdir(); backup.mkdir(parents=True); out.mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
records=[]
for name in [f'Figure_{i}.pdf' for i in range(1,16)]+['graphical-abstract.pdf']:
    source=root/'revision/manuscript'/name
    shutil.copyfile(source,backup/name)
    assert sha(source)==sha(backup/name)
    records.append({'file':name,'sha256':sha(source),'bytes':source.stat().st_size})
sources={
 'fig01_overview.py':'revision/fig01_overview.py',
 'fig03_architectures.py':'revision/fig03_architectures.py',
 'fig04_elia_matrix.py':'revision/fig04_elia_matrix.py',
 'fig06_wind_hero.py':'revision/fig06_wind_hero.py',
 'fig09_scale.py':'revision/fig09_scale.py',
 'fig10_gefcom_prob.py':'revision/fig10_gefcom_prob.py',
 'fig11_crosscontinental.py':'fig11_crosscontinental.py',
 'fig13_decision.py':'revision/fig13_decision.py',
 'fig_prob_decomposition.py':'revision/fig_prob_decomposition.py',
 'fig_lstm_learning_curve.py':'revision/fig_lstm_learning_curve.py',
 'make_graphical_abstract.py':'revision/make_graphical_abstract.py',
 'figstyle.py':'revision/figstyle.py',
}
source_records=[]
(backup/'source_scripts').mkdir()
for name,rel in sources.items():
    source=figroot/rel
    shutil.copyfile(source,target/name)
    shutil.copyfile(source,backup/'source_scripts'/name)
    source_records.append({'original':source.relative_to(root).as_posix(),'copy':(target/name).relative_to(root).as_posix(),'sha256':sha(source)})
manifest={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'backups':records,'source_scripts':source_records,'main_readonly_sha256':sha(root/'revision/manuscript/main.tex'),'unchanged_figures':[2,5,7,8,12],'updated_figures':[1,3,4,6,9,10,11,13,14,15,'graphical-abstract']}
(out/'figure_backup_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'backed_up_figures':len(records),'copied_sources':len(source_records),'all_backup_hashes_match':True}))
