"""Read frozen model artifacts and validate producer receipts before reducing to loss inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'p2'))
from full_analysis_io import *
from common import RESULTS
D=REV/'ER1'
if __name__=='__main__':
    d=Inputs()
    d.load_old_point()
    assert d.load_new(prediction_root=FULL/'gpu/predictions',sample_audit=OUT/'moirai_samplecheck.json')
    folder=D/'inputs';folder.mkdir(exist_ok=True)
    for j in d.jobs:
        if j['domain']!='point':continue
        jid=j['id']; a=d.arrays[jid]; y=a['targets']
        task=j['series'];year=j['year']
        z=dict(y=y,dates=np.array(a['origins'],dtype=str),**d.baselines[jid])
        for m,f in files_for(task,year).items():z[m]=read_prediction(f,a['origins'],d.hashes)-y
        for m in MODELS:
            for seed in seeds(m):z[f'{m}_{seed}']=d.errors[m,seed,jid]
        if task in TASKS:
            for length in ['3m','6m','1y','2y','3y']:
                for seed in SEEDS:
                    f=REV/'e4'/f'{task}_{length}_seed{seed}'/f'predictions_{year}.csv'
                    z[f'L{length}_{seed}']=read_prediction(f,a['origins'],d.hashes)-y
            if task=='load':
                for m in ['bolt-base','timesfm25']:
                    f=RESULTS/f'{m}_load_{year}_matched16.csv'
                    z[m+'_matched']=read_prediction(f,a['origins'],d.hashes)-y
        else:
            f=D/f'australia/{task}_{year}.npz';d.hashes[relative(f)]=sha256(f)
            with np.load(f) as b:
                assert (pd.to_datetime(b['days'],utc=True)==pd.to_datetime(a['origins'],utc=True)).all()
                assert not (b['fallback']!='').any() and (b['history_n']==1344).all()
                np.testing.assert_array_equal(b['target'],y)
                np.testing.assert_array_equal(b['pu'],a['persistence'])
                for k,m in enumerate(['seasonal-naive-168h','mstl-autoarima']):z[m]=b['pred'][:,k]-y
        np.savez(folder/f'{task}_{year}.npz',**z)
    (folder/'hashes.json').write_text(json.dumps(d.hashes,indent=1))
    print(len(d.errors),len(d.hashes))
