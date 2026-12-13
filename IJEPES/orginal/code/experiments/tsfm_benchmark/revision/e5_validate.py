"""Validate E5 audit products against the untouched submitted archive."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[6]
OUT=ROOT/'revision/results'


def main():
    ledger=pd.read_csv(OUT/'numbers_ledger.csv')
    counts=pd.read_csv(OUT/'window_counts.csv')
    manifest=json.loads((OUT/'e5_audit_manifest.json').read_text(encoding='utf-8'))
    assert len(ledger)==manifest['records']==798
    assert not ledger[['line','column','token']].duplicated().any()
    assert ledger.consistent.notna().all()
    assert ledger.loc[ledger.consistent=='yes','evidence_file'].notna().all()
    assert manifest['source_sha256']==hashlib.sha256((ROOT/manifest['source']).read_bytes()).hexdigest()
    assert counts.duplicate_origins.eq(0).all()
    assert counts.unique_origins.eq(counts.evaluated_windows).all()
    c=counts[(counts.context_h==168)&(counts.variant=='raw')].groupby(['series','year']).evaluated_windows.agg(['min','max'])
    for (task,year),r in c.iterrows():
        expected=364 if task in ('solar','wind','wind_total','load') and year==2025 else (366 if year==2024 else 365)
        assert r['min']==r['max']==expected
    m=pd.read_csv(OUT/'e5_metrics_recomputed.csv')
    old=pd.read_csv(ROOT/'IJEPES/orginal/code/data/results_extended/master_deterministic.csv')
    j=m[m.evidence=='recomputed_per_window'].merge(old,on=['model','task','year','variant','ctx'],suffixes=('_new','_old'))
    diffs={c:float(np.abs(j[c+'_new']-j[c+'_old']).max()) for c in ('rmse','mae','skill','dm_p')}
    assert all(v<1e-8 for v in diffs.values()),diffs
    p=pd.read_csv(OUT/'e5_gefcom_recomputed.csv')
    assert p.pinball_skill.notna().all()
    assert p.groupby('model').size().eq(15).all()
    assert len(pd.read_csv(OUT/'e5_inconsistencies.csv'))==50
    params=pd.read_csv(OUT/'e5_tsfm_parameter_counts.csv')
    assert len(params)==4 and params.model.nunique()==4
    assert params.parameter_count.eq(params.trainable_parameter_count).all()
    result={'status':'passed','ledger_records':len(ledger),'forecast_files_audited':len(counts),
      'matched_master_rows':len(j),'master_max_abs_diffs':diffs,
      'original_source_sha256':manifest['source_sha256'],
      'status_counts':ledger.consistent.value_counts().to_dict(),
      'local_tsfm_parameter_counts':params.set_index('model').parameter_count.to_dict()}
    (OUT/'e5_validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
