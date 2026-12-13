from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[7]
OUT=ROOT/'revision/results/T15/A'
OUT.mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
paths=['revision/manuscript/main.tex','revision/gpu_check/timesfm_determinism_check.py',
       'revision/gpu_check/input_elia_wind_2024_first30.csv','revision/reports/user_inputs.md',
       'revision/reports/G3_decisions.md','revision/results/p2/analysis/analysis_manifest.json',
       'IJEPES/orginal/code/experiments/tsfm_benchmark/run_timesfm_elia.py',
       'IJEPES/orginal/code/data/results_extended/timesfm25_wind_2024_raw_ctx168.csv']
freeze=subprocess.run([sys.executable,'-m','pip','freeze','--all'],capture_output=True,text=True,check=True).stdout
freeze='\n'.join(sorted(freeze.splitlines()))+'\n'
target=OUT/'local_baseline.json'
assert not target.exists()
(OUT/'energy-data-before.txt').write_text(freeze,encoding='utf-8')
(OUT/'user_inputs_before.md').write_bytes((ROOT/'revision/reports/user_inputs.md').read_bytes())
record=dict(created_at=datetime.now(timezone.utc).isoformat(),files={p:sha(ROOT/p) for p in paths},
            energy_data_freeze_sha256=hashlib.sha256(freeze.encode()).hexdigest(),
            scope='Astra never edits main.tex; Carbon has manuscript edit lock and may modify it independently')
target.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
print(json.dumps(record))
