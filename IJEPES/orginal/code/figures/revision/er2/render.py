"""Regenerate working figure names and audit exported PDFs, without installing them."""
from pathlib import Path
import sys,subprocess,os
from concurrent.futures import ThreadPoolExecutor
src=Path(__file__).resolve().parent
out=src.parents[5]/'revision/results/ER2/figures';out.mkdir(parents=True,exist_ok=True)
def render(f):
    p=subprocess.run([sys.executable,'-B','-X','utf8',str(f)],capture_output=True,encoding='utf8',errors='replace',env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1'))
    (out/(f.stem+'.log')).write_text(p.stdout+p.stderr,encoding='utf8')
    print(f.stem,p.returncode,p.stderr[-245:] if p.returncode else '',flush=True)
    return p.returncode
if __name__=='__main__':
    files=[p for p in sorted(src.glob('fig*.py')) if p.stem!='figstyle' and (len(sys.argv)==1 or any(p.stem.startswith('fig'+q) for q in sys.argv[1:]))]
    assert files
    with ThreadPoolExecutor(max_workers=4) as e:sys.exit(int(any(list(e.map(render,files)))))
