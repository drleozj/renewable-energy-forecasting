"""Count unique registered parameters in locally cached T5/Bolt checkpoints.

No inference, downloads, package installation, or original-file writes.
Module.parameters() de-duplicates tied Parameter objects by PyTorch's default.
"""
import gc
import json
from t01_support import OUT, load_pipe, snapshot, atomic_csv, pd, torch


def main():
    rows=[]
    for name in ('chronos-small','chronos-base','bolt-small','bolt-base'):
        pipe=load_pipe(name)
        module=pipe.model
        params=list(module.parameters())
        unique={id(p):p for p in params}
        count=sum(p.numel() for p in unique.values())
        trainable=sum(p.numel() for p in unique.values() if p.requires_grad)
        row={'model':name,'parameter_count':count,'parameter_millions':count/1e6,
             'trainable_parameter_count':trainable,'n_unique_parameter_objects':len(unique),
             'module_class':type(module).__name__,'checkpoint':str(snapshot(name)),
             'method':'sum unique registered Parameter.numel; tied weights counted once',
             'torch_version':torch.__version__}
        rows.append(row)
        atomic_csv(pd.DataFrame(rows),OUT/'e5_tsfm_parameter_counts.csv')
        print(json.dumps(row),flush=True)
        del unique,params,module,pipe
        gc.collect()


if __name__=='__main__':main()
