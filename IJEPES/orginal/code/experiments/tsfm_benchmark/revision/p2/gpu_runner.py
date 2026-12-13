"""Run the frozen full runner in a separate GPU output tree with GPU evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from gpu_runtime import (DEFAULT_CHECKPOINTS, DEFAULT_OUTPUT, FULL, GPU_FILES, HERE, ROOT,
                         install_gpu_adapter, output_scope, sha256, signature, verify_gpu_gate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=('chronos2', 'tirex', 'moirai-small', 'moirai-base'))
    parser.add_argument('--seed', required=True, type=int, choices=(42, 1, 2, 3, 4))
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--checkpoint-root', type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument('--manifest', type=Path, default=FULL / 'input/manifest.json')
    parser.add_argument('--determinism-input', type=Path, default=FULL / 'determinism/input.npz')
    parser.add_argument('--max-seconds', type=int, default=10800)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    output = output_scope(args.output_root)
    gate = output / 'determinism/summary.json'
    if args.max_seconds <= 0 or (args.stop_after is not None and args.stop_after <= 0):
        parser.error('Timeout and stop-after must be positive')
    gate_evidence = verify_gpu_gate(gate, args.determinism_input, args.manifest)
    timing_folder = output / 'timing' / args.model
    timing = json.loads((timing_folder / 'seed_42.json').read_text(encoding='utf-8'))
    if (timing['status'] != 'completed' or timing['completed_windows'] != 30 or
            timing['signature'] != signature(args.determinism_input, args.manifest) or
            timing['output_sha256'] != sha256(timing_folder / 'seed_42.npz')):
        raise RuntimeError('A matching completed GPU 30-window timing run is required')
    adapter_class, runtime = install_gpu_adapter(args.checkpoint_root)
    import full_runner as frozen

    class CheckedAdapter(adapter_class):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            current = {k: v for k, v in self.metadata.items() if k != 'load_seconds'}
            expected = {k: v for k, v in timing['metadata'].items() if k != 'load_seconds'}
            if current != expected:
                raise RuntimeError('Model runtime differs from its measured GPU timing run')
            if self.label in ('chronos2', 'tirex'):
                gated = {k: v for k, v in gate_evidence['results'][self.label]['metadata'].items() if k != 'load_seconds'}
                if current != gated:
                    raise RuntimeError('Model runtime differs from the GPU determinism check')

    frozen.FullModelAdapter = CheckedAdapter
    original_protocol = frozen.protocol_for

    def gpu_protocol(adapter, seed, manifest_path, gate_path):
        record = original_protocol(adapter, seed, manifest_path, gate_path)
        record['code_sha256'].update({str((HERE / name).relative_to(ROOT)): sha256(HERE / name) for name in GPU_FILES})
        record['gpu_runtime'] = runtime
        record['gpu_timing_receipt_sha256'] = sha256(timing_folder / 'seed_42.json')
        record['execution_family'] = 'gpu_separate_full_rerun'
        return record

    frozen.protocol_for = gpu_protocol
    # The frozen runner supplies identical sample counts, postprocessing, job
    # seed resets, per-window commits, RNG restoration and receipt checks.
    job = argparse.Namespace(model=args.model, seeds=[args.seed], domain='all', jobs=None,
                             output_root=output, manifest=args.manifest, gate=gate,
                             device='cuda', threads=8, stop_file=output / 'STOP',
                             stop_after=args.stop_after, max_seconds=args.max_seconds)
    raise SystemExit(frozen.execute(job))


if __name__ == '__main__':
    main()
