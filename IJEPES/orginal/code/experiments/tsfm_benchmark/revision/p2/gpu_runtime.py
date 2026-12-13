"""GPU-only runtime configuration; the frozen CPU implementation is untouched."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
FULL = ROOT / 'revision/results/p2/full'
DEFAULT_OUTPUT = FULL / 'gpu'
DEFAULT_CHECKPOINTS = ROOT / 'revision/results/p2/downloads/models'
MODELS = ('chronos2', 'tirex', 'moirai-small', 'moirai-base')
GPU_FILES = ('gpu_runtime.py', 'gpu_determinism.py', 'gpu_runner.py', 'gpu_supervisor.py')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def code_signature():
    return {name: sha256(HERE / name) for name in GPU_FILES + ('full_model_adapter.py', 'full_runner.py')}


def output_scope(path):
    result = Path(path).resolve()
    if result == FULL.resolve() or FULL.resolve() not in result.parents:
        raise ValueError('GPU outputs need a separate subdirectory within revision/results/p2/full')
    return result


def signature(input_path, manifest_path):
    reference_path = FULL / 'determinism/summary.json'
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    if (reference.get('status') != 'passed' or reference.get('windows_per_seed') != 30 or
            reference.get('input_sha256') != sha256(input_path) or
            reference.get('input_manifest_sha256') != sha256(manifest_path)):
        raise ValueError('GPU run must use the exact original 30-window selection and full input manifest')
    return dict(adapter_sha256=sha256(HERE / 'full_model_adapter.py'),
                gpu_code_sha256=code_signature(), input_sha256=sha256(input_path),
                input_manifest_sha256=sha256(manifest_path),
                reference_cpu_gate_sha256=sha256(reference_path), threads=8, device='cuda')


def configure_cuda():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one CUDA GPU for this fixed GPU protocol')
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    # Force the deterministic math SDPA implementation without AMP or TF32.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    prop = torch.cuda.get_device_properties(0)
    driver = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,driver_version,memory.total',
                             '--format=csv,noheader,nounits'], check=True,
                            capture_output=True, text=True, timeout=15).stdout.strip()
    return dict(device='cuda', threads=8, dtype='float32', autocast=False,
                python=sys.version, platform=platform.platform(),
                gpu_name=prop.name, gpu_total_memory_bytes=prop.total_memory,
                gpu_compute_capability=[prop.major, prop.minor], nvidia_smi=driver,
                cuda_runtime=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
                torch_version=torch.__version__, cublas_workspace_config=':4096:8',
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                matmul_tf32=False, cudnn_tf32=False, cudnn_benchmark=False,
                cudnn_deterministic=True, deterministic_algorithms=True,
                deterministic_warn_only=False, sdpa='math_only',
                gpu_code_sha256=code_signature())


def install_gpu_adapter(checkpoint_root):
    """Verify relocated POSIX weights against original manifests, then reuse the adapter."""
    runtime = configure_cuda()
    import full_model_adapter as frozen
    import torch
    checkpoint_root = Path(checkpoint_root).resolve()

    def verified_local_checkpoint(label):
        folder = checkpoint_root / label
        manifest = folder / 'download_manifest.json'
        record = json.loads(manifest.read_text(encoding='utf-8'))
        if record['repo'] != frozen.MODEL_IDS[label] or not record['files']:
            raise ValueError(f'Wrong local checkpoint manifest: {label}')
        for entry in record['files']:
            path = (folder / entry['file']).resolve()
            if folder.resolve() not in path.parents:
                raise ValueError('Checkpoint file escapes its declared model folder')
            if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
                raise ValueError(f'Relocated checkpoint checksum mismatch: {path}')
        # Keep the original manifest bytes and provenance, but load solely from
        # the explicit POSIX folder rather than its historical Windows cache path.
        return folder, record

    frozen.verified_checkpoint = verified_local_checkpoint

    class GPUAdapter(frozen.FullModelAdapter):
        def __init__(self, model, device='cuda', threads=8):
            if device != 'cuda' or threads != 8:
                raise ValueError('GPU protocol is CUDA, float32, eight threads, batch one')
            warn_only = model.startswith('moirai')
            torch.use_deterministic_algorithms(True, warn_only=warn_only)
            super().__init__(model, device=device, threads=threads)
            module = self.model.model if model == 'chronos2' else self.model
            devices = sorted({str(parameter.device) for parameter in module.parameters()})
            if devices != ['cuda:0']:
                raise RuntimeError(f'Expected all model parameters on the one exposed GPU, got {devices}')
            if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or
                    not torch.are_deterministic_algorithms_enabled()):
                raise RuntimeError('Loading the model changed the required CUDA settings')
            actual_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            if actual_warn_only != warn_only:
                raise RuntimeError('Loading the model changed its deterministic warning policy')
            # The shared object is also written by gpu_runner into the protocol;
            # record the actual setting used by this model, including its limit.
            runtime['deterministic_warn_only'] = actual_warn_only
            if warn_only:
                runtime['known_nondeterministic_operation'] = 'cumsum_cuda_kernel used by categorical sampling'
                runtime['limitation'] = 'exact reproducibility tested empirically, not universally guaranteed'
            else:
                runtime.pop('known_nondeterministic_operation', None)
                runtime.pop('limitation', None)
            self.metadata['gpu_runtime'] = runtime
            self.metadata['parameter_devices'] = devices
            self.metadata['checkpoint_manifest_sha256'] = sha256(checkpoint_root / model / 'download_manifest.json')
            if model == 'chronos2':
                self.metadata['input_placement'] = 'CPU_pipeline_pinned_to_CUDA'

        def predict(self, context, domain):
            torch.cuda.synchronize()
            if self.label == 'chronos2':
                if {str(parameter.device) for parameter in self.model.model.parameters()} != {'cuda:0'}:
                    raise RuntimeError('Chronos-2 model parameters must remain on CUDA')
                # Chronos-2 owns pinned-memory CPU loading and the CUDA transfer.
                # Only its input tensor placement changes; the frozen forecast
                # implementation and the CUDA model object are reused verbatim.
                proxy = copy.copy(self)
                proxy.device = 'cpu'
                if proxy.model is not self.model:
                    raise RuntimeError('Chronos-2 input proxy must share the same CUDA model')
                result = frozen.FullModelAdapter.predict(proxy, context, domain)
            else:
                result = super().predict(context, domain)
            torch.cuda.synchronize()
            return result

    return GPUAdapter, runtime


def verify_gpu_gate(path, input_path, manifest_path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    from full_runner import check_gate
    check_gate(path, 'cuda', 8)
    for key, expected in signature(input_path, manifest_path).items():
        if value.get(key) != expected:
            raise RuntimeError(f'GPU determinism gate mismatch: {key}')
    return value


def child_environment(seed=42):
    return dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED=str(seed),
                CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
