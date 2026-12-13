"""Frozen batch-one adapters for T13; offline weights, no target or covariate input."""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import random
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[7]
P2 = ROOT / 'revision/results/p2'
MODEL_IDS = {'chronos2': 'amazon/chronos-2',
             'moirai-small': 'Salesforce/moirai-1.1-R-small',
             'moirai-base': 'Salesforce/moirai-1.1-R-base',
             'tirex': 'NX-AI/TiRex'}
LEVELS = np.arange(1, 10, dtype=np.float64) / 10
Q99 = np.arange(1, 100, dtype=np.float64) / 100
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ.setdefault('HF_HOME', str(P2 / 'cache/huggingface'))
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verified_checkpoint(label: str) -> tuple[Path, dict]:
    folder = P2 / 'downloads/models' / label
    manifest = folder / 'download_manifest.json'
    if not manifest.exists():
        manifest = P2 / f'{label}_checkpoint.json'
    if not manifest.exists():
        raise FileNotFoundError(f'Completed local checkpoint manifest required: {label}')
    record = json.loads(manifest.read_text(encoding='utf-8'))
    if record['repo'] != MODEL_IDS[label]:
        raise ValueError('Checkpoint repository mismatch')
    folder = Path(record.get('local_snapshot', str(folder)))
    for entry in record['files']:
        file = folder / entry['file']
        if file.stat().st_size != entry['bytes'] or sha256(file) != entry['sha256']:
            raise ValueError(f'Checkpoint checksum mismatch: {file}')
    return folder, record


def seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng() -> dict[str, np.ndarray]:
    """Store all RNGs as non-pickled NPZ-safe arrays after each committed window."""
    import torch
    state = np.random.get_state()
    values = dict(rng_torch_cpu=torch.get_rng_state().cpu().numpy().copy(),
                  rng_numpy_keys=state[1].copy(),
                  rng_numpy_info=np.array(json.dumps([state[0], state[2], state[3], state[4]])),
                  rng_python=np.array(json.dumps(random.getstate())))
    if torch.cuda.is_available():
        for i, cuda_state in enumerate(torch.cuda.get_rng_state_all()):
            values[f'rng_torch_cuda_{i}'] = cuda_state.cpu().numpy().copy()
    return values


def restore_rng(values) -> None:
    import torch
    info = json.loads(str(values['rng_numpy_info']))
    np.random.set_state((info[0], values['rng_numpy_keys'].copy(), info[1], info[2], info[3]))
    state = json.loads(str(values['rng_python']))
    random.setstate((state[0], tuple(state[1]), state[2]))
    torch.set_rng_state(torch.from_numpy(values['rng_torch_cpu'].copy()))
    cuda = [k for k in values if k.startswith('rng_torch_cuda_')]
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA RNG checkpoint cannot be resumed on CPU')
        if len(cuda) != torch.cuda.device_count():
            raise RuntimeError('CUDA device count differs from the checkpoint')
        torch.cuda.set_rng_state_all([torch.from_numpy(values[f'rng_torch_cuda_{i}'].copy())
                                     for i in range(len(cuda))])


def postprocess(raw: dict[str, np.ndarray], context: np.ndarray, series: str) -> dict[str, np.ndarray]:
    """Apply the original rules after quantiles, never to samples before interpolation."""
    output = {key: value.copy() for key, value in raw.items()}
    for key in ('point', 'quantiles', 'quantiles99'):
        source = key + '_raw'
        if source not in raw:
            continue
        value = np.maximum(raw[source].astype(np.float64), 0.0)
        if 'solar' in series:
            night = (np.asarray(context).reshape(7, 24) == 0.0).all(axis=0)
            value[..., night] = 0.0
        output[key] = value
    return output


class FullModelAdapter:
    def __init__(self, model: str, device: str = 'cpu', threads: int = 8):
        import torch
        if model not in MODEL_IDS:
            raise ValueError(model)
        if device != 'cpu' and not device.startswith('cuda'):
            raise ValueError('Only cpu or cuda devices are supported')
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device is unavailable')
        self.label, self.device = model, device
        torch.set_num_threads(threads)
        checkpoint, record = verified_checkpoint(model)
        begin = time.perf_counter()
        if model == 'chronos2':
            from chronos import Chronos2Pipeline
            self.model = Chronos2Pipeline.from_pretrained(str(checkpoint), device_map=device,
                                                        torch_dtype=torch.float32)
            self.model.model.eval()
            module = self.model.model
            config = dict(cross_learning=False, context_length=168, batch_size=1,
                          quantile_levels=LEVELS.tolist())
            native_quantiles = list(self.model.quantiles)
            if not set(LEVELS.tolist()).issubset(native_quantiles):
                raise ValueError('Chronos-2 checkpoint does not supply every decile')
        elif model.startswith('moirai'):
            from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
            module = MoiraiModule.from_pretrained(str(checkpoint))
            self.model = MoiraiForecast(module=module, prediction_length=24, context_length=168,
                                       patch_size='auto', num_samples=500, target_dim=1,
                                       feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).to(device).eval()
            if self.model.past_length != 192:
                raise ValueError('Unexpected official auto-patch past_length')
            config = dict(patch_size='auto', context_length=168, actual_history_values=168,
                          internal_past_length=192, missing_left_padding=24,
                          point_num_samples=20, probability_num_samples=500,
                          selection_validation='last 24 observations within the supplied history')
            native_quantiles = None
        else:
            from tirex.models.tirex import TiRexZero
            self.model = TiRexZero.from_pretrained(str(checkpoint / 'model.ckpt'), device=device,
                                                  backend='torch', compile=False).eval()
            module = self.model
            config = dict(backend='torch', compile=False, max_accelerated_rollout_steps=1,
                          padding='fixed_training_length', training_padding_length=module.config.train_ctx_len,
                          input_patch_size=module.config.input_patch_size, batch_size=1)
            native_quantiles = list(module.config.quantiles)
            if native_quantiles != LEVELS.tolist():
                raise ValueError('Unexpected TiRex native quantile order')
        self.config = config
        dtypes = sorted({str(p.dtype) for p in module.parameters() if p.is_floating_point()})
        if dtypes != ['torch.float32']:
            raise ValueError(f'Unexpected parameter dtype: {dtypes}')
        implementation = Path(inspect.getfile(type(self.model)))
        versions = {}
        for package in ('torch', 'numpy', 'pandas', 'scipy', 'chronos-forecasting', 'uni2ts',
                        'tirex-ts', 'huggingface-hub', 'transformers', 'gluonts', 'lightning'):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        self.metadata = dict(model=model, model_id=MODEL_IDS[model], checkpoint=record,
                             checkpoint_path=str(checkpoint), device=device, threads=threads,
                             dtype='float32', configuration=config, native_quantiles=native_quantiles,
                             parameter_count=sum(p.numel() for p in module.parameters()),
                             implementation_file=str(implementation), implementation_sha256=sha256(implementation),
                             versions=versions, load_seconds=time.perf_counter() - begin)

    def predict(self, context: np.ndarray, domain: str) -> dict[str, np.ndarray]:
        import torch
        context = np.asarray(context)
        if context.shape != (168,) or not np.isfinite(context).all():
            raise ValueError('Expected exactly 168 finite univariate history values')
        if domain not in ('point', 'gefcom'):
            raise ValueError(domain)
        tensor = torch.as_tensor(context.copy(), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            if self.label == 'chronos2':
                quantiles, median = self.model.predict_quantiles([tensor], prediction_length=24, **self.config)
                if len(quantiles) != 1 or tuple(quantiles[0].shape) != (1, 24, 9):
                    raise ValueError('Unexpected Chronos-2 output shape')
                q = quantiles[0][0].cpu().numpy().T.copy()
                point = q[4].copy()
                if not np.array_equal(point, median[0][0].cpu().numpy()):
                    raise ValueError('Chronos-2 point output is not its median')
                result = dict(point_raw=point, quantiles_raw=q)
            elif self.label.startswith('moirai'):
                past = torch.zeros((1, 192, 1), dtype=torch.float32, device=self.device)
                past[0, -168:, 0] = tensor
                observed = torch.zeros_like(past, dtype=torch.bool)
                observed[:, -168:, :] = True
                padding = torch.ones((1, 192), dtype=torch.bool, device=self.device)
                padding[:, -168:] = False
                count = 20 if domain == 'point' else 500
                output = self.model(past_target=past, past_observed_target=observed,
                                    past_is_pad=padding, num_samples=count)
                samples = output[0].cpu().numpy()
                if samples.ndim == 3:
                    samples = samples[..., 0]
                if samples.shape != (count, 24):
                    raise ValueError(f'Unexpected MOIRAI sample shape: {samples.shape}')
                result = dict(point_raw=np.quantile(samples, 0.5, axis=0),
                              quantiles_raw=np.quantile(samples, LEVELS, axis=0), samples=samples.copy())
                if domain == 'gefcom':
                    result['quantiles99_raw'] = np.quantile(samples, Q99, axis=0)
            else:
                quantiles, _ = self.model.forecast(context=tensor[None, :], prediction_length=24,
                                                   batch_size=1, max_accelerated_rollout_steps=1)
                if tuple(quantiles.shape) != (1, 24, 9):
                    raise ValueError('Unexpected TiRex output shape')
                q = quantiles[0].cpu().numpy().T.copy()
                result = dict(point_raw=q[4].copy(), quantiles_raw=q)
        if result['point_raw'].shape != (24,) or result['quantiles_raw'].shape != (9, 24):
            raise ValueError('Output shape mismatch')
        if not all(np.isfinite(value).all() for value in result.values()):
            raise ValueError('Model produced nonfinite output')
        return result
