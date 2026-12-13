"""
Training configuration dataclass.
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class ModelConfig:
    """Model architecture hyperparameters."""
    in_channels: int = 16
    hidden_dim: int = 256
    lstm_hidden: int = 128
    input_len: int = 24             # Input window (ERA5 hours)
    forecast_len: int = 96          # Forecast horizon (15-min steps)
    n_wind_targets: int = 5
    n_solar_targets: int = 14
    n_other_targets: int = 1        # Load (not physics-modeled)
    grid_shape: Tuple[int, int] = (9, 16)
    dropout: float = 0.1
    wind_efficiency: float = 0.35
    solar_efficiency: float = 0.15
    wind_capacity: float = 200.0    # MW per wind region
    solar_capacity: float = 500.0   # MW per solar region


@dataclass
class DataConfig:
    """Data pipeline configuration."""
    era5_dir: str = 'data/raw/era5'
    elia_dir: str = 'data/raw/elia'
    input_len: int = 24             # Input window (ERA5 hours)
    forecast_len: int = 96          # Forecast horizon (15-min steps)
    forecast_horizon_offset: int = 0  # Lead time (0 = nowcast)
    batch_size: int = 64
    num_workers: int = 4


@dataclass
class LossConfig:
    """Physics-constrained loss hyperparameters."""
    lambda_tier1: float = 0.1
    lambda_tier2: float = 0.05
    lambda_tier3: float = 0.2
    lambda_crps: float = 0.1
    extreme_wind_percentile: float = 95.0
    extreme_solar_percentile: float = 95.0
    extreme_tcc_threshold: float = 0.8
    use_crps: bool = True


@dataclass
class TrainConfig:
    """Training loop configuration."""
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_scheduler_patience: int = 10
    lr_scheduler_factor: float = 0.5
    early_stopping_patience: int = 20
    gradient_clip_val: float = 1.0
    log_every: int = 50
    val_every: int = 1
    save_dir: str = 'checkpoints'
    device: str = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    experiment_name: str = 'default'
    seed: int = 42
