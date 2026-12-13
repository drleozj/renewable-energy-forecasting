"""
P1 Experiment: Physics-Aware Full Model Training
=================================================
Train the complete PhysicsAwareForecaster (physics encoder + residual ConvLSTM)
with three-tier physics-constrained loss on Elia + ERA5.

Usage: python experiments/p1_full_model/train_full.py
"""
import sys
sys.path.insert(0, '.')

import warnings
warnings.filterwarnings('ignore')

import torch
from pathlib import Path

from src.data.dataset import WindSolarDataModule
from src.models.full_model import PhysicsAwareForecaster
from src.training.trainer import Trainer
from src.training.config import ExperimentConfig, ModelConfig, DataConfig, LossConfig, TrainConfig
from src.losses.physics_losses import PhysicsConstrainedLoss


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        free_mem = torch.cuda.mem_get_info()[0] / 1e9
        print(f"Free memory: {free_mem:.1f} GB")

    # Config
    config = ExperimentConfig(
        experiment_name='p1_full_physics_aware',
        model=ModelConfig(
            in_channels=16,
            hidden_dim=256,
            lstm_hidden=128,
            input_len=24,
            forecast_len=96,
            n_wind_targets=5,
            n_solar_targets=14,
            n_other_targets=1,
            dropout=0.2,
            wind_efficiency=0.35,
            solar_efficiency=0.15,
            wind_capacity=200.0,
            solar_capacity=500.0,
        ),
        data=DataConfig(
            era5_dir='data/raw/era5',
            elia_dir='data/raw/elia',
            input_len=24,
            forecast_len=96,
            batch_size=32,
            num_workers=0,
        ),
        loss=LossConfig(
            use_crps=False,   # Skip quantile for now; physics constraints are the primary contribution
            lambda_tier1=0.1,
            lambda_tier2=0.05,
            lambda_tier3=0.2,
            lambda_crps=0.0,
            extreme_wind_percentile=95.0,
            extreme_solar_percentile=95.0,
            extreme_tcc_threshold=0.8,
        ),
        training=TrainConfig(
            epochs=100,
            learning_rate=1e-3,
            early_stopping_patience=25,
            save_dir='checkpoints',
            device=str(device),
        ),
    )

    print("\n" + "=" * 60)
    print("P1: Physics-Aware Full Model Training")
    print("=" * 60)
    print(f"  Architecture: Physics Encoder + ConvLSTM Residual")
    print(f"  Loss: MSE + λ₁·Tier1 + λ₂·Tier2 + λ₃·Tier3")
    print(f"  λ₁={config.loss.lambda_tier1}, λ₂={config.loss.lambda_tier2}, λ₃={config.loss.lambda_tier3}")
    print(f"  λ scheduling: cosine annealing (1.0 → 0.5)")
    print(f"  Targets: 20 (1 Load + 14 Solar + 5 Wind)")

    # Load data
    print("\n[1/3] Loading data...")
    datamodule = WindSolarDataModule(
        era5_dir=config.data.era5_dir,
        elia_dir=config.data.elia_dir,
        input_len=config.data.input_len,
        forecast_len=config.data.forecast_len,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
    )
    datamodule.setup()
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    # Create model
    print("\n[2/3] Creating physics-aware model...")
    model = PhysicsAwareForecaster(
        in_channels=config.model.in_channels,
        hidden_dim=config.model.hidden_dim,
        lstm_hidden=config.model.lstm_hidden,
        input_len=config.model.input_len,
        forecast_len=config.model.forecast_len,
        n_wind_targets=config.model.n_wind_targets,
        n_solar_targets=config.model.n_solar_targets,
        n_other_targets=config.model.n_other_targets,
        grid_shape=config.model.grid_shape,
        dropout=config.model.dropout,
        wind_efficiency=config.model.wind_efficiency,
        solar_efficiency=config.model.solar_efficiency,
        wind_capacity=config.model.wind_capacity,
        solar_capacity=config.model.solar_capacity,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_physics = sum(p.numel() for p in model.physics_encoder.parameters() if p.requires_grad)
    n_residual = sum(p.numel() for p in model.residual_branch.parameters() if p.requires_grad)
    print(f"  Total parameters: {n_params:,}")
    print(f"  Physics encoder (trainable): {n_physics:,}")
    print(f"  Residual branch (trainable): {n_residual:,}")

    # Loss: full physics-constrained
    loss_fn = PhysicsConstrainedLoss(
        use_crps=config.loss.use_crps,
        lambda_tier1=config.loss.lambda_tier1,
        lambda_tier2=config.loss.lambda_tier2,
        lambda_tier3=config.loss.lambda_tier3,
        lambda_crps=config.loss.lambda_crps,
        n_wind_targets=config.model.n_wind_targets,
        n_solar_targets=config.model.n_solar_targets,
        extreme_wind_percentile=config.loss.extreme_wind_percentile,
        extreme_solar_percentile=config.loss.extreme_solar_percentile,
        extreme_tcc_threshold=config.loss.extreme_tcc_threshold,
    )

    # Train
    print("\n[3/3] Training...")
    trainer = Trainer(config)
    history = trainer.train(model, train_loader, val_loader, loss_fn)

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Test Evaluation")
    print("=" * 60)
    test_loader = datamodule.test_dataloader()
    test_metrics = trainer.validate(model, test_loader, loss_fn)

    for k, v in test_metrics.items():
        if isinstance(v, (int, float)):
            print(f"  {k:30s}: {v:.4f}")

    # Comparison summary
    print("\n" + "=" * 60)
    print("Comparison: Physics Baseline vs CNN-LSTM vs Physics-Aware")
    print("=" * 60)
    print(f"  {'Metric':<25s} {'P0 Physics':>12s} {'P1 CNN-LSTM':>12s} {'P1 Ours':>12s}")
    print(f"  {'-'*60}")
    print(f"  {'RMSE Wind (MW)':<25s} {'4253.02':>12s} {'948.03':>12s} {test_metrics.get('RMSE_wind', 0):>12.2f}")
    print(f"  {'RMSE Solar (MW)':<25s} {'496.30':>12s} {'401.80':>12s} {test_metrics.get('RMSE_solar', 0):>12.2f}")
    print(f"  {'RMSE Total (MW)':<25s} {'2169.51':>12s} {'588.02':>12s} {test_metrics.get('RMSE_total', 0):>12.2f}")

    print(f"\n✓ Training complete. Checkpoints saved to {config.training.save_dir}/{config.experiment_name}")


if __name__ == '__main__':
    main()
