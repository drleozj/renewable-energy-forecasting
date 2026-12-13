"""
P1 Experiment: Pure CNN-LSTM Baseline Training
===============================================
Train the pure data-driven CNN-LSTM (no physics) on Elia + ERA5.
Establishes the upper bound for what pure DL can achieve without physics-awareness.

Usage: python experiments/p1_cnn_lstm_baseline/train_baseline.py
"""
import sys
sys.path.insert(0, '.')

import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from pathlib import Path

from src.data.dataset import WindSolarDataModule
from src.models.baselines import PureCNNLSTM
from src.training.trainer import Trainer
from src.training.config import ExperimentConfig, ModelConfig, DataConfig, LossConfig, TrainConfig
from src.losses.physics_losses import PhysicsConstrainedLoss


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    # Config
    config = ExperimentConfig(
        experiment_name='p1_cnn_lstm_baseline',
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
        ),
        data=DataConfig(
            era5_dir='data/raw/era5',
            elia_dir='data/raw/elia',
            input_len=24,
            forecast_len=96,
            batch_size=32,
            num_workers=0,   # 0 = main process loading (avoids CUDA multiprocessing issues)
        ),
        loss=LossConfig(
            use_crps=False,   # Pure DL: MSE only, no physics
            lambda_tier1=0.0,
            lambda_tier2=0.0,
            lambda_tier3=0.0,
        ),
        training=TrainConfig(
            epochs=100,
            learning_rate=1e-3,
            early_stopping_patience=20,
            save_dir='checkpoints',
            device=str(device),
        ),
    )

    print("\n" + "=" * 60)
    print("P1: Pure CNN-LSTM Baseline Training")
    print("=" * 60)
    print(f"  Model: CNN-LSTM (no physics encoder, MSE loss only)")
    print(f"  Targets: 20 (1 Load + 14 Solar + 5 Wind)")
    print(f"  Input: 24h ERA5 → Output: 24h × 15min forecasts")
    print(f"  Batch size: {config.data.batch_size}")
    print(f"  Epochs: {config.training.epochs}")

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
    print("\n[2/3] Creating model...")
    model = PureCNNLSTM(
        in_channels=config.model.in_channels,
        hidden_dim=config.model.hidden_dim,
        lstm_hidden=config.model.lstm_hidden,
        forecast_len=config.model.forecast_len,
        n_targets=datamodule.n_targets,
        dropout=config.model.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    # Loss: MSE only (no physics constraints)
    loss_fn = PhysicsConstrainedLoss(
        use_crps=False,
        lambda_tier1=0.0,
        lambda_tier2=0.0,
        lambda_tier3=0.0,
        n_wind_targets=config.model.n_wind_targets,
        n_solar_targets=config.model.n_solar_targets,
    )

    # Train
    print("\n[3/3] Training...")
    trainer = Trainer(config)
    history = trainer.train(model, train_loader, val_loader, loss_fn)

    # Final evaluation on test set
    print("\n" + "=" * 60)
    print("Final Test Evaluation")
    print("=" * 60)
    test_loader = datamodule.test_dataloader()
    test_metrics = trainer.validate(model, test_loader, loss_fn)

    for k, v in test_metrics.items():
        if isinstance(v, (int, float)):
            print(f"  {k:30s}: {v:.4f}")

    print(f"\n✓ Training complete. Checkpoints saved to {config.training.save_dir}/{config.experiment_name}")


if __name__ == '__main__':
    main()
