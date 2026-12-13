"""
P0 Experiment: Data Preprocessing & Validation
==============================================
1. Read all ERA5 NetCDF files → extract physics features
2. Read all Elia CSV files → align targets
3. Merge on time index → create train/val/test split
4. Save preprocessed tensors for downstream experiments

Usage: python experiments/p0_preprocessing/preprocess.py
"""
import sys
sys.path.insert(0, '.')

import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
import pandas as pd
from pathlib import Path

from src.data.era5 import ERA5Loader
from src.data.elia import EliaLoader
from src.data.dataset import WindSolarDataModule


def main():
    era5_dir = 'data/raw/era5'
    elia_dir = 'data/raw/elia'
    output_dir = Path('data/processed')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("P0: Data Preprocessing")
    print("=" * 70)

    # --- Step 1: Load ERA5 ---
    print("\n[1/5] Loading ERA5 meteorological data...")
    era5 = ERA5Loader(era5_dir)
    lat, lon = era5.get_lat_lon()
    print(f"  Grid: {len(lat)} lat × {len(lon)} lon")
    print(f"  Lat range: {lat.min():.2f} – {lat.max():.2f}")
    print(f"  Lon range: {lon.min():.2f} – {lon.max():.2f}")

    ds = era5.load_period('2020-01', '2025-12')
    print(f"  Loaded {len(ds['time'])} hourly timesteps")
    print(f"  Time range: {ds['time'].values[0]} to {ds['time'].values[-1]}")

    # --- Step 2: Compute physics features ---
    print("\n[2/5] Computing physics features...")
    features = era5.compute_physics_features(ds)
    era5_tensor = era5.to_tensor(features)
    era5_times = pd.DatetimeIndex(ds['time'].values)
    print(f"  ERA5 tensor shape: {era5_tensor.shape}  (T, C, H, W)")
    print(f"  Channels: ws10, ws100, u10, v10, u100, v100, t2m, d2m, tcc, sp, ssrd, rho, wp10, wp100, eff_irr, shear")

    # --- Step 3: Load Elia ---
    print("\n[3/5] Loading Elia power data...")
    elia = EliaLoader(elia_dir)
    df_all = elia.load_all()
    elia_tensor = elia.to_tensor(df_all)
    elia_times = df_all.index
    target_names = elia.get_target_names(df_all)
    print(f"  Elia tensor shape: {elia_tensor.shape}  (T, N_targets)")
    print(f"  N_targets: {len(target_names)}")

    # --- Step 4: Data quality report ---
    print("\n[4/5] Data quality report...")
    print(f"  ERA5 missing: {(era5_tensor != era5_tensor).any().item()}")  # NaN check
    print(f"  Elia missing rate: {(elia_tensor != elia_tensor).float().mean().item():.4f}")

    # Target statistics
    for i, name in enumerate(target_names):
        col = elia_tensor[:, i]
        nonzero = (col > 0.001).float().mean().item()
        print(f"  {name:40s}: mean={col.mean().item():7.1f} max={col.max().item():7.1f} nonzero={nonzero:.2%}")

    # --- Step 5: Create datasets ---
    print("\n[5/5] Creating train/val/test datasets...")
    datamodule = WindSolarDataModule(
        era5_dir=era5_dir,
        elia_dir=elia_dir,
        input_len=24,
        forecast_len=96,
        batch_size=64,
    )
    datamodule.setup()

    # --- Save preprocessed data ---
    print("\nSaving preprocessed data...")
    torch.save({
        'era5_tensor': era5_tensor,
        'era5_times': era5_times,
        'elia_tensor': elia_tensor,
        'elia_times': elia_times,
        'target_names': target_names,
        'grid_shape': (9, 16),
        'n_features': era5_tensor.shape[1],
        'n_targets': elia_tensor.shape[1],
    }, output_dir / 'preprocessed.pt')

    print(f"\n✓ Preprocessing complete. Data saved to {output_dir / 'preprocessed.pt'}")
    print(f"  ERA5: {era5_tensor.shape}")
    print(f"  Elia: {elia_tensor.shape}")
    print(f"  Train samples: {len(datamodule.train_ds)}")
    print(f"  Val samples:   {len(datamodule.val_ds)}")
    print(f"  Test samples:  {len(datamodule.test_ds)}")


if __name__ == '__main__':
    main()
