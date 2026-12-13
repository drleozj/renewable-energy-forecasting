"""
Combined PyTorch Dataset for Elia + ERA5 joint wind-solar forecasting.
Aligns ERA5 meteorological fields with Elia power system targets.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional
import pandas as pd


class WindSolarDataset(Dataset):
    """Dataset yielding (era5_window, targets_window) pairs.

    Input:  ERA5 field of shape (input_len, C, H, W) — meteorological history
    Output: Target power of shape (forecast_len, N_targets) — wind + solar forecasts
    """

    def __init__(
        self,
        era5_tensor: torch.Tensor,        # (T_era5, C, H, W), hourly
        era5_times: pd.DatetimeIndex,     # hourly UTC timestamps
        elia_tensor: torch.Tensor,        # (T_elia, N_targets), 15-min
        elia_times: pd.DatetimeIndex,     # 15-min UTC timestamps
        input_len: int = 24,              # input window in ERA5 steps (hours)
        forecast_len: int = 96,           # forecast horizon in Elia steps (15-min = 24h)
        forecast_horizon_offset: int = 0, # lead time (0 = nowcast, 4 = 1h ahead, etc.)
    ):
        self.era5_tensor = era5_tensor
        self.elia_tensor = elia_tensor
        self.era5_times = era5_times
        self.elia_times = elia_times
        self.input_len = input_len
        self.forecast_len = forecast_len
        self.forecast_horizon_offset = forecast_horizon_offset

        # ERA5: 1h, Elia: 15min → 4 Elia steps per ERA5 step
        self.elia_steps_per_era5 = 4

        # Build valid sample indices: ERA5 time t predicts Elia from t+offset onward
        self._build_index()

    def _build_index(self):
        """Precompute valid (era5_idx, elia_idx) pairs."""
        self.samples = []
        era5_np = self.era5_times.values.astype('datetime64[ns]')
        elia_np = self.elia_times.values.astype('datetime64[ns]')

        # For each valid ERA5 window end, find the corresponding Elia forecast start
        max_era5 = len(self.era5_times) - self.input_len
        max_elia = len(self.elia_times) - self.forecast_len - self.forecast_horizon_offset

        for i in range(max_era5):
            # The forecast start time is the end of the ERA5 window + offset
            era5_end = self.era5_times[i + self.input_len - 1]
            forecast_start_elia = era5_end + pd.Timedelta(hours=int(self.forecast_horizon_offset))

            # Find the nearest Elia index
            try:
                j = self.elia_times.get_indexer([forecast_start_elia], method='nearest')[0]
            except Exception:
                j = np.searchsorted(elia_np, forecast_start_elia.to_datetime64())

            if j < 0 or j >= max_elia:
                continue

            j = int(j)
            self.samples.append((i, j))

        print(f"Built {len(self.samples)} valid samples from ERA5+Elia alignment")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        era5_idx, elia_idx = self.samples[idx]

        # ERA5 input window: (input_len, C, H, W)
        x = self.era5_tensor[era5_idx : era5_idx + self.input_len]

        # Elia forecast window: (forecast_len, N_targets)
        y = self.elia_tensor[elia_idx : elia_idx + self.forecast_len]

        return x, y


class WindSolarDataModule:
    """Convenience wrapper for creating train/val/test dataloaders."""

    def __init__(
        self,
        era5_dir: str,
        elia_dir: str,
        input_len: int = 24,
        forecast_len: int = 96,
        forecast_horizon_offset: int = 0,
        batch_size: int = 64,
        num_workers: int = 4,
    ):
        self.era5_dir = era5_dir
        self.elia_dir = elia_dir
        self.input_len = input_len
        self.forecast_len = forecast_len
        self.forecast_horizon_offset = forecast_horizon_offset
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self):
        """Load all data and create datasets."""
        from src.data.era5 import ERA5Loader
        from src.data.elia import EliaLoader

        print("=" * 60)
        print("Loading ERA5 data...")
        self.era5_loader = ERA5Loader(self.era5_dir)
        lat, lon = self.era5_loader.get_lat_lon()
        print(f"  Grid: {len(lat)} lat × {len(lon)} lon")

        ds = self.era5_loader.load_period('2020-01', '2025-12')
        features = self.era5_loader.compute_physics_features(ds)
        self.era5_tensor = self.era5_loader.to_tensor(features)
        self.era5_times = pd.DatetimeIndex(ds['time'].values)
        print(f"  ERA5 tensor shape: {self.era5_tensor.shape}")
        print(f"  ERA5 time range: {self.era5_times[0]} to {self.era5_times[-1]}")
        self.grid_shape = (9, 16)
        self.n_features = self.era5_tensor.shape[1]

        print("\nLoading Elia data...")
        self.elia_loader = EliaLoader(self.elia_dir)
        df_all = self.elia_loader.load_all()
        self.target_names = self.elia_loader.get_target_names(df_all)
        self.elia_tensor = self.elia_loader.to_tensor(df_all)
        self.elia_times = df_all.index
        self.n_targets = self.elia_tensor.shape[1]
        print(f"\n  Elia tensor shape: {self.elia_tensor.shape}")
        print(f"  Targets ({self.n_targets}): {self.target_names}")

        # Split: train 2020-2022, val 2023, test 2024
        train_mask = (self.era5_times >= '2020-01-01') & (self.era5_times < '2023-01-01')
        val_mask = (self.era5_times >= '2023-01-01') & (self.era5_times < '2024-01-01')
        test_mask = (self.era5_times >= '2024-01-01') & (self.era5_times < '2025-01-01')

        train_era5_idx = np.where(train_mask)[0]
        val_era5_idx = np.where(val_mask)[0]
        test_era5_idx = np.where(test_mask)[0]

        print(f"\n  Train ERA5 hours: {len(train_era5_idx)} ({train_era5_idx[0]}→{train_era5_idx[-1]})")
        print(f"  Val   ERA5 hours: {len(val_era5_idx)} ({val_era5_idx[0]}→{val_era5_idx[-1]})")
        print(f"  Test  ERA5 hours: {len(test_era5_idx)} ({test_era5_idx[0]}→{test_era5_idx[-1]})")

        # Create datasets
        self.train_ds = WindSolarDataset(
            self.era5_tensor[train_era5_idx[0]:train_era5_idx[-1]+1],
            self.era5_times[train_era5_idx[0]:train_era5_idx[-1]+1],
            self.elia_tensor, self.elia_times,
            self.input_len, self.forecast_len, self.forecast_horizon_offset,
        )
        self.val_ds = WindSolarDataset(
            self.era5_tensor[val_era5_idx[0]:val_era5_idx[-1]+1],
            self.era5_times[val_era5_idx[0]:val_era5_idx[-1]+1],
            self.elia_tensor, self.elia_times,
            self.input_len, self.forecast_len, self.forecast_horizon_offset,
        )
        self.test_ds = WindSolarDataset(
            self.era5_tensor[test_era5_idx[0]:test_era5_idx[-1]+1],
            self.era5_times[test_era5_idx[0]:test_era5_idx[-1]+1],
            self.elia_tensor, self.elia_times,
            self.input_len, self.forecast_len, self.forecast_horizon_offset,
        )

        return self

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )

    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )
