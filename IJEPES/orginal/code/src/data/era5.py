"""
ERA5 meteorological reanalysis data loader for Belgium region.
Reads NetCDF files and extracts physics variables for the ConvLSTM backbone.
"""
import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import torch


class ERA5Loader:
    """Load and preprocess ERA5 NetCDF data for Belgium.

    Variables (9 total):
        u10, v10   — 10m wind components (m/s)
        u100, v100 — 100m wind components (m/s)
        t2m, d2m   — 2m temperature / dewpoint (K)
        tcc        — total cloud cover (0-1)
        sp         — surface pressure (Pa)
        ssrd       — surface solar radiation downwards (J/m² accumulated)
    """

    VARIABLES = ['u10', 'v10', 'u100', 'v100', 't2m', 'd2m', 'tcc', 'sp', 'ssrd']

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self._validate_files()

    def _validate_files(self):
        instant_files = sorted(self.data_dir.glob('*_instant.nc'))
        accum_files = sorted(self.data_dir.glob('*_accum.nc'))
        if not instant_files:
            raise FileNotFoundError(f"No ERA5 instant files found in {self.data_dir}")
        print(f"Found {len(instant_files)} instant + {len(accum_files)} accum files")

    def load_period(self, start: str, end: str) -> xr.Dataset:
        """Load and merge ERA5 data for a time period.

        Args:
            start, end: 'YYYY-MM' format

        Returns:
            xr.Dataset with all 9 variables, hourly resolution, dims (time, lat, lon)
        """
        start_dt = pd.Timestamp(start)
        end_dt = pd.Timestamp(end)
        months = pd.date_range(start_dt, end_dt, freq='MS')

        datasets = []
        for month in months:
            ym = month.strftime('%Y_%m')
            instant_file = self.data_dir / f'era5_belgium_{ym}_instant.nc'
            accum_file = self.data_dir / f'era5_belgium_{ym}_accum.nc'

            if not instant_file.exists():
                print(f"  [WARN] Missing: {instant_file}")
                continue

            ds_inst = xr.open_dataset(instant_file)
            if accum_file.exists():
                ds_accum = xr.open_dataset(accum_file)
                ds = xr.merge([ds_inst, ds_accum], compat='override')
            else:
                ds = ds_inst

            # Rename valid_time → time for consistency
            if 'valid_time' in ds.dims:
                ds = ds.rename({'valid_time': 'time'})

            # Drop unnecessary dimensions
            for dim in ['number', 'expver']:
                if dim in ds.dims and ds.sizes.get(dim, 1) <= 1:
                    ds = ds.isel({dim: 0})

            datasets.append(ds)

        if not datasets:
            raise ValueError(f"No ERA5 data found for {start} to {end}")

        combined = xr.concat(datasets, dim='time')
        return combined

    def compute_physics_features(self, ds: xr.Dataset) -> Dict[str, np.ndarray]:
        """Compute physics-informed features from raw ERA5 variables.

        Returns dict of numpy arrays with shape (time, lat, lon).
        """
        # Wind speed (magnitude of u,v components)
        ws10 = np.sqrt(ds['u10'].values ** 2 + ds['v10'].values ** 2)
        ws100 = np.sqrt(ds['u100'].values ** 2 + ds['v100'].values ** 2)

        # Air density (ideal gas law) — kg/m³
        R_specific = 287.058  # J/(kg·K) for dry air
        t2m_k = ds['t2m'].values
        sp_pa = ds['sp'].values
        rho = sp_pa / (R_specific * t2m_k)

        # Wind power potential ∝ ρ · v³
        wind_power_10m = 0.5 * rho * ws10 ** 3
        wind_power_100m = 0.5 * rho * ws100 ** 3

        # Solar radiation: convert accumulated J/m² to W/m² (instantaneous)
        # ssrd is accumulated over the forecast hour → divide by 3600s
        ssrd_wm2 = ds['ssrd'].values / 3600.0
        ssrd_wm2 = np.maximum(ssrd_wm2, 0)  # clip negative values

        # Effective irradiance (cloud-corrected): G_eff ∝ ssrd · (1 - tcc)
        tcc = np.clip(ds['tcc'].values, 0, 1)
        effective_irradiance = ssrd_wm2 * (1.0 - 0.7 * tcc)  # 0.7 = empirical cloud attenuation factor

        # Wind shear
        wind_shear = np.divide(ws100, ws10 + 1e-6)

        # Temperature in Celsius
        t2m_celsius = t2m_k - 273.15
        d2m_celsius = ds['d2m'].values - 273.15

        return {
            # Raw meteorological
            'ws10': ws10.astype(np.float32),
            'ws100': ws100.astype(np.float32),
            'u10': ds['u10'].values.astype(np.float32),
            'v10': ds['v10'].values.astype(np.float32),
            'u100': ds['u100'].values.astype(np.float32),
            'v100': ds['v100'].values.astype(np.float32),
            't2m_celsius': t2m_celsius.astype(np.float32),
            'd2m_celsius': d2m_celsius.astype(np.float32),
            'tcc': tcc.astype(np.float32),
            'sp_hpa': (sp_pa / 100.0).astype(np.float32),
            'ssrd_wm2': ssrd_wm2.astype(np.float32),
            # Physics-derived
            'rho': rho.astype(np.float32),
            'wind_power_10m': wind_power_10m.astype(np.float32),
            'wind_power_100m': wind_power_100m.astype(np.float32),
            'effective_irradiance': effective_irradiance.astype(np.float32),
            'wind_shear': wind_shear.astype(np.float32),
        }

    def to_tensor(self, features: Dict[str, np.ndarray]) -> torch.Tensor:
        """Convert physics features dict to a stacked tensor.

        Returns:
            Tensor of shape (T, C, H, W) where C is number of selected feature channels.
        """
        selected = ['ws10', 'ws100', 'u10', 'v10', 'u100', 'v100',
                     't2m_celsius', 'd2m_celsius', 'tcc', 'sp_hpa', 'ssrd_wm2',
                     'rho', 'wind_power_10m', 'wind_power_100m',
                     'effective_irradiance', 'wind_shear']

        channels = [features[k] for k in selected]
        tensor = np.stack(channels, axis=1)  # (T, C, H, W)
        return torch.from_numpy(tensor)

    def get_lat_lon(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return latitude and longitude arrays for the ERA5 grid."""
        sample_file = sorted(self.data_dir.glob('*_instant.nc'))[0]
        ds = xr.open_dataset(sample_file)
        return ds['latitude'].values, ds['longitude'].values

    def get_grid_shape(self) -> Tuple[int, int, int]:
        """Return (n_lat, n_lon, n_variables) for the grid."""
        return 9, 16, 9
