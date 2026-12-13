"""
Elia Belgian grid data loader.
Handles load, solar (14 regions), and wind (offshore/onshore) CSV files.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
import torch


class EliaLoader:
    """Load and preprocess Elia Belgian TSO data.

    Data structure:
        - Load:   National total (1 series), 15-min resolution
        - Solar:  14 regions (Belgium, Flanders, Wallonia + 11 provinces), 15-min
        - Wind:   5 sub-series (1 offshore + 4 onshore), 15-min, ends 2022-01
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

    def load_load(self) -> pd.DataFrame:
        """Load national electricity load data."""
        fpath = self.data_dir / 'elia_load_2020_2025.csv'
        if not fpath.exists():
            raise FileNotFoundError(f"Load file not found: {fpath}")

        df = pd.read_csv(fpath, sep=';', encoding='utf-8-sig')
        # Parse datetime (handles timezone offset in ISO 8601)
        df['Datetime'] = pd.to_datetime(df['Datetime'].str.strip('"'), utc=True)
        df = df.set_index('Datetime').sort_index()
        return df[['Total Load']]  # Keep only actual load

    def load_solar(self) -> pd.DataFrame:
        """Load regional solar generation data.

        Returns DataFrame with columns for each region's actual solar generation.
        """
        fpath = self.data_dir / 'elia_solar_2020_2025.csv'
        if not fpath.exists():
            raise FileNotFoundError(f"Solar file not found: {fpath}")

        df = pd.read_csv(fpath, sep=';', encoding='utf-8-sig', low_memory=False)
        df['Datetime'] = pd.to_datetime(df['Datetime'].str.strip('"'), utc=True)

        # Pivot: Region × Datetime → columns per region
        # Filter to "Measured & Upscaled" (actual generation)
        df_solar = df.pivot_table(
            index='Datetime',
            columns='Region',
            values='Measured & Upscaled',
            aggfunc='first'
        ).sort_index()

        # Rename columns
        df_solar.columns = [f"solar_{c.replace(' ', '_')}" for c in df_solar.columns]
        return df_solar.astype(np.float32)

    def load_wind(self) -> pd.DataFrame:
        """Load wind generation data with offshore/onshore separation.

        Returns DataFrame with columns for each wind sub-series.
        """
        fpath = self.data_dir / 'elia_wind_2020_2025.csv'
        if not fpath.exists():
            raise FileNotFoundError(f"Wind file not found: {fpath}")

        df = pd.read_csv(fpath, sep=';', encoding='utf-8-sig', low_memory=False)
        df['Datetime'] = pd.to_datetime(df['Datetime'].str.strip('"'), utc=True)

        # Create composite key: Region + Offshore/Onshore + GridConnectionType
        offshore_col = 'Offshore/onshore'
        grid_col = 'Grid connection type'
        df['key'] = df.apply(
            lambda r: f"wind_{r.get(offshore_col, '')}_{r.get('Region', '')}_{r.get(grid_col, '')}",
            axis=1
        )
        # Clean key names
        df['key'] = df['key'].str.replace(' ', '_').str.replace('__', '_').str.strip('_').str.replace('/', '_')

        df_wind = df.pivot_table(
            index='Datetime',
            columns='key',
            values='Measured & Upscaled',
            aggfunc='first'
        ).sort_index()

        return df_wind.astype(np.float32)

    def load_all(self) -> pd.DataFrame:
        """Load all Elia data and merge on common datetime index.

        Returns:
            DataFrame with all target series as columns, 15-min UTC index.
        """
        print("Loading Elia load data...")
        df_load = self.load_load()
        print(f"  Load: {df_load.shape[0]} rows, {df_load.shape[1]} cols")

        print("Loading Elia solar data...")
        df_solar = self.load_solar()
        print(f"  Solar: {df_solar.shape[0]} rows, {df_solar.shape[1]} cols")

        print("Loading Elia wind data...")
        df_wind = self.load_wind()
        print(f"  Wind: {df_wind.shape[0]} rows, {df_wind.shape[1]} cols")

        # Merge on time index (inner join)
        df_all = df_load.join(df_solar, how='inner').join(df_wind, how='inner')
        df_all = df_all.dropna(how='all')

        print(f"  Merged: {df_all.shape[0]} rows, {df_all.shape[1]} cols")
        print(f"  Time range: {df_all.index[0]} to {df_all.index[-1]}")
        print(f"  Missing ratio: {df_all.isna().mean().mean():.4f}")

        return df_all

    def get_target_names(self, df: pd.DataFrame) -> list:
        """Return ordered list of target column names."""
        return list(df.columns)

    def to_tensor(self, df: pd.DataFrame) -> torch.Tensor:
        """Convert DataFrame to tensor of shape (T, N_targets)."""
        values = df.fillna(0.0).values
        return torch.from_numpy(values.astype(np.float32))
