"""
Physics Encoder: deterministic, non-trainable baseline forecasts.
Computes physically-grounded wind and solar power estimates from ERA5 variables.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple


class PhysicsEncoder(nn.Module):
    """Deterministic physics encoder producing baseline wind/solar power forecasts.

    This module has NO trainable parameters — it computes physical relationships
    from ERA5 meteorological fields. Output serves as P_phys in the residual
    architecture: P_final = P_phys + ΔP.

    Physical relationships:
        P_wind ∝ ½ · ρ · v³ · A_rotor · C_p(v)
        P_solar ∝ GHI · (1 − β·tcc) · sin(α_solar)

    For spatial aggregation: inverse-distance-weighted average over grid points.
    """

    def __init__(
        self,
        grid_shape: Tuple[int, int] = (9, 16),
        n_wind_targets: int = 5,    # offshore + 4 onshore
        n_solar_targets: int = 14,   # 14 regions
        air_density_ref: float = 1.225,  # kg/m³ at sea level
        wind_efficiency: float = 0.35,   # typical turbine efficiency (Betz = 0.593 max)
        solar_efficiency: float = 0.15,  # typical panel efficiency
        wind_capacity_per_target: float = 200.0,  # MW, rough per-region estimate
        solar_capacity_per_target: float = 500.0,  # MW, rough per-region estimate
    ):
        super().__init__()
        self.grid_shape = grid_shape
        self.n_wind_targets = n_wind_targets
        self.n_solar_targets = n_solar_targets
        self.n_targets = n_wind_targets + n_solar_targets

        # Learned per-target scaling factors (small correction to fixed efficiencies)
        self.wind_scale = nn.Parameter(torch.ones(n_wind_targets) * wind_capacity_per_target,
                                        requires_grad=False)
        self.solar_scale = nn.Parameter(torch.ones(n_solar_targets) * solar_capacity_per_target,
                                         requires_grad=False)

        self.air_density_ref = air_density_ref
        self.wind_efficiency = wind_efficiency
        self.solar_efficiency = solar_efficiency

    def forward(self, era5_grid: torch.Tensor,
                forecast_len: int = 96,
                input_len: int = 24) -> Dict[str, torch.Tensor]:
        """Compute physics-based power estimates.

        Args:
            era5_grid: (B, T, C, H, W) — ERA5 physics features tensor.
                       T = input_len (ERA5 hours, e.g. 24).
                       C=16 channels from ERA5Loader.compute_physics_features().
                       Expected channel order:
                        0: ws10, 1: ws100, 2: u10, 3: v10, 4: u100, 5: v100,
                        6: t2m_celsius, 7: d2m_celsius, 8: tcc, 9: sp_hpa,
                        10: ssrd_wm2, 11: rho, 12: wind_power_10m,
                        13: wind_power_100m, 14: effective_irradiance, 15: wind_shear
            forecast_len: number of output timesteps (e.g. 96 for 24h × 15min)
            input_len: number of input ERA5 timesteps (e.g. 24)

        Returns:
            Dict with:
                'P_phys':      (B, forecast_len, n_targets) — physics baseline forecast
                'P_wind_phys': (B, forecast_len, n_wind) — wind component
                'P_solar_phys': (B, forecast_len, n_solar) — solar component
                'wind_potential': (B, T, H, W) — raw wind power potential
                'solar_potential': (B, T, H, W) — raw solar potential
        """
        B, T, C, H, W = era5_grid.shape

        # Extract physics-derived channels
        wind_power_100m = era5_grid[:, :, 13]  # (B, T, H, W)
        effective_irradiance = era5_grid[:, :, 14]  # (B, T, H, W)
        tcc = era5_grid[:, :, 8]  # cloud cover
        ssrd = era5_grid[:, :, 10]  # solar radiation W/m²

        # --- Wind: aggregate grid → per-region ---
        # Spatial mean over grid (simple; could use weighted by region proximity)
        wind_grid_mean = wind_power_100m.mean(dim=(-2, -1))  # (B, T)
        wind_grid_mean = wind_grid_mean.unsqueeze(-1).expand(-1, -1, self.n_wind_targets)

        # Scale by efficiency and capacity
        P_wind_phys = wind_grid_mean * self.wind_efficiency * self.wind_scale / 1e6  # (B, T, n_wind)

        # --- Solar ---
        # Use effective irradiance (already cloud-corrected)
        solar_grid_mean = effective_irradiance.mean(dim=(-2, -1))  # (B, T)
        solar_grid_mean = solar_grid_mean.unsqueeze(-1).expand(-1, -1, self.n_solar_targets)

        # Scale by efficiency and capacity
        P_solar_phys = solar_grid_mean * self.solar_efficiency * self.solar_scale / 1e3  # (B, T, n_solar)

        # --- Nighttime zeroing ---
        # Zero out solar when ssrd is near zero (night)
        night_mask = (ssrd.mean(dim=(-2, -1)) < 1.0).unsqueeze(-1).expand(-1, -1, self.n_solar_targets)
        P_solar_phys = torch.where(night_mask, torch.zeros_like(P_solar_phys), P_solar_phys)

        # --- Clamp to non-negative ---
        P_wind_phys = torch.clamp(P_wind_phys, min=0)
        P_solar_phys = torch.clamp(P_solar_phys, min=0)

        # Temporal expansion: ERA5 hourly → Elia 15-min
        # Each ERA5 step expands to 4 Elia steps (1h = 4 × 15min)
        upsample_factor = forecast_len // input_len  # typically 4

        P_wind_phys = P_wind_phys.repeat_interleave(upsample_factor, dim=1)  # (B, forecast_len, n_wind)
        P_solar_phys = P_solar_phys.repeat_interleave(upsample_factor, dim=1)  # (B, forecast_len, n_solar)

        # Concatenate: wind first, then solar, then load (zero placeholder)
        P_load_phys = torch.zeros(B, forecast_len, 1, device=era5_grid.device)
        P_phys = torch.cat([P_load_phys, P_solar_phys, P_wind_phys], dim=-1)

        return {
            'P_phys': P_phys,
            'P_wind_phys': P_wind_phys,
            'P_solar_phys': P_solar_phys,
            'wind_potential': wind_power_100m,
            'solar_potential': effective_irradiance,
        }
