"""
Full Physics-Aware Residual Forecasting Model.
Combines deterministic PhysicsEncoder + trainable ResidualBranch.
"""
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional


class PhysicsAwareForecaster(nn.Module):
    """Complete model: P_final = P_phys + ΔP.

    Architecture:
        ERA5 Grid → [Physics Encoder] ──→ P_phys
                  → [Conv Encoder] → [LSTM Decoder] → ΔP
                  → P_final = P_phys + ΔP

    With three-tier physics-constrained loss support.
    """

    def __init__(
        self,
        in_channels: int = 16,
        hidden_dim: int = 256,
        lstm_hidden: int = 128,
        input_len: int = 24,
        forecast_len: int = 96,
        n_wind_targets: int = 5,
        n_solar_targets: int = 14,
        n_other_targets: int = 1,   # Load (not predicted by physics encoder)
        grid_shape: Tuple[int, int] = (9, 16),
        dropout: float = 0.1,
        wind_efficiency: float = 0.35,
        solar_efficiency: float = 0.15,
        wind_capacity: float = 200.0,
        solar_capacity: float = 500.0,
    ):
        super().__init__()

        self.n_wind_targets = n_wind_targets
        self.n_solar_targets = n_solar_targets
        self.n_other_targets = n_other_targets
        self.n_targets = n_wind_targets + n_solar_targets + n_other_targets
        self.forecast_len = forecast_len
        self.input_len = input_len
        self.grid_shape = grid_shape

        from src.models.physics_encoder import PhysicsEncoder
        from src.models.residual_branch import ResidualBranch

        self.physics_encoder = PhysicsEncoder(
            grid_shape=grid_shape,
            n_wind_targets=n_wind_targets,
            n_solar_targets=n_solar_targets,
            wind_efficiency=wind_efficiency,
            solar_efficiency=solar_efficiency,
            wind_capacity_per_target=wind_capacity,
            solar_capacity_per_target=solar_capacity,
        )

        self.residual_branch = ResidualBranch(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            lstm_hidden=lstm_hidden,
            forecast_len=forecast_len,
            n_targets=self.n_targets,
            grid_shape=grid_shape,
            dropout=dropout,
        )

        # Quantile head for probabilistic forecasting
        # Input: ConvEncoder output (hidden_dim) → Quantile forecast
        self.n_quantiles = 99
        self.quantile_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.n_targets * self.n_quantiles),
        )

        # Initialize residual branch near zero
        self._init_residual_small()

    def _init_residual_small(self):
        """Initialize residual branch output layer with small weights
        so that initial predictions ≈ physics baseline."""
        last_layer = self.residual_branch.decoder.head[-1]  # Last Linear
        nn.init.normal_(last_layer.weight, mean=0, std=1e-4)
        nn.init.zeros_(last_layer.bias)

    def forward(self, era5_grid: torch.Tensor,
                return_components: bool = False) -> Dict[str, torch.Tensor]:
        """
        Args:
            era5_grid: (B, T_in, C, H, W)
            return_components: if True, also return P_phys and ΔP separately

        Returns:
            Dict with:
                'P_final':     (B, T_out, n_targets)
                'P_quantiles': (B, n_targets, n_quantiles, T_out) or None
                'P_phys':      (B, T_out, n_targets) [if return_components]
                'delta':       (B, T_out, n_targets) [if return_components]
        """
        phys_out = self.physics_encoder(era5_grid,
                                         forecast_len=self.forecast_len,
                                         input_len=self.input_len)
        P_phys = phys_out['P_phys']  # (B, T, n_targets)

        delta = self.residual_branch(era5_grid)  # (B, T_out, n_targets)
        P_final = P_phys + delta

        # Quantile prediction (simplified: skip for now, return None)
        # TODO: implement proper per-timestep quantile head later
        P_quantiles = None

        result = {
            'P_final': P_final,
            'P_quantiles': P_quantiles,
        }

        if return_components:
            result['P_phys'] = P_phys
            result['delta'] = delta
            result.update({k: phys_out[k] for k in ['P_wind_phys', 'P_solar_phys',
                                                      'wind_potential', 'solar_potential']})

        return result
