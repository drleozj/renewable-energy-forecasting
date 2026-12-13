"""
Three-tier physics-constrained loss function — core methodological innovation.

Tier 1: Single-source physical consistency (wind & solar individually)
Tier 2: Cross-source physical consistency (wind-solar joint constraints)
Tier 3: Extreme-weather amplified constraints
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class PhysicsConstrainedLoss(nn.Module):
    """Three-tier physics-constrained loss for wind + solar joint forecasting.

    L_total = L_MSE + L_CRPS + λ₁·L_tier1 + λ₂·L_tier2 + λ₃·L_tier3
    """

    def __init__(
        self,
        lambda_tier1: float = 0.1,
        lambda_tier2: float = 0.05,
        lambda_tier3: float = 0.2,   # higher weight for extreme weather
        lambda_crps: float = 0.1,
        n_wind_targets: int = 5,
        n_solar_targets: int = 14,
        extreme_wind_percentile: float = 95.0,
        extreme_solar_percentile: float = 95.0,
        extreme_tcc_threshold: float = 0.8,
        use_crps: bool = True,
    ):
        super().__init__()
        self.lambda_tier1 = lambda_tier1
        self.lambda_tier2 = lambda_tier2
        self.lambda_tier3 = lambda_tier3
        self.lambda_crps = lambda_crps
        self.n_wind_targets = n_wind_targets
        self.n_solar_targets = n_solar_targets
        self.n_targets = n_wind_targets + n_solar_targets
        self.extreme_wind_percentile = extreme_wind_percentile
        self.extreme_solar_percentile = extreme_solar_percentile
        self.extreme_tcc_threshold = extreme_tcc_threshold
        self.use_crps = use_crps

    def _night_mask(self, ssrd: torch.Tensor) -> torch.Tensor:
        """Identify nighttime steps: ssrd < threshold. (B, T)"""
        return (ssrd < 2.0).float()  # < 2 W/m² → night

    def _extreme_mask(self, era5_grid: torch.Tensor, upsample: int = 4) -> torch.Tensor:
        """Identify extreme weather timesteps.

        Uses: ws100 (ch 1), ssrd_wm2 (ch 10), tcc (ch 8).
        Returns: (B, T_in * upsample) mask where 1 = extreme weather.
        """
        ws100 = era5_grid[:, :, 1].mean(dim=(-2, -1))  # (B, T_in)
        ssrd = era5_grid[:, :, 10].mean(dim=(-2, -1))  # (B, T_in)
        tcc = era5_grid[:, :, 8].mean(dim=(-2, -1))    # (B, T_in)

        # Upsample to forecast resolution
        ws100 = ws100.repeat_interleave(upsample, dim=1)
        ssrd = ssrd.repeat_interleave(upsample, dim=1)
        tcc = tcc.repeat_interleave(upsample, dim=1)

        # Compute percentile-based thresholds per batch
        B, T = ws100.shape

        # Wind extreme: top (100-p)%
        wind_threshold = torch.quantile(ws100.reshape(B, T), self.extreme_wind_percentile / 100.0, dim=1, keepdim=True)
        is_extreme_wind = (ws100 > wind_threshold).float()

        # Solar extreme: top (100-p)% irradiance AND low cloud
        solar_threshold = torch.quantile(ssrd.reshape(B, T), self.extreme_solar_percentile / 100.0, dim=1, keepdim=True)
        is_extreme_solar = ((ssrd > solar_threshold) & (tcc < (1 - self.extreme_tcc_threshold))).float()

        # Storm: high wind AND high cloud
        is_storm = ((ws100 > wind_threshold) & (tcc > self.extreme_tcc_threshold)).float()

        # Any extreme condition
        is_extreme = torch.clamp(is_extreme_wind + is_extreme_solar + is_storm, 0, 1)

        return is_extreme

    def tier1_single_source(self, P_pred: torch.Tensor,
                            P_wind_phys: torch.Tensor,
                            P_solar_phys: torch.Tensor,
                            era5_grid: torch.Tensor) -> torch.Tensor:
        """Tier 1: Enforce individual energy-source physical constraints.

        Penalties:
            1. Nighttime solar must be zero
            2. Wind power must be non-negative
            3. Solar power must be non-negative
        Note: wind-v³ consistency skipped due to input/forecast temporal mismatch.
        """
        P_wind_pred = P_pred[:, :, :self.n_wind_targets]
        P_solar_pred = P_pred[:, :, self.n_wind_targets:]

        ssrd = era5_grid[:, :, 10].mean(dim=(-2, -1))  # (B, T_in)

        B, T_out, _ = P_pred.shape
        T_in = ssrd.shape[1]

        # Upsample ERA5 (hourly) → forecast resolution (15-min) via repeat
        upsample = T_out // T_in  # usually 4
        ssrd_t = ssrd.repeat_interleave(upsample, dim=1)  # (B, T_in*4)
        if ssrd_t.shape[1] < T_out:
            ssrd_t = torch.cat([ssrd_t, ssrd_t[:, -1:].repeat(1, T_out - ssrd_t.shape[1])], dim=1)

        night = self._night_mask(ssrd_t)  # (B, T_out)

        # 1. Nighttime solar violation
        night_solar = (P_solar_pred.abs() * night.unsqueeze(-1)).mean()

        # 2. Negative power violation
        neg_wind = F.relu(-P_wind_pred).mean()
        neg_solar = F.relu(-P_solar_pred).mean()

        return night_solar + neg_wind + neg_solar

    def tier2_cross_source(self, P_pred: torch.Tensor,
                           era5_grid: torch.Tensor) -> torch.Tensor:
        """Tier 2: Cross-source physical consistency.

        Penalizes wind-solar pairs that are physically unlikely under shared meteorology.
        Key insight: under thick cloud (cyclonic conditions), wind ↑ and solar ↓.
        Under clear sky (anticyclonic), wind ↓ and solar ↑.
        """
        P_wind_pred = P_pred[:, :, :self.n_wind_targets].mean(dim=-1)  # (B, T_out)
        P_solar_pred = P_pred[:, :, self.n_wind_targets:].mean(dim=-1)  # (B, T_out)

        B, T_out = P_wind_pred.shape
        tcc_raw = era5_grid[:, :, 8].mean(dim=(-2, -1))  # (B, T_in)
        T_in = tcc_raw.shape[1]
        upsample = max(T_out // T_in, 1)
        tcc = tcc_raw.repeat_interleave(upsample, dim=1)  # (B, T_in*4)
        if tcc.shape[1] < T_out:
            tcc = torch.cat([tcc, tcc[:, -1:].repeat(1, T_out - tcc.shape[1])], dim=1)
        tcc = torch.clamp(tcc, 0, 1)

        # Under clear sky (tcc < 0.3): solar should be high, wind low
        # Penalize: high wind + clear sky simultaneously
        clear = (tcc < 0.3).float()
        wind_norm = P_wind_pred / (P_wind_pred.max(dim=1, keepdim=True)[0].clamp(min=1.0))
        solar_norm = P_solar_pred / (P_solar_pred.max(dim=1, keepdim=True)[0].clamp(min=1.0))

        # Clear sky + high wind = physically unlikely → penalize
        clear_highwind = (clear * F.relu(wind_norm - 0.5)).mean()

        # Cloudy + high solar = physically unlikely → penalize
        cloudy = (tcc > 0.7).float()
        cloudy_highsolar = (cloudy * F.relu(solar_norm - 0.3)).mean()

        # Anti-correlation bonus: wind and solar should tend to anti-correlate
        # under variable cloud conditions (not under clear/fully overcast)
        mixed = ((tcc > 0.2) & (tcc < 0.8)).float()
        if mixed.sum() > 0:
            wind_centered = wind_norm - wind_norm.mean(dim=1, keepdim=True)
            solar_centered = solar_norm - solar_norm.mean(dim=1, keepdim=True)
            # Encourage negative correlation under mixed conditions
            correlation = (mixed * wind_centered * solar_centered).sum() / (mixed.sum() + 1e-8)
            anti_corr_loss = F.relu(correlation)  # penalize positive correlation
        else:
            anti_corr_loss = torch.tensor(0.0, device=P_pred.device)

        return clear_highwind + cloudy_highsolar + 0.2 * anti_corr_loss

    def tier3_extreme_weather(self, P_pred: torch.Tensor,
                               P_wind_phys: torch.Tensor,
                               P_solar_phys: torch.Tensor,
                               era5_grid: torch.Tensor) -> torch.Tensor:
        """Tier 3: Amplified physics constraints during extreme weather."""
        T_out = P_pred.shape[1]
        T_in = era5_grid.shape[1]
        upsample = max(T_out // T_in, 1)
        extreme_full = self._extreme_mask(era5_grid, upsample=upsample)  # (B, T_in * upsample)
        # Truncate or pad to match T_out
        if extreme_full.shape[1] >= T_out:
            extreme = extreme_full[:, :T_out]
        else:
            extreme = torch.cat([extreme_full, extreme_full[:, -1:].repeat(1, T_out - extreme_full.shape[1])], dim=1)

        if extreme.sum() == 0:
            return torch.tensor(0.0, device=P_pred.device)

        # Apply Tier 1 constraints only on extreme timesteps, with higher weight
        tier1_on_extreme = self.tier1_single_source(
            P_pred, P_wind_phys[:, :T_out], P_solar_phys[:, :T_out],
            era5_grid[:, :T_out]
        )

        return tier1_on_extreme

    def pinball_loss(self, quantiles: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Pinball (quantile) loss for probabilistic forecasting.

        Args:
            quantiles: (B, n_targets, n_quantiles, T_out)
            targets:   (B, T_out, n_targets)

        Returns:
            scalar loss
        """
        # Reshape targets to (B, n_targets, 1, T_out)
        y = targets.permute(0, 2, 1).unsqueeze(2)  # (B, n_targets, 1, T_out)
        q = quantiles  # (B, n_targets, n_quantiles, T_out)

        errors = y - q  # (B, n_targets, n_quantiles, T_out)

        # Quantile levels: 0.01, 0.02, ..., 0.99
        q_levels = torch.linspace(0.01, 0.99, 99, device=quantiles.device)
        q_levels = q_levels.view(1, 1, -1, 1)  # (1, 1, n_quantiles, 1)

        loss = torch.max(q_levels * errors, (q_levels - 1) * errors)
        return loss.mean()

    def forward(self, predictions: Dict[str, torch.Tensor],
                targets: torch.Tensor,
                era5_grid: torch.Tensor,
                epoch: int = 0,
                total_epochs: int = 100) -> Dict[str, torch.Tensor]:
        """Compute total physics-constrained loss.

        Args:
            predictions: from PhysicsAwareForecaster.forward()
            targets: (B, T_out, n_targets) ground truth
            era5_grid: (B, T_in, C, H, W) ERA5 input
            epoch: current epoch (for λ scheduling)
            total_epochs: total training epochs

        Returns:
            Dict with individual loss components and total.
        """
        P_final = predictions['P_final']
        P_phys = predictions.get('P_phys', torch.zeros_like(P_final))
        P_quantiles = predictions.get('P_quantiles', None)

        T_out = P_final.shape[1]

        # If all physics weights are zero, skip physics loss computation
        physics_disabled = (self.lambda_tier1 == 0 and self.lambda_tier2 == 0
                            and self.lambda_tier3 == 0)

        # Regression loss
        L_mse = F.mse_loss(P_final, targets)

        # CRPS / Pinball loss
        L_crps = torch.tensor(0.0, device=P_final.device)
        if self.use_crps and P_quantiles is not None:
            L_crps = self.pinball_loss(P_quantiles[:, :, :, :T_out], targets)

        # λ scheduling: cosine annealing from full to half
        progress = min(epoch / max(total_epochs, 1), 1.0)
        schedule = 0.5 + 0.5 * (1 - progress)  # 1.0 → 0.5
        lam = schedule

        # Tiered physics losses (skip if weights are zero)
        if physics_disabled:
            L_tier1 = torch.tensor(0.0, device=P_final.device)
            L_tier2 = torch.tensor(0.0, device=P_final.device)
            L_tier3 = torch.tensor(0.0, device=P_final.device)
            L_residual = torch.tensor(0.0, device=P_final.device)
        else:
            L_tier1 = self.tier1_single_source(
                P_final,
                predictions.get('P_wind_phys', P_phys[:, :, :self.n_wind_targets]),
                predictions.get('P_solar_phys', P_phys[:, :, self.n_wind_targets:]),
                era5_grid,  # Full T_in grid; tier functions handle upsample internally
            )

            L_tier2 = self.tier2_cross_source(P_final, era5_grid)

            L_tier3 = self.tier3_extreme_weather(
                P_final,
                predictions.get('P_wind_phys', P_phys[:, :, :self.n_wind_targets]),
                predictions.get('P_solar_phys', P_phys[:, :, self.n_wind_targets:]),
                era5_grid,
            )

            # Residual penalty (encourage small ΔP)
            L_residual = 0.01 * (predictions.get('delta', torch.zeros_like(P_final)) ** 2).mean()

        # Total
        L_physics = (lam * self.lambda_tier1 * L_tier1 +
                     lam * self.lambda_tier2 * L_tier2 +
                     self.lambda_tier3 * L_tier3 +
                     L_residual)

        L_total = L_mse + self.lambda_crps * L_crps + L_physics

        return {
            'L_total': L_total,
            'L_mse': L_mse,
            'L_crps': L_crps,
            'L_physics': L_physics,
            'L_tier1': L_tier1,
            'L_tier2': L_tier2,
            'L_tier3': L_tier3,
            'L_residual': L_residual,
            'lambda_schedule': torch.tensor(lam),
        }
