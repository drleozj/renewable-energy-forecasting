"""
Evaluation metrics for wind + solar joint forecasting.
"""
import torch
import numpy as np
from typing import Dict, Tuple


def compute_all_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    n_wind_targets: int = 5,
) -> Dict[str, float]:
    """Compute comprehensive evaluation metrics.

    Args:
        preds:   (N, T_out, n_targets) predicted values
        targets: (N, T_out, n_targets) ground truth
        n_wind_targets: number of wind forecast series (first N columns)

    Returns:
        Dict of metric name → scalar value
    """
    n_targets = preds.shape[-1]
    n_solar_targets = n_targets - n_wind_targets

    # --- Overall ---
    rmse_total = rmse(preds, targets)
    mae_total = mae(preds, targets)

    # --- Wind ---
    preds_wind = preds[:, :, :n_wind_targets]
    targets_wind = targets[:, :, :n_wind_targets]
    rmse_wind = rmse(preds_wind, targets_wind)
    mae_wind = mae(preds_wind, targets_wind)

    # --- Solar ---
    preds_solar = preds[:, :, n_wind_targets:]
    targets_solar = targets[:, :, n_wind_targets:]
    rmse_solar = rmse(preds_solar, targets_solar)
    mae_solar = mae(preds_solar, targets_solar)

    # --- NRMSE (normalized by target range) ---
    target_range = targets.max() - targets.min()
    nrmse_total = rmse_total / (target_range + 1e-6)

    # --- Physical consistency metrics ---
    nsvr = nighttime_solar_violation_rate(preds_solar, targets_solar)

    # --- Skill score vs persistence ---
    persistence_preds = targets[:, :-1, :]
    persistence_targets = targets[:, 1:, :]
    rmse_persist = rmse(persistence_preds, persistence_targets)
    skill_score = 1.0 - rmse_total / (rmse_persist + 1e-6)

    return {
        'RMSE_total': rmse_total,
        'MAE_total': mae_total,
        'NRMSE_total': nrmse_total,
        'RMSE_wind': rmse_wind,
        'MAE_wind': mae_wind,
        'RMSE_solar': rmse_solar,
        'MAE_solar': mae_solar,
        'NSVR': nsvr,
        'Skill_vs_persistence': skill_score,
    }


def rmse(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Root Mean Squared Error."""
    return torch.sqrt(((preds - targets) ** 2).mean()).item()


def mae(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean Absolute Error."""
    return (preds - targets).abs().mean().item()


def nighttime_solar_violation_rate(
    preds_solar: torch.Tensor,
    targets_solar: torch.Tensor,
    threshold: float = 0.01,
) -> float:
    """Fraction of timesteps where solar prediction > threshold
    when actual solar is near zero (nighttime proxy).

    Lower is better. 0 = no nighttime violations.
    """
    # Night: when target is essentially zero
    is_night = targets_solar.abs().mean(dim=-1) < threshold  # (N, T)

    if is_night.sum() == 0:
        return 0.0

    night_preds = preds_solar[is_night]
    violations = (night_preds.abs() > threshold).float().mean().item()

    return violations


def crps(quantile_preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Continuous Ranked Probability Score.

    Args:
        quantile_preds: (N, n_targets, n_quantiles, T_out)
        targets: (N, T_out, n_targets)

    Returns:
        CRPS (lower is better)
    """
    n_quantiles = quantile_preds.shape[2]
    q_levels = torch.linspace(0.01, 0.99, n_quantiles, device=quantile_preds.device)

    y = targets.permute(0, 2, 1).unsqueeze(2)  # (N, n_targets, 1, T_out)
    q = quantile_preds  # (N, n_targets, n_quantiles, T_out)

    # Pinball loss per quantile
    errors = y - q
    pinball = torch.max(q_levels.view(1, 1, -1, 1) * errors,
                        (q_levels.view(1, 1, -1, 1) - 1) * errors)

    # Integrate over quantiles (trapezoidal rule approximation)
    crps_val = pinball.mean(dim=(0, 1, 3))  # average over N, targets, T
    crps_val = crps_val.mean()  # average over quantiles

    return crps_val.item()


def prediction_interval_coverage(
    lower: torch.Tensor,
    upper: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """Prediction Interval Coverage Probability (PICP).

    Fraction of observations falling within [lower, upper].
    Nominal coverage should match the quantile levels used.
    """
    covered = ((targets >= lower) & (targets <= upper)).float().mean()
    return covered.item()
