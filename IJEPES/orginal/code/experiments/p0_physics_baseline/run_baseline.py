"""
P0 Experiment: Physics Baseline Evaluation
==========================================
Run the deterministic physics encoder (no trainable parameters) on test data.
Establishes the lower-bound performance that the full model must beat.

Physics relationships used:
    P_wind ∝ ½ · ρ · v³     (kinetic energy flux)
    P_solar ∝ SSRD · (1 - 0.7·TCC) · sin(α_solar)   (cloud-attenuated irradiance)

Usage: python experiments/p0_physics_baseline/run_baseline.py
"""
import sys
sys.path.insert(0, '.')

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.data.dataset import WindSolarDataModule
from src.models.physics_encoder import PhysicsEncoder
from src.evaluation.metrics import compute_all_metrics


def main():
    era5_dir = 'data/raw/era5'
    elia_dir = 'data/raw/elia'

    print("=" * 70)
    print("P0: Physics Baseline Evaluation")
    print("=" * 70)

    # Load data
    print("\n[1/3] Loading data...")
    datamodule = WindSolarDataModule(
        era5_dir=era5_dir, elia_dir=elia_dir,
        input_len=24, forecast_len=96, batch_size=64,
    )
    datamodule.setup()

    n_wind = 5
    n_solar = 14
    n_load = 1

    # Initialize physics encoder
    print(f"\n[2/3] Running physics encoder (no training)...")
    print(f"  Wind targets: {n_wind}")
    print(f"  Solar targets: {n_solar}")
    print(f"  Total targets: {datamodule.n_targets}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    physics = PhysicsEncoder(
        grid_shape=(9, 16),
        n_wind_targets=n_wind,
        n_solar_targets=n_solar,
    ).to(device)

    # Evaluate on test set
    print(f"\n[3/3] Evaluating on test set ({len(datamodule.test_ds)} samples)...")
    test_loader = datamodule.test_dataloader()

    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="Physics Baseline"):
            x = x.to(device)
            result = physics(x, forecast_len=96, input_len=24)
            all_preds.append(result['P_phys'].cpu())
            all_targets.append(y.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    # Compute metrics
    metrics = compute_all_metrics(preds, targets, n_wind_targets=n_wind)

    print(f"\n{'='*60}")
    print("Physics Baseline Results (Test Set)")
    print(f"{'='*60}")
    print(f"  RMSE Total:  {metrics['RMSE_total']:.2f} MW")
    print(f"  MAE Total:   {metrics['MAE_total']:.2f} MW")
    print(f"  NRMSE Total: {metrics['NRMSE_total']:.4f}")
    print(f"  ---")
    print(f"  RMSE Wind:   {metrics['RMSE_wind']:.2f} MW")
    print(f"  RMSE Solar:  {metrics['RMSE_solar']:.2f} MW")
    print(f"  ---")
    print(f"  NSVR:        {metrics['NSVR']:.4f} (nighttime solar violations)")
    print(f"  Skill vs Persistence: {metrics['Skill_vs_persistence']:.3f}")
    print(f"{'='*60}")

    # Save results
    output_dir = Path('experiments/p0_physics_baseline')
    torch.save({
        'metrics': metrics,
        'predictions': preds,
        'targets': targets,
    }, output_dir / 'results.pt')

    print(f"\nResults saved to {output_dir / 'results.pt'}")

    # Quick sanity checks
    print(f"\nSanity Checks:")
    # Solar should be zero at night in predictions
    night_samples = (targets[:, :, n_wind:].mean(dim=(-2, -1)) < 0.1).sum().item()
    total_samples = targets.shape[0] * targets.shape[1]
    print(f"  Nighttime timesteps: {night_samples}/{total_samples} ({100*night_samples/total_samples:.1f}%)")

    if night_samples > 0:
        night_preds_solar = preds[:, :, n_wind:][targets[:, :, n_wind:].mean(dim=-1) < 0.1]
        night_phys_violations = (night_preds_solar.abs() > 1.0).float().mean().item()
        print(f"  Physics baseline nighttime solar > 1 MW: {night_phys_violations:.4f} (should be near 0)")


if __name__ == '__main__':
    main()
