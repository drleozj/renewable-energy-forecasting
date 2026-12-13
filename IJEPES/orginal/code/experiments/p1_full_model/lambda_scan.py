"""
Lambda scan: test different physics constraint weights.
λ ∈ {1.0, 5.0, 10.0} — to determine if constraints were simply too weak.
"""
import sys; sys.path.insert(0, '.')
import warnings; warnings.filterwarnings('ignore')
import torch
from src.data.dataset import WindSolarDataModule
from src.models.full_model import PhysicsAwareForecaster
from src.training.trainer import Trainer
from src.training.config import ExperimentConfig, ModelConfig, DataConfig, LossConfig, TrainConfig
from src.losses.physics_losses import PhysicsConstrainedLoss
from src.evaluation.metrics import compute_all_metrics
from tqdm import tqdm

def run_experiment(lambda_val, name_suffix):
    device = torch.device('cuda')
    config = ExperimentConfig(
        experiment_name=f'p1_lambda_{name_suffix}',
        model=ModelConfig(n_wind_targets=5, n_solar_targets=14, n_other_targets=1,
                          input_len=24, forecast_len=96, dropout=0.2),
        data=DataConfig(era5_dir='data/raw/era5', elia_dir='data/raw/elia',
                        input_len=24, forecast_len=96, batch_size=32, num_workers=0),
        loss=LossConfig(use_crps=False, lambda_tier1=lambda_val, lambda_tier2=lambda_val/2,
                        lambda_tier3=lambda_val*2, lambda_crps=0.0),
        training=TrainConfig(epochs=50, learning_rate=1e-3, early_stopping_patience=15,
                             save_dir='checkpoints', device=str(device)),
    )

    dm = WindSolarDataModule(era5_dir='data/raw/era5', elia_dir='data/raw/elia',
                             input_len=24, forecast_len=96, batch_size=32, num_workers=0)
    dm.setup()

    model = PhysicsAwareForecaster(n_wind_targets=5, n_solar_targets=14, n_other_targets=1,
                                    input_len=24, forecast_len=96, dropout=0.2).to(device)

    loss_fn = PhysicsConstrainedLoss(use_crps=False, lambda_tier1=lambda_val,
                                      lambda_tier2=lambda_val/2, lambda_tier3=lambda_val*2,
                                      n_wind_targets=5, n_solar_targets=14)

    print(f"\n{'='*60}")
    print(f"Lambda Scan: λ₁={lambda_val}")
    print(f"{'='*60}")

    trainer = Trainer(config)
    history = trainer.train(model, dm.train_dataloader(), dm.val_dataloader(), loss_fn)

    # Test
    model.eval()
    test_loader = dm.test_dataloader()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="Test", leave=False):
            out = model(x.to(device))
            all_preds.append(out['P_final'].cpu())
            all_targets.append(y.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = compute_all_metrics(preds, targets, n_wind_targets=5)

    return {
        'lambda': lambda_val,
        'RMSE_wind': metrics['RMSE_wind'],
        'RMSE_solar': metrics['RMSE_solar'],
        'RMSE_total': metrics['RMSE_total'],
        'NSVR': metrics['NSVR'],
        'best_val_loss': min(h['L_total'] for h in history['val_loss']),
    }

# Run scan
results = []
for lam in [1.0, 5.0, 10.0]:
    r = run_experiment(lam, f'tier1_{lam}')
    results.append(r)
    print(f"  λ={lam}: Wind={r['RMSE_wind']:.1f} Solar={r['RMSE_solar']:.1f} Total={r['RMSE_total']:.1f} NSVR={r['NSVR']:.4f}")

# Summary
print(f"\n{'='*60}")
print("Lambda Scan Summary")
print(f"{'='*60}")
print(f"  {'λ₁':>8s}  {'RMSE Wind':>10s}  {'RMSE Solar':>10s}  {'RMSE Total':>10s}  {'NSVR':>8s}")
baseline_wind, baseline_solar, baseline_total = 948.03, 401.80, 588.02
print(f"  {'baseline':>8s}  {baseline_wind:>10.2f}  {baseline_solar:>10.2f}  {baseline_total:>10.2f}  {'--':>8s}")
for r in results:
    print(f"  {r['lambda']:>8.1f}  {r['RMSE_wind']:>10.2f}  {r['RMSE_solar']:>10.2f}  {r['RMSE_total']:>10.2f}  {r['NSVR']:>8.4f}")

print(f"\n✓ Lambda scan complete.")
