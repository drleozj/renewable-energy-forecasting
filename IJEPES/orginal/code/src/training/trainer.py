"""
Training loop with physics-constrained loss, λ scheduling, and early stopping.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from typing import Dict, Optional
import time
from tqdm import tqdm

from src.training.config import ExperimentConfig
from src.losses.physics_losses import PhysicsConstrainedLoss
from src.evaluation.metrics import compute_all_metrics


class Trainer:
    """Physics-aware forecasting model trainer."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = torch.device(config.training.device)
        self.save_dir = Path(config.training.save_dir) / config.experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(self.save_dir / 'logs')

    def train(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: Optional[PhysicsConstrainedLoss] = None,
    ) -> Dict:
        """Full training loop."""
        model = model.to(self.device)

        cfg = self.config.training
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=cfg.lr_scheduler_factor,
            patience=cfg.lr_scheduler_patience, verbose=True,
        )

        if loss_fn is None:
            loss_fn = PhysicsConstrainedLoss(
                lambda_tier1=self.config.loss.lambda_tier1,
                lambda_tier2=self.config.loss.lambda_tier2,
                lambda_tier3=self.config.loss.lambda_tier3,
                lambda_crps=self.config.loss.lambda_crps,
                n_wind_targets=self.config.model.n_wind_targets,
                n_solar_targets=self.config.model.n_solar_targets,
                use_crps=self.config.loss.use_crps,
            )
        loss_fn = loss_fn.to(self.device)

        best_val_loss = float('inf')
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], 'val_metrics': []}

        print(f"\n{'='*60}")
        print(f"Training: {self.config.experiment_name}")
        print(f"Device: {self.device}")
        print(f"Epochs: {cfg.epochs} | LR: {cfg.learning_rate} | Batch: {self.config.data.batch_size}")
        print(f"{'='*60}\n")

        for epoch in range(cfg.epochs):
            # Training
            model.train()
            train_losses = []
            t0 = time.time()

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
            for batch_idx, (x, y) in enumerate(pbar):
                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()

                predictions = model(x, return_components=True)
                loss_dict = loss_fn(predictions, y, x, epoch, cfg.epochs)

                loss_dict['L_total'].backward()

                if cfg.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_val)

                optimizer.step()

                train_losses.append({k: v.item() for k, v in loss_dict.items()})

                if batch_idx % cfg.log_every == 0:
                    self.writer.add_scalar('train/L_total', loss_dict['L_total'].item(),
                                           epoch * len(train_loader) + batch_idx)
                    self.writer.add_scalar('train/L_mse', loss_dict['L_mse'].item(),
                                           epoch * len(train_loader) + batch_idx)
                    self.writer.add_scalar('train/L_physics', loss_dict['L_physics'].item(),
                                           epoch * len(train_loader) + batch_idx)
                    self.writer.add_scalar('train/lambda', loss_dict['lambda_schedule'].item(),
                                           epoch * len(train_loader) + batch_idx)

                pbar.set_postfix({
                    'L': f"{loss_dict['L_total'].item():.4f}",
                    'MSE': f"{loss_dict['L_mse'].item():.4f}",
                    'Phy': f"{loss_dict['L_physics'].item():.4f}",
                })

            # Epoch summary
            avg_train = {k: sum(d[k] for d in train_losses) / len(train_losses)
                        for k in train_losses[0]}
            history['train_loss'].append(avg_train)

            # Validation
            val_metrics = self.validate(model, val_loader, loss_fn)
            history['val_metrics'].append(val_metrics)
            history['val_loss'].append(val_metrics['L_total'])

            self.writer.add_scalar('val/L_total', val_metrics['L_total'], epoch)
            self.writer.add_scalar('val/RMSE_wind', val_metrics.get('RMSE_wind', 0), epoch)
            self.writer.add_scalar('val/RMSE_solar', val_metrics.get('RMSE_solar', 0), epoch)

            elapsed = time.time() - t0
            print(f"  Epoch {epoch+1:3d} | "
                  f"Train L={avg_train['L_total']:.4f} | "
                  f"Val L={val_metrics['L_total']:.4f} | "
                  f"RMSE_w={val_metrics.get('RMSE_wind', 0):.2f} "
                  f"RMSE_s={val_metrics.get('RMSE_solar', 0):.2f} | "
                  f"{elapsed:.0f}s")

            # LR scheduling
            scheduler.step(val_metrics['L_total'])

            # Early stopping
            if val_metrics['L_total'] < best_val_loss - 1e-4:
                best_val_loss = val_metrics['L_total']
                patience_counter = 0
                self._save_checkpoint(model, optimizer, epoch, val_metrics, 'best')
                print(f"  ✓ New best model saved ({best_val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= cfg.early_stopping_patience:
                    print(f"\n  Early stopping at epoch {epoch+1}")
                    break

        # Final save
        self._save_checkpoint(model, optimizer, cfg.epochs, history['val_metrics'][-1], 'last')
        self.writer.close()

        return history

    def validate(self, model: nn.Module, loader: DataLoader,
                 loss_fn: PhysicsConstrainedLoss) -> Dict:
        """Run validation."""
        model.eval()
        all_preds, all_targets, all_losses = [], [], []

        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                y = y.to(self.device)

                predictions = model(x, return_components=False)
                loss_dict = loss_fn(predictions, y, x)

                all_preds.append(predictions['P_final'].cpu())
                all_targets.append(y.cpu())
                all_losses.append({k: v.item() for k, v in loss_dict.items()})

        preds = torch.cat(all_preds, dim=0)
        targets = torch.cat(all_targets, dim=0)

        avg_loss = {k: sum(d[k] for d in all_losses) / len(all_losses)
                    for k in all_losses[0]}

        # Compute detailed metrics
        n_wind = self.config.model.n_wind_targets
        metrics = compute_all_metrics(preds, targets, n_wind_targets=n_wind)
        metrics.update(avg_loss)

        return metrics

    def _save_checkpoint(self, model, optimizer, epoch, metrics, tag):
        path = self.save_dir / f'checkpoint_{tag}.pt'
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
        }, path)
