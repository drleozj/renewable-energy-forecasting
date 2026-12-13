"""
Baseline models for comparison:
    - Pure CNN-LSTM (no physics encoder, no physics loss)
    - Persistence baseline
    - LSTM-Attention (stronger DL baseline)
"""
import torch
import torch.nn as nn
from typing import Dict


class PureCNNLSTM(nn.Module):
    """Pure data-driven CNN-LSTM forecaster — no physics encoder, no physics loss."""

    def __init__(self, in_channels: int = 16, hidden_dim: int = 256,
                 lstm_hidden: int = 128, forecast_len: int = 96,
                 n_targets: int = 20, dropout: float = 0.1):
        super().__init__()
        self.forecast_len = forecast_len
        self.n_targets = n_targets

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.fc_spatial = nn.Linear(256 * 4 * 8, hidden_dim)

        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=lstm_hidden,
                            num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(lstm_hidden, n_targets * forecast_len),
        )
        nn.init.xavier_uniform_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, era5_grid: torch.Tensor, return_components: bool = False) -> Dict[str, torch.Tensor]:
        B, T, C, H, W = era5_grid.shape
        x = era5_grid.reshape(B * T, C, H, W)
        x = self.conv(x); x = self.pool(x)
        x = x.reshape(B * T, -1); x = self.fc_spatial(x)
        x = x.reshape(B, T, -1)
        lstm_out, _ = self.lstm(x)
        last = lstm_out[:, -1, :]
        out = self.head(last).reshape(B, self.forecast_len, self.n_targets)
        return {'P_final': out, 'P_quantiles': None}


class LSTMAttention(nn.Module):
    """LSTM with multi-head self-attention for stronger temporal modeling.

    Architecture: Conv2D spatial encoder → 2-layer BiLSTM → Multi-head self-attention → Output head.
    Designed as a stronger purpose-trained baseline than CNN-LSTM.
    """

    def __init__(self, in_channels: int = 16, hidden_dim: int = 256,
                 lstm_hidden: int = 256, forecast_len: int = 96,
                 n_targets: int = 20, dropout: float = 0.1, n_attn_heads: int = 4):
        super().__init__()
        self.forecast_len = forecast_len
        self.n_targets = n_targets
        self.lstm_hidden = lstm_hidden

        # Spatial encoder (same as CNN-LSTM)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.fc_spatial = nn.Linear(256 * 4 * 8, hidden_dim)

        # BiLSTM for richer temporal encoding
        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=lstm_hidden // 2,
                            num_layers=2, batch_first=True, dropout=dropout,
                            bidirectional=True)

        # Multi-head self-attention over LSTM output sequence
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden, num_heads=n_attn_heads,
            dropout=dropout, batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(lstm_hidden)

        # Output head
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(lstm_hidden, n_targets * forecast_len),
        )
        nn.init.xavier_uniform_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, era5_grid: torch.Tensor, return_components: bool = False) -> Dict[str, torch.Tensor]:
        B, T, C, H, W = era5_grid.shape

        # Spatial encoding
        x = era5_grid.reshape(B * T, C, H, W)
        x = self.conv(x); x = self.pool(x)
        x = x.reshape(B * T, -1); x = self.fc_spatial(x)
        x = x.reshape(B, T, -1)  # (B, T, hidden_dim)

        # BiLSTM
        lstm_out, _ = self.lstm(x)  # (B, T, lstm_hidden)

        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.attn_norm(attn_out + lstm_out)  # Residual + norm

        # Global pooling over time (weighted by attention)
        last = attn_out[:, -1, :]  # Last timestep representation

        out = self.head(last).reshape(B, self.forecast_len, self.n_targets)
        return {'P_final': out, 'P_quantiles': None}


class PersistenceBaseline:
    """Persistence forecast: P(t+τ) = P(t). Non-trainable."""

    def __init__(self, n_targets: int = 20, forecast_len: int = 96):
        self.n_targets = n_targets
        self.forecast_len = forecast_len

    def predict(self, targets: torch.Tensor) -> torch.Tensor:
        last = targets[:, -1:, :]
        return last.repeat(1, self.forecast_len, 1)
