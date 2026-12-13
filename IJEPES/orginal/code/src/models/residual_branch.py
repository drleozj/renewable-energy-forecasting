"""
Residual ConvLSTM branch: trainable deep learning component.
Learns atmospheric corrections that the physics encoder cannot capture.
"""
import torch
import torch.nn as nn
from typing import Tuple


class ConvEncoder(nn.Module):
    """Spatial encoder: 3-layer Conv2D → global average pooling → flat feature vector.

    Input:  (B, T, C, H, W)  ERA5 field time series
    Output: (B, T, D)         per-timestep feature vectors
    """

    def __init__(self, in_channels: int, hidden_dim: int = 256, grid_shape: Tuple[int, int] = (9, 16)):
        super().__init__()
        self.grid_shape = grid_shape

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 8))  # Downsample to fixed size
        self.fc = nn.Linear(256 * 4 * 8, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process a batch of ERA5 fields.

        Args:
            x: (B, T, C, H, W)

        Returns:
            (B, T, hidden_dim)
        """
        B, T, C, H, W = x.shape

        # Merge B×T for spatial conv
        x = x.reshape(B * T, C, H, W)
        x = self.conv(x)          # (B*T, 256, H, W)
        x = self.pool(x)          # (B*T, 256, 4, 8)
        x = x.reshape(B * T, -1)  # (B*T, 256 * 4 * 8)
        x = self.fc(x)            # (B*T, hidden_dim)
        x = x.reshape(B, T, -1)   # (B, T, hidden_dim)

        return x


class TemporalDecoder(nn.Module):
    """Temporal decoder: 2-layer LSTM → linear projection to target horizon.

    Input:  (B, T_in, D) per-timestep features
    Output: (B, T_out, n_targets) forecast
    """

    def __init__(self, hidden_dim: int = 256, lstm_hidden: int = 128,
                 forecast_len: int = 96, n_targets: int = 19,
                 n_lstm_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.forecast_len = forecast_len
        self.n_targets = n_targets

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=lstm_hidden,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=dropout if n_lstm_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, n_targets * forecast_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T_in, hidden_dim)

        Returns:
            (B, T_out, n_targets)
        """
        B, T_in, _ = x.shape

        lstm_out, _ = self.lstm(x)         # (B, T_in, lstm_hidden)
        last_hidden = lstm_out[:, -1, :]    # (B, lstm_hidden)

        out = self.head(last_hidden)        # (B, n_targets * forecast_len)
        out = out.reshape(B, self.forecast_len, self.n_targets)

        return out


class ResidualBranch(nn.Module):
    """Complete trainable residual branch: ConvEncoder + TemporalDecoder.

    Learns ΔP = the deviation from physics baseline that the physics encoder misses.
    """

    def __init__(self, in_channels: int = 16, hidden_dim: int = 256,
                 lstm_hidden: int = 128, forecast_len: int = 96,
                 n_targets: int = 19, grid_shape: Tuple[int, int] = (9, 16),
                 dropout: float = 0.1):
        super().__init__()

        self.encoder = ConvEncoder(in_channels, hidden_dim, grid_shape)
        self.decoder = TemporalDecoder(hidden_dim, lstm_hidden, forecast_len,
                                        n_targets, dropout=dropout)

    def forward(self, era5_grid: torch.Tensor) -> torch.Tensor:
        """
        Args:
            era5_grid: (B, T_in, C, H, W)

        Returns:
            ΔP: (B, T_out, n_targets) — residual correction
        """
        features = self.encoder(era5_grid)   # (B, T_in, hidden_dim)
        delta = self.decoder(features)        # (B, T_out, n_targets)
        return delta
