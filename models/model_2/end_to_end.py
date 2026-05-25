"""End-to-end TS2Vec + LSTM model and dataset for joint fine-tuning."""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset

from .encoder import TS2VecEncoder
from .forecast_head import ForecastingHead


class EndToEndModel(nn.Module):
    """Jointly trainable TS2Vec encoder → LSTM forecasting head.

    Raw time-series features flow through the TS2Vec encoder to produce
    per-timestep embeddings, which then feed into the LSTM+MLP head.
    Gradients from the forecasting loss update BOTH components.
    """

    def __init__(self, input_dims=5, hidden_dims=64, output_dims=320,
                 encoder_depth=10, lstm_hidden=128, lstm_layers=2, dropout=0.2):
        super().__init__()
        self.encoder = TS2VecEncoder(
            input_dims=input_dims,
            hidden_dims=hidden_dims,
            output_dims=output_dims,
            depth=encoder_depth,
        )
        self.forecast_head = ForecastingHead(
            input_dim=output_dims,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )

    def forward(self, x):
        """
        Args:
            x: (Batch, WindowSize, InputDims) raw features

        Returns:
            predictions: (Batch,) scalar forecasts
        """
        embeddings = self.encoder(x)           # (B, W, output_dims)
        predictions = self.forecast_head(embeddings)  # (B,)
        return predictions

    def load_pretrained_encoder(self, weights_path, device='cpu'):
        """Load pre-trained TS2Vec weights as warm initialization."""
        state_dict = torch.load(weights_path, map_location=device)
        self.encoder.load_state_dict(state_dict)


class EndToEndDataset(Dataset):
    """Dataset that returns raw feature windows + target for end-to-end training.

    Unlike model-1's ForecastDataset (which uses pre-computed embeddings),
    this dataset returns raw normalized features so the encoder can be
    trained jointly with the forecasting head.
    """

    def __init__(self, data, targets, window_size=16, horizon=4):
        """
        Args:
            data:    (Num_Stations, Seq_Len, Features) normalized features
            targets: (Num_Stations, Seq_Len) raw pollutant values
            window_size: context window length
            horizon:     forecast horizon in timesteps
        """
        self.window_size = window_size
        self.horizon = horizon
        self.num_stations = data.shape[0]
        self.seq_len = data.shape[1]
        self.valid_len = self.seq_len - window_size - horizon + 1

        self.data = torch.tensor(data, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return self.num_stations * self.valid_len

    def __getitem__(self, idx):
        station_idx = idx // self.valid_len
        time_idx = idx % self.valid_len

        x = self.data[station_idx, time_idx:time_idx + self.window_size, :]
        y = self.targets[station_idx, time_idx + self.window_size - 1 + self.horizon]
        return x, y, station_idx
