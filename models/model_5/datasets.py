"""
Datasets for Model-5 (LSTM Encoder ablation).

LSTMEncoderDataset: Used in Stage 1 for supervised encoder training.
    Returns (input_window, target_value) pairs.

ForecastDataset: Identical to Model-1's ForecastDataset.
    Used in Stage 2 for the LSTM+MLP forecasting head on frozen embeddings.
"""

import torch
import numpy as np
from torch.utils.data import Dataset


class LSTMEncoderDataset(Dataset):
    """Dataset for supervised LSTM encoder pre-training (Stage 1).

    Unlike TS2VecDataset which returns only input crops (for contrastive loss),
    this dataset returns (input_crop, target_value) pairs for supervised MSE
    training. The target is the pollutant value at the end of the crop + horizon.
    """

    def __init__(self, data, targets=None, crop_length=200, horizon=4):
        """
        Args:
            data:        numpy array of shape (Num_Stations, Seq_Len, Features)
            targets:     numpy array of shape (Num_Stations, Seq_Len) — raw pollutant values
            crop_length: length of each input window
            horizon:     forecast horizon for the supervised target
        """
        self.data = torch.tensor(data, dtype=torch.float32)
        self.crop_length = crop_length
        self.horizon = horizon
        self.num_stations = data.shape[0]
        self.total_len = data.shape[1]
        self.crops_per_station = self.total_len - self.crop_length - self.horizon

        if targets is not None:
            self.targets = torch.tensor(targets, dtype=torch.float32)
        else:
            # Fallback: use the first feature (normalized pollutant) as target
            self.targets = self.data[:, :, 0]

    def __len__(self):
        return self.num_stations * self.crops_per_station

    def __getitem__(self, idx):
        station_idx = idx // self.crops_per_station
        time_idx = idx % self.crops_per_station

        x = self.data[station_idx, time_idx:time_idx + self.crop_length, :]
        y = self.targets[station_idx, time_idx + self.crop_length - 1 + self.horizon]
        return x, y


class ForecastDataset(Dataset):
    """Dataset for supervised forecasting using frozen LSTM embeddings (Stage 2).

    Identical to Model-1's ForecastDataset. Each sample contains a context
    window of embeddings and the target pollutant value at the forecast horizon.
    """

    def __init__(self, embeddings, targets, window_size=16, horizon=4):
        """
        Args:
            embeddings: numpy array of shape (Num_Stations, Seq_Len, Emb_Dim)
            targets:    numpy array of shape (Num_Stations, Seq_Len)
            window_size: number of past timesteps to use as context
            horizon:    number of timesteps ahead to forecast
        """
        self.window_size = window_size
        self.horizon = horizon
        self.num_stations = embeddings.shape[0]
        self.seq_len = embeddings.shape[1]
        self.valid_len = self.seq_len - window_size - horizon + 1

        self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return self.num_stations * self.valid_len

    def __getitem__(self, idx):
        station_idx = idx // self.valid_len
        time_idx = idx % self.valid_len

        x = self.embeddings[station_idx, time_idx:time_idx + self.window_size, :]
        y = self.targets[station_idx, time_idx + self.window_size - 1 + self.horizon]
        return x, y, station_idx
