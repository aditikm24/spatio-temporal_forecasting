"""
Datasets for Model-9 (Target-Aware TS2Vec).

TargetAwareTS2VecDataset: Used in Stage 1 for multi-task training.
    Returns (input_crop, target_value) pairs so the encoder can compute both
    contrastive loss (from masked views) AND supervised MSE loss simultaneously.
"""

import torch
import numpy as np
from torch.utils.data import Dataset


class TargetAwareTS2VecDataset(Dataset):
    """Dataset for multi-task TS2Vec pre-training (Stage 1).

    Unlike the original TS2VecDataset which returns only input crops (for 
    contrastive loss), this dataset returns (input_crop, target_value) pairs.
    The target is the pollutant value at crop_end + horizon, enabling the 
    supervised branch of the multi-task loss.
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
