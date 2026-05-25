import torch
import numpy as np
from torch.utils.data import Dataset


class TS2VecDataset(Dataset):
    """Dataset for self-supervised TS2Vec pre-training.

    Generates all possible fixed-length crops across all stations.
    Each sample is a (crop_length, num_features) tensor.
    """

    def __init__(self, data, crop_length=200):
        """
        Args:
            data: numpy array of shape (Num_Stations, Seq_Len, Features)
            crop_length: length of each random crop
        """
        self.data = torch.tensor(data, dtype=torch.float32)
        self.crop_length = crop_length
        self.num_stations = data.shape[0]
        self.total_len = data.shape[1]
        self.crops_per_station = self.total_len - self.crop_length

    def __len__(self):
        return self.num_stations * self.crops_per_station

    def __getitem__(self, idx):
        station_idx = idx // self.crops_per_station
        time_idx = idx % self.crops_per_station
        return self.data[station_idx, time_idx:time_idx + self.crop_length, :]


class ForecastDataset(Dataset):
    """Dataset for supervised forecasting using TS2Vec embeddings.

    Each sample contains a context window of embeddings and the target
    pollutant value at the forecast horizon.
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
