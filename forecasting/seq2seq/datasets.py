import torch
import numpy as np
from torch.utils.data import Dataset

class Seq2SeqEncoderDataset(Dataset):
    """
    Dataset for Seq2Seq supervised LSTM encoder pre-training (Phase 1).
    Returns (input_crop, target_trajectory) pairs for multi-step MSE training.
    """
    def __init__(self, data, targets, crop_length=200, seq_len=24):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.crop_length = crop_length
        self.seq_len = seq_len
        self.num_stations = data.shape[0]
        self.total_len = data.shape[1]
        self.crops_per_station = self.total_len - self.crop_length - self.seq_len + 1

    def __len__(self):
        return self.num_stations * self.crops_per_station

    def __getitem__(self, idx):
        station_idx = idx // self.crops_per_station
        time_idx = idx % self.crops_per_station

        x = self.data[station_idx, time_idx:time_idx + self.crop_length, :]
        # Target is a trajectory of length `seq_len`
        y = self.targets[station_idx, time_idx + self.crop_length : time_idx + self.crop_length + self.seq_len]
        return x, y


class Seq2SeqGraphForecastDataset(Dataset):
    """
    Graph dataset that loads pre-computed LSTM embeddings and returns
    data for ALL stations simultaneously for each time window, with a trajectory target.
    """
    def __init__(self, embeddings, targets, window_size=16, seq_len=24):
        self.window_size = window_size
        self.seq_len = seq_len
        self.num_stations = embeddings.shape[0]
        self.total_seq_len = embeddings.shape[1]
        self.valid_len = self.total_seq_len - window_size - seq_len + 1

        self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return self.valid_len

    def __getitem__(self, time_idx):
        # x: (Num_Stations, Window_Size, Embed_Dim)
        x = self.embeddings[:, time_idx:time_idx + self.window_size, :]
        # y: (Num_Stations, Seq_Len)
        y = self.targets[:, time_idx + self.window_size : time_idx + self.window_size + self.seq_len]
        
        # Dummy station idx to keep DataLoader signature compatible
        return x, y, 0
