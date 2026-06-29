"""
Datasets for Model-6 (LSTM + Graph ablation).

GraphForecastDataset: Identical to Model-4's GraphForecastDataset.
    Returns data for ALL stations simultaneously for each time window.
"""

import torch
from torch.utils.data import Dataset


class GraphForecastDataset(Dataset):
    """
    Graph dataset that loads pre-computed LSTM embeddings and returns
    data for ALL stations simultaneously for each time window.

    Identical to Model-4's GraphForecastDataset.
    """
    def __init__(self, embeddings, targets, window_size=16, horizon=4):
        """
        Args:
            embeddings: (Num_Stations, Seq_Len, Embed_Dim) pre-computed embeddings
            targets:    (Num_Stations, Seq_Len) raw pollutant values
            window_size: context window length
            horizon:     forecast horizon in timesteps
        """
        self.window_size = window_size
        self.horizon = horizon
        self.num_stations = embeddings.shape[0]
        self.seq_len = embeddings.shape[1]
        self.valid_len = self.seq_len - window_size - horizon + 1

        self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return self.valid_len

    def __getitem__(self, time_idx):
        # x: (Num_Stations, Window_Size, Embed_Dim)
        x = self.embeddings[:, time_idx:time_idx + self.window_size, :]
        # y: (Num_Stations,)
        y = self.targets[:, time_idx + self.window_size - 1 + self.horizon]

        # Dummy station idx to keep DataLoader signature compatible
        return x, y, 0
