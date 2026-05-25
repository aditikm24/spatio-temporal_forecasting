"""Spatio-Temporal Graph Neural Network (ST-GNN) for Joint Fine-Tuning."""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset

from .encoder import TS2VecEncoder
from .forecast_head import ForecastingHead
from .graph import AdaptiveGraphAttention, STGCNLayer


class EndToEndModel(nn.Module):
    """Jointly trainable ST-GNN (TS2Vec + Adaptive Graph + LSTM).
    
    Raw features flow through TS2Vec to produce local embeddings.
    The Graph layers allow stations to share features spatially.
    Finally, the enriched features flow into the LSTM head.
    """

    def __init__(self, num_stations=39, input_dims=5, hidden_dims=64, output_dims=320,
                 encoder_depth=10, lstm_hidden=128, lstm_layers=2, dropout=0.2):
        super().__init__()
        self.encoder = TS2VecEncoder(
            input_dims=input_dims,
            hidden_dims=hidden_dims,
            output_dims=output_dims,
            depth=encoder_depth,
        )
        
        # Adaptive Graph Adjacency
        self.graph_attention = AdaptiveGraphAttention(num_nodes=num_stations, embed_dim=10)
        
        # Spatio-Temporal Graph Convolution Layer
        # It takes TS2Vec embeddings (output_dims) and produces spatial features
        self.stgcn = STGCNLayer(in_features=output_dims, out_features=64)
        
        # Forecasting Head (takes local embeddings + spatial features)
        self.forecast_head = ForecastingHead(
            input_dim=output_dims + 64,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )

    def forward(self, x):
        """
        Args:
            x: (Batch, Num_Stations, WindowSize, InputDims) raw features

        Returns:
            predictions: (Batch, Num_Stations) scalar forecasts
        """
        B, N, W, F = x.shape
        
        # 1. Local Temporal Encoding (TS2Vec)
        # Reshape to (Batch * Num_Stations, WindowSize, InputDims) for TS2Vec
        x_flat = x.view(B * N, W, F)
        local_emb_flat = self.encoder(x_flat) # (B*N, W, output_dims)
        local_emb = local_emb_flat.view(B, N, W, -1) # (B, N, W, output_dims)
        
        # 2. Adaptive Graph Convolution
        A = self.graph_attention() # (N, N)
        spatial_emb = self.stgcn(local_emb, A) # (B, N, W, 64)
        
        # 3. Combine Local + Spatial Context
        combined_emb = torch.cat([local_emb, spatial_emb], dim=-1) # (B, N, W, output_dims + 64)
        
        # 4. Forecasting Head
        combined_flat = combined_emb.view(B * N, W, -1)
        preds_flat = self.forecast_head(combined_flat) # (B*N,)
        predictions = preds_flat.view(B, N) # (B, N)
        
        return predictions

    def load_pretrained_encoder(self, weights_path, device='cpu'):
        """Load pre-trained TS2Vec weights as warm initialization."""
        state_dict = torch.load(weights_path, map_location=device)
        self.encoder.load_state_dict(state_dict)


class EndToEndDataset(Dataset):
    """Graph dataset that returns data for ALL stations simultaneously for each time window."""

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
        return self.valid_len

    def __getitem__(self, time_idx):
        # Return all stations for a specific time window
        # x: (Num_Stations, Window_Size, Features)
        x = self.data[:, time_idx:time_idx + self.window_size, :]
        # y: (Num_Stations,)
        y = self.targets[:, time_idx + self.window_size - 1 + self.horizon]
        
        # Dummy station idx to keep DataLoader signature compatible with simple model-2 loop
        # We return 0, but it will be ignored by the graph training loop
        return x, y, 0
