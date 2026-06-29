"""Frozen LSTM + Spatio-Temporal Graph Neural Network for Stage 2.

Identical architecture to Model-4's FrozenGraphModel. The only difference
is that the input embeddings come from a supervised LSTM encoder instead of
the self-supervised TS2Vec encoder.
"""

import torch
import torch.nn as nn
from ..model_3.graph import AdaptiveGraphAttention, STGCNLayer
from ..model_1.forecast_head import ForecastingHead

class FrozenGraphModel(nn.Module):
    """
    Takes pre-computed LSTM embeddings (frozen), runs them through the
    Spatio-Temporal Graph layer, and passes them to the LSTM head.

    Architecture is IDENTICAL to Model-4's FrozenGraphModel.
    """
    def __init__(self, num_stations=39, embed_dims=320, hidden_dims=64,
                 lstm_hidden=128, lstm_layers=2, dropout=0.2):
        super().__init__()

        # Adaptive Graph Adjacency
        self.graph_attention = AdaptiveGraphAttention(num_nodes=num_stations, embed_dim=10)

        # Spatio-Temporal Graph Convolution Layer
        self.stgcn = STGCNLayer(in_features=embed_dims, out_features=hidden_dims)

        # Forecasting Head
        # Takes original embeddings + spatial features
        self.forecast_head = ForecastingHead(
            input_dim=embed_dims + hidden_dims,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )

    def forward(self, x):
        """
        Args:
            x: (Batch, Num_Stations, WindowSize, EmbedDims) frozen LSTM embeddings

        Returns:
            predictions: (Batch, Num_Stations)
        """
        B, N, W, F = x.shape

        # 1. Adaptive Graph Convolution
        A = self.graph_attention() # (N, N)
        spatial_emb = self.stgcn(x, A) # (B, N, W, 64)

        # 2. Combine Local (Frozen) + Spatial Context
        combined_emb = torch.cat([x, spatial_emb], dim=-1) # (B, N, W, 320 + 64)

        # 3. Forecasting Head
        combined_flat = combined_emb.view(B * N, W, -1)
        preds_flat = self.forecast_head(combined_flat) # (B*N,)
        predictions = preds_flat.view(B, N) # (B, N)

        return predictions
