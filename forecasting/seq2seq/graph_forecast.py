import torch
import torch.nn as nn
from models.model_3.graph import AdaptiveGraphAttention, STGCNLayer

class Seq2SeqForecastingHead(nn.Module):
    """
    Forecasting head that outputs a sequence of future values (trajectory)
    instead of a single scalar.
    """
    def __init__(self, input_dim=384, lstm_hidden=128, lstm_layers=2, dropout=0.2, seq_len=24):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.mlp = nn.Sequential(
            nn.Linear(lstm_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, seq_len),
        )
        
    def forward(self, x):
        # x: (Batch*Num_Stations, Seq_Len, Features)
        out, _ = self.lstm(x)
        last_out = out[:, -1, :] # (Batch*Num_Stations, lstm_hidden)
        preds = self.mlp(last_out) # (Batch*Num_Stations, seq_len)
        return preds


class Seq2SeqFrozenGraphModel(nn.Module):
    """
    Takes pre-computed LSTM embeddings (frozen), runs them through the
    Spatio-Temporal Graph layer, and passes them to the Seq2Seq LSTM head.
    """
    def __init__(self, num_stations=39, embed_dims=320, hidden_dims=64,
                 lstm_hidden=128, lstm_layers=2, dropout=0.2, seq_len=24):
        super().__init__()

        # Adaptive Graph Adjacency
        self.graph_attention = AdaptiveGraphAttention(num_nodes=num_stations, embed_dim=10)

        # Spatio-Temporal Graph Convolution Layer
        self.stgcn = STGCNLayer(in_features=embed_dims, out_features=hidden_dims)

        # Forecasting Head (outputs `seq_len` values)
        self.forecast_head = Seq2SeqForecastingHead(
            input_dim=embed_dims + hidden_dims,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
            seq_len=seq_len
        )

    def forward(self, x):
        """
        Args:
            x: (Batch, Num_Stations, WindowSize, EmbedDims) frozen LSTM embeddings

        Returns:
            predictions: (Batch, Num_Stations, Seq_Len)
        """
        B, N, W, F = x.shape

        # 1. Adaptive Graph Convolution
        A = self.graph_attention() # (N, N)
        spatial_emb = self.stgcn(x, A) # (B, N, W, 64)

        # 2. Combine Local (Frozen) + Spatial Context
        combined_emb = torch.cat([x, spatial_emb], dim=-1) # (B, N, W, 320 + 64)

        # 3. Forecasting Head
        combined_flat = combined_emb.view(B * N, W, -1)
        preds_flat = self.forecast_head(combined_flat) # (B*N, seq_len)
        predictions = preds_flat.view(B, N, -1) # (B, N, seq_len)

        return predictions
