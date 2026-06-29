import torch
import torch.nn as nn
from ..model_3.graph import AdaptiveGraphAttention, STGCNLayer
from ..model_1.forecast_head import ForecastingHead

class HybridGraphModel(nn.Module):
    """
    Takes pre-computed hybrid embeddings: [TS2Vec (320), Raw Data (5)] = 325 dims.
    Splits them, passes raw data through LSTM, concatenates, and runs ST-GNN.
    """
    def __init__(self, num_stations=39, embed_dims=325, hidden_dims=64,
                 lstm_hidden=128, lstm_layers=2, dropout=0.2):
        super().__init__()

        self.ts2vec_dim = 320
        self.raw_dim = embed_dims - self.ts2vec_dim
        
        # Parallel Trainable LSTM Encoder for the raw sequence
        self.lstm = nn.LSTM(self.raw_dim, lstm_hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.lstm_projection = nn.Linear(lstm_hidden * 2, self.ts2vec_dim)
        
        # Normalize concatenated features
        self.layer_norm = nn.LayerNorm(self.ts2vec_dim * 2)

        # Spatial Graph
        self.graph_attention = AdaptiveGraphAttention(num_nodes=num_stations, embed_dim=10)
        self.stgcn = STGCNLayer(in_features=self.ts2vec_dim * 2, out_features=hidden_dims)

        # Forecasting Head
        self.forecast_head = ForecastingHead(
            input_dim=(self.ts2vec_dim * 2) + hidden_dims,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )

    def forward(self, x):
        """
        x: (Batch, Num_Stations, WindowSize, 325)
        """
        B, N, W, F = x.shape
        
        # Split features
        ts2vec_emb = x[:, :, :, :self.ts2vec_dim] # (B, N, W, 320)
        raw_data = x[:, :, :, self.ts2vec_dim:]   # (B, N, W, 5)
        
        raw_flat = raw_data.contiguous().view(B * N, W, self.raw_dim)
        
        # Path B: Trainable LSTM
        lstm_out, _ = self.lstm(raw_flat)      # (B*N, W, 256)
        lstm_emb = self.lstm_projection(lstm_out) # (B*N, W, 320)
        lstm_emb = lstm_emb.view(B, N, W, self.ts2vec_dim)
        
        # Fusion
        combined = torch.cat([ts2vec_emb, lstm_emb], dim=-1) # (B, N, W, 640)
        combined = self.layer_norm(combined)
        
        # Spatio-Temporal Graph Convolution
        A = self.graph_attention()
        spatial_emb = self.stgcn(combined, A) # (B, N, W, 64)
        
        # Final Forecasting
        final_emb = torch.cat([combined, spatial_emb], dim=-1) # (B, N, W, 640 + 64)
        final_flat = final_emb.view(B * N, W, -1)
        
        preds_flat = self.forecast_head(final_flat) # (B*N,)
        predictions = preds_flat.view(B, N)         # (B, N)
        
        return predictions
