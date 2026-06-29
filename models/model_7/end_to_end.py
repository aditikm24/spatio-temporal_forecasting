import torch
import torch.nn as nn
from ..model_1.encoder import TS2VecEncoder
from ..model_3.graph import AdaptiveGraphAttention, STGCNLayer
from ..model_1.forecast_head import ForecastingHead

class EndToEndModel(nn.Module):
    """
    The Ultimate Spatio-Temporal Hybrid Architecture.
    
    Path A: Pre-trained, frozen TS2Vec Encoder extracts multi-scale contrastive features.
    Path B: End-to-End trained Bidirectional LSTM extracts sequence features directly from raw data.
    Fusion: Features are concatenated, normalized, and fed into an Adaptive Spatio-Temporal Graph.
    Forecast: The graph features are passed to a final LSTM head for forecasting.
    """
    def __init__(self, input_dims=5, hidden_dims=64, output_dims=320, 
                 encoder_depth=10, lstm_hidden=128, lstm_layers=2, dropout=0.2):
        super().__init__()
        
        # Group all encoder parts into self.encoder so run.py can set LR
        self.encoder = nn.ModuleDict({
            'ts2vec': TS2VecEncoder(input_dims=input_dims, hidden_dims=hidden_dims, 
                                    output_dims=output_dims, depth=encoder_depth),
            'lstm': nn.LSTM(input_dims, lstm_hidden, num_layers=2, batch_first=True, bidirectional=True),
            'lstm_projection': nn.Linear(lstm_hidden * 2, output_dims),
            'layer_norm': nn.LayerNorm(output_dims * 2)
        })

        # 3. Spatial Graph
        self.graph_attention = AdaptiveGraphAttention(num_nodes=39, embed_dim=10)
        self.stgcn = STGCNLayer(in_features=output_dims * 2, out_features=hidden_dims)

        # 4. Forecasting Head
        self.forecast_head = ForecastingHead(
            input_dim=(output_dims * 2) + hidden_dims,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )

    def load_pretrained_encoder(self, path, device):
        sd = torch.load(path, map_location=device, weights_only=True)
        # Handle DataParallel prefix if present
        if list(sd.keys())[0].startswith('module.'):
            sd = {k[7:]: v for k, v in sd.items()}
        self.encoder['ts2vec'].load_state_dict(sd)
        
        # Freeze TS2Vec to prevent catastrophic forgetting
        for param in self.encoder['ts2vec'].parameters():
            param.requires_grad = False

    def forward(self, x):
        # x shape: (Batch, Num_Stations, Window_Size, Features)
        B, N, W, F = x.shape
        x_flat = x.view(B * N, W, F)
        
        # Path A: Frozen TS2Vec
        with torch.no_grad():
            ts2vec_emb = self.encoder['ts2vec'](x_flat) # (B*N, W, 320)
            
        # Path B: Trainable LSTM
        lstm_out, _ = self.encoder['lstm'](x_flat)      # (B*N, W, 256)
        lstm_emb = self.encoder['lstm_projection'](lstm_out) # (B*N, W, 320)
        
        # Fusion
        combined = torch.cat([ts2vec_emb, lstm_emb], dim=-1) # (B*N, W, 640)
        combined = self.encoder['layer_norm'](combined)
        
        # Reshape for Graph
        combined_graph = combined.view(B, N, W, -1) # (B, N, W, 640)
        
        # Spatio-Temporal Graph Convolution
        A = self.graph_attention()
        spatial_emb = self.stgcn(combined_graph, A) # (B, N, W, 64)
        
        # Final Forecasting
        final_emb = torch.cat([combined_graph, spatial_emb], dim=-1) # (B, N, W, 640 + 64)
        final_flat = final_emb.view(B * N, W, -1)
        
        preds_flat = self.forecast_head(final_flat) # (B*N,)
        predictions = preds_flat.view(B, N)         # (B, N)
        
        return predictions
