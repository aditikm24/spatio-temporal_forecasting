import torch
import torch.nn as nn


class ForecastingHead(nn.Module):
    """LSTM + MLP forecasting head on top of TS2Vec embeddings.

    Takes a window of TS2Vec embedding vectors and predicts a single
    scalar value (the pollutant concentration at the forecast horizon).
    """

    def __init__(self, input_dim=320, lstm_hidden=128, lstm_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.mlp = nn.Sequential(
            nn.Linear(lstm_hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x: (Batch, Window, EmbDim)
        lstm_out, _ = self.lstm(x)            # (Batch, Window, lstm_hidden)
        last_hidden = lstm_out[:, -1, :]      # (Batch, lstm_hidden)
        return self.mlp(last_hidden).squeeze(-1)  # (Batch,)
