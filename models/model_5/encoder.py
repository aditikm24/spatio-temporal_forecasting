"""
LSTM Encoder — Ablation replacement for TS2Vec.

Instead of using self-supervised contrastive learning (hierarchical contrastive
loss over dilated CNNs), this encoder uses a standard 2-layer LSTM to produce
temporal embeddings of the same dimensionality (320).

The encoder is trained supervisedly: it produces embeddings, a linear projection
maps the last hidden state to a scalar prediction, and MSE loss drives learning.
After training, the linear projection is discarded and only the embeddings are
kept (frozen) for Stage 2.
"""

import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
    """LSTM-based temporal encoder that produces embeddings matching TS2Vec output shape.

    Produces per-timestep embeddings of shape (Batch, Seq_Len, output_dims) so
    that the downstream ForecastingHead and GraphForecastModel receive data in
    exactly the same format as TS2Vec embeddings.
    """

    def __init__(self, input_dims=5, hidden_dims=64, output_dims=320, depth=10):
        """
        Args:
            input_dims:  Number of input features (same as TS2Vec: 5).
            hidden_dims: LSTM hidden size. We use 160 so that bidirectional
                         output (160*2=320) matches the TS2Vec output_dims.
            output_dims: Target embedding dimension (320 to match TS2Vec).
            depth:       Unused — kept for API compatibility with TS2Vec.
        """
        super().__init__()
        self.output_dims = output_dims

        # Use hidden_dims=160 so bidirectional gives 320
        lstm_hidden = output_dims // 2  # 160

        self.lstm = nn.LSTM(
            input_size=input_dims,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True,
        )

        # Layer norm for stabilizing embeddings
        self.layer_norm = nn.LayerNorm(output_dims)

    def forward(self, x, mask=None):
        """
        Args:
            x:    (Batch, Seq_Len, input_dims)
            mask: Unused — kept for API compatibility with TS2Vec.

        Returns:
            embeddings: (Batch, Seq_Len, output_dims=320)
        """
        # LSTM output: (Batch, Seq_Len, 2 * lstm_hidden) = (B, S, 320)
        out, _ = self.lstm(x)
        out = self.layer_norm(out)
        return out


class SupervisedProjection(nn.Module):
    """Thin wrapper: LSTMEncoder + linear head for supervised pre-training.

    During Stage 1, we train this entire module with MSE loss on the target
    pollutant. After training, we discard the linear head and keep only the
    LSTMEncoder for embedding extraction.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(encoder.output_dims, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, mask=None):
        emb = self.encoder(x, mask=mask)       # (B, S, 320)
        last = emb[:, -1, :]                    # (B, 320)
        return self.head(last).squeeze(-1)      # (B,)


def supervised_embedding_loss(pred, target):
    """Simple MSE loss for supervised encoder training.

    This replaces hierarchical_contrastive_loss. The signature is different
    (pred, target) vs (z1, z2), but run.py will handle this via the
    IS_SUPERVISED_ENCODER flag.
    """
    return nn.MSELoss()(pred, target)
