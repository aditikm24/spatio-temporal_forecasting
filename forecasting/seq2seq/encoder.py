import torch
import torch.nn as nn
import sys
import os

# We will import the base LSTMEncoder from model_5
from models.model_5.encoder import LSTMEncoder

class Seq2SeqSupervisedProjection(nn.Module):
    """
    Wrapper around LSTMEncoder for Seq2Seq multi-step forecasting.
    Outputs a trajectory of length `seq_len` (e.g. 24 for 6 hours).
    """
    def __init__(self, encoder, seq_len=24):
        super().__init__()
        self.encoder = encoder
        self.seq_len = seq_len
        self.head = nn.Sequential(
            nn.Linear(encoder.output_dims, 128),
            nn.ReLU(),
            nn.Linear(128, seq_len),
        )

    def forward(self, x, mask=None):
        emb = self.encoder(x, mask=mask)       # (B, S, 320)
        last = emb[:, -1, :]                    # (B, 320)
        return self.head(last)                  # (B, seq_len)

def seq2seq_supervised_loss(pred, target):
    """
    MSE loss over the entire sequence trajectory.
    pred: (B, seq_len)
    target: (B, seq_len)
    """
    return nn.MSELoss()(pred, target)
