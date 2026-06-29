"""
Target-Aware TS2Vec Encoder — Multi-Task Contrastive + Supervised Learning.

This encoder extends the original TS2Vec architecture (dilated convolution stack)
with a lightweight supervised projection head. During Phase 1 pre-training, the 
encoder is trained with a multi-task loss:

    Total_Loss = hierarchical_contrastive_loss(z1, z2) + lambda * MSE(pred, target)

This forces the learned representations to be BOTH deeply contextualized (from 
the contrastive objective) AND directly correlated with the PM2.5/PM10 forecasting
target (from the supervised objective).

After Phase 1 training, the projection head is discarded and only the encoder 
embeddings are kept (frozen) for the Graph Network in Phase 2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DilatedConvBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)

    def forward(self, x):
        res = x
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + res


class TargetAwareTS2VecEncoder(nn.Module):
    """TS2Vec encoder with an auxiliary target projection head.
    
    The core architecture is identical to the original TS2Vec: an input 
    projection followed by a stack of dilated convolution blocks. 
    
    The addition is a lightweight `target_head` that maps the last timestep's
    embedding to a scalar prediction. This head is ONLY used during Phase 1
    multi-task training and is discarded before Phase 2.
    """
    def __init__(self, input_dims=5, hidden_dims=64, output_dims=320, depth=10):
        super().__init__()
        self.input_projection = nn.Linear(input_dims, hidden_dims)

        self.dilated_blocks = nn.ModuleList([
            DilatedConvBlock(hidden_dims, 2**i) for i in range(depth)
        ])
        self.output_projection = nn.Linear(hidden_dims, output_dims)
        
        # Supervised target projection head (discarded after Phase 1)
        self.target_head = nn.Sequential(
            nn.Linear(output_dims, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, mask=None):
        """Standard TS2Vec forward pass (contrastive embeddings only)."""
        x = self.input_projection(x)
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0)
        x = x.transpose(1, 2)
        for block in self.dilated_blocks:
            x = block(x)
        x = x.transpose(1, 2)
        return self.output_projection(x)

    def forward_with_target(self, x):
        """Multi-task forward pass: returns (embeddings, target_prediction).
        
        Used only during Phase 1 multi-task training. No masking is applied
        for the supervised branch so that the target prediction has full context.
        """
        emb = self.forward(x)           # (B, Seq_Len, 320)
        last = emb[:, -1, :]            # (B, 320)
        pred = self.target_head(last).squeeze(-1)  # (B,)
        return emb, pred


# ─── Contrastive Loss Functions (identical to Model 1) ───────────────────────

def instance_contrastive_loss(z1, z2):
    B, T, D = z1.size()
    z = torch.cat([z1, z2], dim=0)
    z = z.transpose(0, 1)
    sim = torch.matmul(z, z.transpose(1, 2)) / math.sqrt(D)

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    target = torch.arange(B, device=z1.device)
    loss = (logits[:, :B, B-1:] + logits[:, B:, :B]).gather(2, target.unsqueeze(0).unsqueeze(2).expand(T, B, 1)).squeeze(2)
    return loss.mean()

def temporal_contrastive_loss(z1, z2):
    B, T, D = z1.size()
    z = torch.cat([z1, z2], dim=1)
    sim = torch.matmul(z, z.transpose(1, 2)) / math.sqrt(D)

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    target = torch.arange(T, device=z1.device)
    loss = (logits[:, :T, T-1:] + logits[:, T:, :T]).gather(2, target.unsqueeze(0).unsqueeze(2).expand(B, T, 1)).squeeze(2)
    return loss.mean()

def hierarchical_contrastive_loss(z1, z2, alpha=0.5):
    loss = torch.tensor(0., device=z1.device)
    while z1.size(1) > 1:
        loss += alpha * instance_contrastive_loss(z1, z2) + (1 - alpha) * temporal_contrastive_loss(z1, z2)
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    loss += instance_contrastive_loss(z1, z2)
    return loss


# ─── Multi-Task Loss ─────────────────────────────────────────────────────────

def multitask_ts2vec_loss(z1, z2, pred, target, lam=0.5):
    """Combined contrastive + supervised loss.
    
    Args:
        z1, z2:  Masked TS2Vec embeddings for contrastive learning.
        pred:    Scalar predictions from the target head (B,).
        target:  Ground truth target values (B,).
        lam:     Weight for the supervised component. Default 0.5.
    
    Returns:
        total_loss: hierarchical_contrastive_loss + lam * MSE_loss
    """
    contrastive = hierarchical_contrastive_loss(z1, z2)
    supervised = F.mse_loss(pred, target)
    return contrastive + lam * supervised
