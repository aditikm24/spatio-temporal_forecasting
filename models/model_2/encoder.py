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

class TS2VecEncoder(nn.Module):
    def __init__(self, input_dims=5, hidden_dims=64, output_dims=320, depth=10):
        super().__init__()
        self.input_projection = nn.Linear(input_dims, hidden_dims)

        self.dilated_blocks = nn.ModuleList([
            DilatedConvBlock(hidden_dims, 2**i) for i in range(depth)
        ])
        self.output_projection = nn.Linear(hidden_dims, output_dims)

    def forward(self, x, mask=None):
        x = self.input_projection(x)
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0)
        x = x.transpose(1, 2)
        for block in self.dilated_blocks:
            x = block(x)
        x = x.transpose(1, 2)
        return self.output_projection(x)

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
