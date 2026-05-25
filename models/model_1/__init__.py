"""
Model-1: TS2Vec Encoder + LSTM Forecasting Head

Two-stage pipeline:
  Stage 1 — Self-supervised TS2Vec pre-training (contrastive)
  Stage 2 — Supervised LSTM+MLP forecasting head on frozen embeddings
"""

from .encoder import TS2VecEncoder, hierarchical_contrastive_loss
from .forecast_head import ForecastingHead
from .datasets import TS2VecDataset, ForecastDataset

# Re-export so run.py can do: model_mod.Encoder, model_mod.ForecastingHead, etc.
Encoder = TS2VecEncoder
encoder_loss = hierarchical_contrastive_loss
