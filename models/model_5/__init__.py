"""
Model-5: LSTM Encoder (Ablation of Model-1)

Ablation study that replaces the TS2Vec self-supervised contrastive encoder
with a plain LSTM encoder trained supervisedly. Everything else (forecasting
head, datasets, evaluation) remains identical to Model-1.

Purpose: Prove the value of TS2Vec contrastive representations by comparing
against a standard LSTM baseline.
"""

from .encoder import LSTMEncoder, supervised_embedding_loss
from ..model_1.forecast_head import ForecastingHead
from .datasets import LSTMEncoderDataset, ForecastDataset

# Re-export so run.py can do: model_mod.Encoder, model_mod.ForecastingHead, etc.
Encoder = LSTMEncoder
encoder_loss = supervised_embedding_loss

# Alias for run.py compatibility
TS2VecDataset = LSTMEncoderDataset

# Flags for run.py to route pipelines
HAS_CUSTOM_PIPELINE = False   # Uses Stage 1 + Stage 2 like model-1
IS_GRAPH_MODEL = False
IS_FROZEN_GRAPH = False

# Flag to tell run.py this model uses supervised Stage 1 (not contrastive)
IS_SUPERVISED_ENCODER = True
