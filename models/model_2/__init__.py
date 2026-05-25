"""
Model-2: End-to-End TS2Vec + LSTM (Joint Fine-Tuning)

Unlike model-1 which freezes TS2Vec embeddings, model-2 trains the
TS2Vec encoder and LSTM forecasting head jointly so that gradients
from the forecasting loss flow back through the encoder, producing
task-specific representations.
"""

from .end_to_end import EndToEndModel, EndToEndDataset
from .encoder import TS2VecEncoder, hierarchical_contrastive_loss
from .forecast_head import ForecastingHead

# Standard interface expected by run.py (unused for model-2's custom pipeline)
from ..model_1.datasets import TS2VecDataset, ForecastDataset

Encoder = TS2VecEncoder
encoder_loss = hierarchical_contrastive_loss

# Flag that tells run.py to use the custom pipeline
HAS_CUSTOM_PIPELINE = True
