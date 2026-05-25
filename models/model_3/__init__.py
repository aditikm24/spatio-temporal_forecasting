"""
Model-3: Spatio-Temporal Graph Neural Network (ST-GNN)

Incorporates Adaptive Graph Attention to let stations "talk" to each other
(spatial message passing) before sequence modeling.
"""

from .end_to_end import EndToEndModel, EndToEndDataset
from .encoder import TS2VecEncoder, hierarchical_contrastive_loss
from .forecast_head import ForecastingHead

# Standard interface expected by run.py (unused for custom pipeline)
from ..model_1.datasets import TS2VecDataset, ForecastDataset

Encoder = TS2VecEncoder
encoder_loss = hierarchical_contrastive_loss

# Flags that tell run.py to use the custom ST-GNN pipeline
HAS_CUSTOM_PIPELINE = True
IS_GRAPH_MODEL = True
