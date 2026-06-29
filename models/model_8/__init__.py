"""
Model-8: The Perfect Fusion Architecture (TS2Vec + Supervised LSTM + ST-GNN)

This model mathematically fuses the Unsupervised representations from Model 1
and the Supervised representations from Model 5. It concatenates their 
embeddings to create a 480-dimensional feature space, which is then fed into 
the Adaptive Spatio-Temporal Graph Neural Network.
"""

from .graph_forecast import FrozenGraphModel
from ..model_6.datasets import GraphForecastDataset
from ..model_1.encoder import TS2VecEncoder as Encoder, hierarchical_contrastive_loss as encoder_loss

# Alias for run.py compatibility
from ..model_1.datasets import TS2VecDataset

# Flags for run.py to route pipelines
HAS_CUSTOM_PIPELINE = False    # Uses standard evaluate/forecast logic
IS_GRAPH_MODEL = True          # Uses graph evaluation logic
IS_FROZEN_GRAPH = True         # Skips Stage 1 entirely and trains on pre-computed embeddings
