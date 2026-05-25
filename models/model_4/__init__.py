"""
Model-4: Frozen Spatio-Temporal Graph Neural Network (Frozen ST-GNN)

Takes pre-computed TS2Vec embeddings (frozen), runs them through an Adaptive 
Graph Attention layer (so stations can talk to each other), and then through 
an LSTM head.
"""

from .graph_forecast import FrozenGraphModel
from .datasets import GraphForecastDataset
from ..model_1.encoder import TS2VecEncoder, hierarchical_contrastive_loss

# We re-export these so Stage 1 TS2Vec training works identically to Model-1
Encoder = TS2VecEncoder
encoder_loss = hierarchical_contrastive_loss
from ..model_1.datasets import TS2VecDataset

# Flags for run.py to route pipelines
HAS_CUSTOM_PIPELINE = False  # Uses Stage 1 + Stage 2 like model-1
IS_GRAPH_MODEL = True        # Uses graph evaluation logic
IS_FROZEN_GRAPH = True       # Uses GraphForecastDataset in Stage 2
