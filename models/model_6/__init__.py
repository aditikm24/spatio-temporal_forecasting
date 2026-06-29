"""
Model-6: Frozen LSTM + ST-GNN (Ablation of Model-4)

Ablation study that replaces the TS2Vec self-supervised encoder with a plain
LSTM encoder, then feeds the frozen LSTM embeddings through the same Adaptive
Graph Attention + ST-GCN spatial layer as Model-4. Everything else (graph
architecture, forecasting head, datasets) remains identical.

Purpose: Prove that TS2Vec contrastive representations provide superior spatial
routing compared to standard LSTM embeddings when fed into a Graph Neural Network.
"""

from .graph_forecast import FrozenGraphModel
from .datasets import GraphForecastDataset
from ..model_5.encoder import LSTMEncoder, supervised_embedding_loss

# Re-export the LSTM encoder for Stage 1
Encoder = LSTMEncoder
encoder_loss = supervised_embedding_loss

# Alias for run.py compatibility
from ..model_5.datasets import LSTMEncoderDataset as TS2VecDataset

# Flags for run.py to route pipelines
HAS_CUSTOM_PIPELINE = False   # Uses Stage 1 + Stage 2 like model-1
IS_GRAPH_MODEL = True          # Uses graph evaluation logic
IS_FROZEN_GRAPH = True         # Uses GraphForecastDataset in Stage 2

# Flag to tell run.py this model uses supervised Stage 1 (not contrastive)
IS_SUPERVISED_ENCODER = True
