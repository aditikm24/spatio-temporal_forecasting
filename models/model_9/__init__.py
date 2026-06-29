"""
Model-9: Target-Aware TS2Vec + ST-GNN

This model modifies the TS2Vec self-supervised encoder to use a Multi-Task loss:
  Loss = hierarchical_contrastive_loss + lambda * MSE_loss

During Phase 1, the encoder learns embeddings that are BOTH deeply contextualized
(from contrastive learning) AND directly correlated with PM2.5/PM10 targets (from
supervised MSE). After training, the projection head is discarded and the frozen
target-aware embeddings are fed into the Adaptive ST-GNN in Phase 2.

This approach preserves the massive receptive field of TS2Vec's dilated convolutions
(which broke in Model 2 and Model 7's end-to-end attempts) while adding the 
target specificity that made Model 6's supervised LSTM so effective.
"""

from .encoder import TargetAwareTS2VecEncoder, multitask_ts2vec_loss
from .graph_forecast import FrozenGraphModel
from .datasets import TargetAwareTS2VecDataset
from ..model_4.datasets import GraphForecastDataset

# Re-export so run.py can use model_mod.Encoder, etc.
Encoder = TargetAwareTS2VecEncoder
encoder_loss = multitask_ts2vec_loss

# Alias for run.py compatibility
TS2VecDataset = TargetAwareTS2VecDataset

# Flags for run.py to route pipelines
HAS_CUSTOM_PIPELINE = False    # Uses standard Stage 1 + Stage 2 pipeline
IS_GRAPH_MODEL = True          # Uses graph evaluation logic
IS_FROZEN_GRAPH = True         # Uses GraphForecastDataset in Stage 2

# Flag to tell run.py this model uses multi-task Phase 1 training
IS_MULTITASK_ENCODER = True
