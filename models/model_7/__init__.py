"""
Model-7: The Ultimate Hybrid Spatio-Temporal Graph Neural Network

Uses the standard 3-stage pipeline (HAS_CUSTOM_PIPELINE = False).
Stage 1 is bypassed automatically because prepare_hybrid.py pre-computes 
the 325-dim TS2Vec_Embeddings.npy (320 TS2Vec + 5 Raw).
Stage 2 uses HybridGraphModel to split the embeddings, pass the raw data 
through an LSTM, and fuse them before the Graph.
"""

from .graph_forecast import HybridGraphModel
from ..model_6.datasets import GraphForecastDataset

FrozenGraphModel = HybridGraphModel

HAS_CUSTOM_PIPELINE = False
IS_GRAPH_MODEL = True
IS_FROZEN_GRAPH = True
IS_SUPERVISED_ENCODER = False
