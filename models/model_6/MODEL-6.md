# Model-6: Frozen LSTM + ST-GNN — Ablation of Model-4

## Overview

Model-6 is an **ablation experiment** designed to quantify the value of TS2Vec's self-supervised contrastive representations when used inside a Spatio-Temporal Graph Neural Network. It replaces TS2Vec with a standard LSTM encoder while keeping the entire graph architecture identical to Model-4.

## Architecture Comparison

| Component | Model-4 (Original) | Model-6 (Ablation) |
|---|---|---|
| **Embeddings** | Frozen TS2Vec (Dilated CNN + Contrastive Loss) | Frozen LSTM (Bidirectional, Supervised MSE) |
| **Embedding Dims** | 320 | 320 (identical) |
| **Spatial Layer** | Adaptive Graph Attention + ST-GCN | Adaptive Graph Attention + ST-GCN (identical) |
| **Adjacency Matrix** | $A = \text{Softmax}(\text{ReLU}(EE^T))$ | $A = \text{Softmax}(\text{ReLU}(EE^T))$ (identical) |
| **Forecast Head** | LSTM (2-layer) + MLP | LSTM (2-layer) + MLP (identical) |

## What This Experiment Proves

If Model-4 (TS2Vec + Graph) significantly outperforms Model-6 (LSTM + Graph), it proves that:
1. **Self-supervised contrastive embeddings** produce richer temporal features that enable the Adaptive Graph to learn better spatial routing patterns.
2. The **quality of temporal representations** directly impacts the effectiveness of the spatial GCN message-passing.
3. TS2Vec's multi-scale dilated CNN architecture captures hierarchical temporal patterns that a standard LSTM cannot match, even when both produce embeddings of identical dimensionality.

## Execution

```bash
# Stage 1 trains the LSTM encoder supervisedly, then Stage 2 trains the graph + forecast head
python run.py --pollutant PM2.5 --model model-6 --ts2vec-epochs 10 --forecast-epochs 100 --forecast-batch-size 32
```
