# Model-3: Spatio-Temporal Graph Neural Network (ST-GNN)

## Overview

Model-3 advances the pipeline to a true Spatio-Temporal Graph Neural Network. Inspired by Spectral UCB which models signals smoothly over a graph Laplacian, this architecture allows all 39 CAAQMS stations in Delhi to **talk to each other** and share features dynamically. 

Instead of relying on hardcoded geographic distances, Model-3 uses an **Adaptive Graph Attention** mechanism to learn the optimal station network topology directly from backpropagation.

## Architecture

```
Inputs: (Batch, 39 Stations, 16 Timesteps, 5 Features)
  │
  ├─► Local Encoder (TS2Vec) ──► Embeddings: (Batch, 39, 16, 320)
  │                                    │
  │   ┌────────────────────────────────┘
  │   ▼
  │ ┌────────────────────────────────────────────────────────┐
  │ │ Spatio-Temporal Graph Convolutional Layer (ST-GCN)     │
  │ │                                                        │
  │ │ 1. Compute Dynamic Graph Relations:                    │
  │ │    A_adaptive = Softmax(ReLU(E_node · E_node^T))       │
  │ │                                                        │
  │ │ 2. Neighborhood Feature Aggregation (Message Passing): │
  │ │    X_spatial = A_adaptive · X_local · W_spatial        │
  │ └────────────────────────────────────────────────────────┘
  │                                    │
  ▼                                    ▼
Local Representations               Spatial Context
  │                                    │
  └─────────────────┬──────────────────┘
                    ▼
          Concatenated Features: (Batch, 39, 16, 320 + 64)
                    │
                    ▼
          Forecasting Head (LSTM + MLP)
                    │
                    ▼
          Predictions: (Batch, 39) [µg/m³ for all stations]
```

## Key Difference from Model-2

In Model-2, each station was processed entirely independently. The TS2Vec embeddings and LSTM head learned temporal sequences, but had zero context of what was happening at neighboring stations.

Model-3 breaks this isolation. By applying `STGCNLayer`, if Station A consistently receives pollution plumes from Station B due to wind patterns, the adaptive matrix $A_{\text{adaptive}}$ will learn a high attention weight between them, allowing Station A's forecast to directly utilize Station B's current temporal features.
