# Model-8: The Ultimate Fused ST-GNN

This model is a true hybrid architecture that fuses two distinctly learned feature spaces:
1. **Model 1's Unsupervised TS2Vec Embeddings (320-dim):** Contains robust, contrastive spatial-temporal contextual representations.
2. **Model 5's Supervised LSTM Embeddings (160-dim):** Contains highly-tuned features directly mapped to PM2.5/PM10 forecasting residuals.

By concatenating these feature spaces, we provide the **Adaptive Spatio-Temporal Graph Neural Network (ST-GNN)** with a massive **480-dimensional** representation that is both contextually aware (unsupervised) and target-aligned (supervised).

## Architecture
- **Stage 1:** Bypassed (Pre-computed).
- **Data Fusion:** `prepare_fusion.py` mathematically concatenates the `.npy` output of Model 1 and Model 5 along the feature dimension.
- **Stage 2:** The frozen 480-dimensional embeddings are fed into the `AdaptiveGraphAttention` adjacency matrix, processed by `STGCNLayer`, concatenated with spatial context, and then decoded by the `ForecastingHead` (LSTM).
