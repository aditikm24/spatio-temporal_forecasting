# Model-5: LSTM Encoder — Ablation of Model-1

## Overview

Model-5 is an **ablation experiment** designed to quantify the value of TS2Vec's self-supervised contrastive learning by replacing it with a standard LSTM encoder.

## Architecture Comparison

| Component | Model-1 (Original) | Model-5 (Ablation) |
|---|---|---|
| **Stage 1 Encoder** | TS2Vec (10-layer Dilated CNN) | Bidirectional LSTM (2-layer) |
| **Stage 1 Training** | Self-supervised (Hierarchical Contrastive Loss) | Supervised (MSE Loss on pollutant forecast) |
| **Stage 1 Output** | 320-dim per-timestep embeddings | 320-dim per-timestep embeddings (identical shape) |
| **Stage 2 Head** | LSTM (2-layer) + MLP | LSTM (2-layer) + MLP (identical) |
| **Stage 2 Input** | Frozen TS2Vec embeddings | Frozen LSTM embeddings |

## Key Design Decision

The LSTM encoder uses a **bidirectional** 2-layer LSTM with `hidden_size=160`. The bidirectional output (160 × 2 = 320) exactly matches TS2Vec's `output_dims=320`, ensuring all downstream components (ForecastingHead, GraphForecastModel) work without any modification.

## What This Experiment Proves

If Model-1 (TS2Vec) significantly outperforms Model-5 (LSTM), it proves that:
1. **Self-supervised contrastive pre-training** produces richer temporal representations than supervised LSTM encoding.
2. **Dilated CNNs** capture multi-scale temporal patterns more effectively than recurrent architectures for air quality data.
3. The TS2Vec component is **not redundant** — it is a critical contributor to the pipeline's performance.

## Execution

```bash
python run.py --pollutant PM2.5 --model model-5 --ts2vec-epochs 10 --forecast-epochs 50
```
