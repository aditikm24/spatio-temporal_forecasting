# Model-1: TS2Vec + LSTM Forecasting Pipeline

## Overview

Model-1 is a two-stage pipeline for pollutant concentration forecasting:

1. **Stage 1 (Self-Supervised):** A TS2Vec encoder learns general-purpose temporal
   representations from the raw time-series data without any labels.
2. **Stage 2 (Supervised):** An LSTM + MLP forecasting head is trained on top of
   the frozen TS2Vec embeddings to predict the pollutant value 1 hour ahead.

---

## Stage 1 — TS2Vec Encoder

### Architecture

```
Input (Batch, 200, 5)
  │
  ▼
Linear(5 → 64)                    # Input projection
  │
  ▼
┌─────────────────────────────┐
│  10 × DilatedConvBlock(64)  │    # Dilations: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
│    ├── GELU                 │
│    ├── Conv1d(64, 64, k=3)  │
│    ├── GELU                 │
│    ├── Conv1d(64, 64, k=3)  │
│    └── + Residual skip      │
└─────────────────────────────┘
  │
  ▼
Linear(64 → 320)                   # Output projection
  │
  ▼
Output (Batch, 200, 320)           # 320-dim embedding per timestep
```

### Training Details

| Parameter        | Value   |
|------------------|---------|
| Crop length      | 200 timesteps |
| Hidden dim       | 64 |
| Output dim       | 320 |
| Depth            | 10 dilated blocks |
| Optimizer        | AdamW (lr=0.001) |
| Epochs           | 10 |
| Batch size       | 256 |
| Gradient clip    | max_norm=1.0 |
| Multi-GPU        | DataParallel (4× RTX 3080) |

### Loss Function — Hierarchical Contrastive Loss

The encoder is trained using TS2Vec's hierarchical contrastive loss which
operates at multiple temporal resolutions:

1. Two augmented views are created by applying random binary masks
2. Both views are passed through the same encoder
3. At each resolution level:
   - **Instance contrastive loss:** Pulls same-timestamp embeddings from the
     two views together, pushes different-instance embeddings apart
   - **Temporal contrastive loss:** Pulls same-instance embeddings at the same
     timestamp together, pushes different-timestamp embeddings apart
4. Representations are progressively max-pooled (2× downsampling) to create
   a hierarchy of temporal granularities

---

## Stage 2 — LSTM + MLP Forecasting Head

### Architecture

```
Input (Batch, 16, 320)             # 16-step window of TS2Vec embeddings
  │
  ▼
LSTM(input=320, hidden=128, layers=2, dropout=0.2)
  │
  ▼
Take last hidden state (Batch, 128)
  │
  ▼
Linear(128 → 64) + ReLU + Dropout(0.2)
  │
  ▼
Linear(64 → 32) + ReLU + Dropout(0.2)
  │
  ▼
Linear(32 → 1)
  │
  ▼
Output (Batch,)                    # Predicted pollutant value (µg/m³)
```

### Training Details

| Parameter            | Value          |
|----------------------|----------------|
| Context window       | 16 timesteps (4 hours) |
| Forecast horizon     | 4 timesteps (1 hour ahead) |
| LSTM hidden dim      | 128 |
| LSTM layers          | 2 |
| Dropout              | 0.2 |
| Optimizer            | AdamW (lr=0.001, weight_decay=1e-4) |
| LR scheduler         | ReduceLROnPlateau (factor=0.5, patience=3) |
| Loss                 | MSE |
| Max epochs           | 50 |
| Early stopping       | 10 epochs patience |
| Batch size           | 512 |
| Train/Val split      | 80/20 random (seed=42) |
| Multi-GPU            | DataParallel |

### Trainable Parameters

| Component           | Parameters |
|---------------------|------------|
| LSTM                | ~264K |
| MLP                 | ~10K |
| **Total**           | **~274K** |

---

## Saved Artifacts

After a complete run, the following files are saved in `experiments/<pollutant>/model-1/`:

| File | Description |
|------|-------------|
| `ts2vec_weights.pth` | TS2Vec encoder weights (self-supervised) |
| `forecast_head_best.pth` | Best LSTM+MLP weights (lowest validation loss) |
| `forecast_head_current.pth` | Latest LSTM+MLP weights (last epoch) |
| `TS2Vec_Embeddings.npy` | Pre-computed embeddings for all stations |
| `Processed_TS2Vec_Input.npy` | Normalized feature arrays |
| `Target_Raw.npy` | Raw pollutant target values |
| `Station_Names.npy` | Station name labels |
| `station_results_summary.csv` | Per-station RMSE, MAE, R², MAPE |
| `station_plots/` | Individual forecast plots per station |

---

## Evaluation Metrics

Each station is evaluated on the **validation set** (20% random split) with:

| Metric | Description |
|--------|-------------|
| **RMSE** | Root Mean Squared Error (µg/m³) |
| **MAE** | Mean Absolute Error (µg/m³) |
| **R²** | Coefficient of Determination |
| **MAPE** | Mean Absolute Percentage Error (ignoring near-zero actuals) |
