# Model-2: End-to-End TS2Vec + LSTM (Joint Fine-Tuning)

## Overview

Model-2 improves upon Model-1 by training the TS2Vec encoder and LSTM
forecasting head **jointly** instead of in two frozen stages.

| Aspect | Model-1 | Model-2 |
|--------|---------|---------|
| TS2Vec training | Self-supervised (contrastive) | Warm-started, then fine-tuned with forecasting loss |
| Embeddings | Frozen after pre-training | Updated during forecasting training |
| Gradients | Only flow through LSTM | Flow through LSTM **and** TS2Vec encoder |
| Expected benefit | General representations | Task-specific representations |

## Architecture

```
Input (Batch, 16, 5)                # Raw normalized features
  │
  ▼
┌─────────────────────────────────┐
│  TS2VecEncoder                  │  ← Gradients flow here too!
│    Linear(5 → 64)               │
│    10 × DilatedConvBlock(64)    │
│    Linear(64 → 320)             │
└─────────────────────────────────┘
  │
  ▼
Embeddings (Batch, 16, 320)
  │
  ▼
┌─────────────────────────────────┐
│  ForecastingHead                │
│    LSTM(320, 128, layers=2)     │
│    MLP(128 → 64 → 32 → 1)      │
└─────────────────────────────────┘
  │
  ▼
Prediction (Batch,)                 # µg/m³
```

## Training Strategy

1. **Warm start:** Load pre-trained TS2Vec weights from model-1 (if available)
2. **Differential learning rates:**
   - TS2Vec encoder: `lr × 0.1` (slower updates to preserve learned patterns)
   - LSTM head: `lr` (full learning rate)
3. **Joint training:** Single MSE loss on forecasting target, gradients update both components
4. **Same validation:** 80/20 random split, early stopping, ReduceLROnPlateau

## Training Details

| Parameter            | Value          |
|----------------------|----------------|
| Window size          | 16 timesteps (4 hours) |
| Forecast horizon     | 4 timesteps (1 hour ahead) |
| Encoder LR           | 0.0001 (10× slower) |
| Head LR              | 0.001 |
| Optimizer            | AdamW (weight_decay=1e-4) |
| LR scheduler         | ReduceLROnPlateau (factor=0.5, patience=3) |
| Loss                 | MSE |
| Max epochs           | 50 |
| Early stopping       | 10 epochs patience |
| Batch size           | 128 (smaller due to full backprop through encoder) |
| Gradient clipping    | max_norm=1.0 |

## Key Difference from Model-1

In Model-1, the TS2Vec encoder was trained with a self-supervised contrastive
loss that knows nothing about the downstream forecasting task. The resulting
embeddings are "general purpose" — they capture temporal structure but may miss
patterns specifically useful for predicting future pollutant values.

Model-2 fixes this by allowing the forecasting loss to reshape the encoder's
representations. The encoder learns to emphasize features that help predict
future values, while the LSTM head simultaneously adapts to these changing
representations.
