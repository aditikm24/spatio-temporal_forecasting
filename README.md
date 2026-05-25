# Delhi CAAQMS Pollutant Forecasting Pipeline

A modular, experiment-driven pipeline for forecasting air pollutant concentrations (PM2.5, PM10, etc.) across Delhi CAAQMS monitoring stations using self-supervised time-series representation learning (TS2Vec) and advanced Spatio-Temporal Graph Neural Networks (ST-GNNs).

---

## Project Structure

```
delhi_caaqms_15min_data/
│
├── run.py                  # Main entry point — orchestrates and runs any model/experiment
├── data_processing.py      # CSV loading, feature engineering, caching
│
├── models/                 # Self-contained model pipelines
│   ├── __init__.py         # Dynamic model loader (importlib)
│   │
│   ├── model_1/            # Model-1: TS2Vec (frozen) + LSTM Pipeline
│   │   ├── __init__.py     # Registry exports
│   │   ├── encoder.py      # TS2Vec Encoder and Loss
│   │   ├── forecast_head.py# LSTM + MLP Forecasting Head
│   │   ├── datasets.py     # Stage-1 and Stage-2 Dataset classes
│   │   └── MODEL-1.md      # Model-1 architectural details
│   │
│   ├── model_2/            # Model-2: End-to-End Joint Fine-Tuning
│   │   ├── __init__.py     # Registry exports
│   │   ├── encoder.py      # Shared TS2Vec Encoder
│   │   ├── forecast_head.py# Shared LSTM + MLP Head
│   │   ├── end_to_end.py   # Joint Model & Dataset classes
│   │   └── MODEL-2.md      # Model-2 architectural details
│   │
│   ├── model_3/            # Model-3: Spatio-Temporal GNN (End-to-End ST-GNN)
│   │   ├── __init__.py     # Registry exports
│   │   ├── encoder.py      # TS2Vec Encoder
│   │   ├── forecast_head.py# LSTM + MLP Head
│   │   ├── graph.py        # Adaptive Graph Attention + GCN
│   │   ├── end_to_end.py   # Joint Spatio-Temporal Model class
│   │   └── MODEL-3.md      # Model-3 architectural details
│   │
│   └── model_4/            # Model-4: Frozen Spatio-Temporal GNN (FINAL EXPERIMENT)
│       ├── __init__.py     # Registry exports
│       ├── graph_forecast.py# ST-GCN + learned adaptive network topology
│       ├── datasets.py     # Embedded graph datasets
│       └── MODEL-4.md      # Model-4 architectural details
│
├── data/                   # Raw station CSV files (39 stations, 15-min intervals)
│   └── Raw_data_15Min_2023_site_*.csv
│
├── experiments/            # All experiment outputs (auto-created per run)
│   ├── PM2.5/
│   │   ├── model-1/        # Stage-by-stage frozen training results
│   │   ├── model-2/        # Joint end-to-end fine-tuning results
│   │   ├── model-3/        # Joint Spatio-Temporal Graph results
│   │   └── model-4/        # High-performance adaptive graph results (SUPERIOR STATE)
│   └── PM10/
│       ├── model-1/
│       ├── model-2/
│       ├── model-3/
│       └── model-4/
│
├── main.py                 # Legacy monolithic script (kept for reference)
└── _archive/               # Old logs and legacy one-off scripts
```

---

## Quick Start

### Run an experiment

```bash
# PM2.5 with Model-1 (Frozen TS2Vec + LSTM forecasting head)
python run.py --pollutant PM2.5 --model model-1

# PM2.5 with Model-2 (Joint End-to-End training of TS2Vec + LSTM)
python run.py --pollutant PM2.5 --model model-2

# PM2.5 with Model-3 (Spatio-Temporal Graph Neural Network)
python run.py --pollutant PM2.5 --model model-3

# PM2.5 with Model-4 (Adaptive Graph + Frozen Embeddings - THE FINAL EXPERIMENT)
python run.py --pollutant PM2.5 --model model-4 --forecast-epochs 100 --forecast-batch-size 32
```

### Run in the background (recommended for long training)

```bash
nohup python -u run.py --pollutant PM2.5 --model model-4 \
    > experiments/PM2.5/model-4/run.log 2>&1 &
```

### Monitor training progress dynamically

```bash
python check_logs.py --pollutant PM2.5 --model model-4 --tail 20
```

---

## Model Architectures

Currently supported model pipelines:

| ID | Pipeline Type | Encoder | Forecasting Head | Spatial Routing / GNN | Gradients / Learning |
|----|---------------|---------|-------------------|----------------------|----------------------|
| **`model-1`** | **Stage-by-Stage** | TS2Vec (Dilated Conv) | LSTM (2-layer) + MLP | None (Isolated stations) | **Frozen** TS2Vec embeddings. Gradients update forecasting head only. |
| **`model-2`** | **Joint End-to-End** | TS2Vec (Dilated Conv) | LSTM (2-layer) + MLP | None (Isolated stations) | **Joint Backpropagation**. TS2Vec encoder and LSTM head update simultaneously. |
| **`model-3`** | **ST-GNN (End-to-End)** | TS2Vec (Dilated Conv) | LSTM (2-layer) + MLP | Adaptive Graph Attention + GCN | **Joint Backpropagation**. Spatial relationships learned dynamically alongside representations. |
| **`model-4`** | **Frozen ST-GNN (FINAL)** | TS2Vec (Pre-computed) | LSTM (2-layer) + MLP | Adaptive Graph Attention + GCN | **Frozen Representations**. Fast training (~2-3 mins). Learns optimal spatial topologies directly. |

### Model-4: The Final & Superior Experiment
Model-4 is the crown jewel of this project, resolving the limitations of prior configurations:
1. **Best performance**: Achieves a **Mean $R^2$ of 0.9379** for PM2.5, significantly surpassing Model-1 (0.9127) and Model-3.
2. **Computational efficiency**: Trains in **2-3 minutes** compared to over 60 minutes for joint models, as it utilizes pre-computed contrastive representations.
3. **Cross-Station Message Passing**: Incorporates an Adaptive Graph Attention mechanism allowing all 39 CAAQMS stations in Delhi to dynamically route meteorological and pollutant data to one another based on backpropagation.

- Detailed design specifications can be found in:
  - `models/model_1/MODEL-1.md`
  - `models/model_2/MODEL-2.md`
  - `models/model_3/MODEL-3.md`
  - `models/model_4/MODEL-4.md`

---

## Data

- **Source:** Delhi CAAQMS (Continuous Ambient Air Quality Monitoring Stations)
- **Resolution:** 15-minute intervals
- **Year:** 2023 (and 2022 out-of-sample data for validation)
- **Stations:** 39 across Delhi (IMD, CPCB, DPCC, IITM networks)
- **Features used:** Target pollutant (normalized) + hour + day_of_week + day_of_month + month
- **Available pollutants:** PM2.5, PM10, NO, NO2, NOx, NH3, SO2, CO, Ozone, and more
