# Delhi CAAQMS Pollutant Forecasting Pipeline

A modular, experiment-driven pipeline for forecasting air pollutant concentrations
(PM2.5, PM10, etc.) across Delhi CAAQMS monitoring stations using self-supervised
time-series representation learning (TS2Vec) and supervised forecasting heads.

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
│   └── model_2/            # Model-2: End-to-End Joint Fine-Tuning
│       ├── __init__.py     # Registry exports
│       ├── encoder.py      # Shared TS2Vec Encoder
│       ├── forecast_head.py# Shared LSTM + MLP Head
│       ├── end_to_end.py   # Joint Model & Dataset classes
│       └── MODEL-2.md      # Model-2 architectural details
│
├── data/                   # Raw station CSV files (39 stations, 15-min intervals)
│   └── Raw_data_15Min_2023_site_*.csv
│
├── experiments/            # All experiment outputs (auto-created per run)
│   ├── PM2.5/
│   │   ├── model-1/        # Stage-by-stage frozen training results
│   │   └── model-2/        # Joint end-to-end fine-tuning results (ACTIVE)
│   └── PM10/
│       └── model-1/        # PM10 stage-by-stage results (ACTIVE)
│
├── main.py                 # Legacy monolithic script (kept for reference)
└── _archive/               # Old logs and legacy one-off scripts
```

---

## Quick Start

### Run an experiment

```bash
# PM2.5 with model-1 (frozen TS2Vec + LSTM forecasting)
python run.py --pollutant PM2.5 --model model-1

# PM2.5 with model-2 (joint end-to-end training of TS2Vec + LSTM)
python run.py --pollutant PM2.5 --model model-2

# PM10 with model-1
python run.py --pollutant PM10 --model model-1
```

### Run in the background (recommended for long training)

```bash
nohup python -u run.py --pollutant PM2.5 --model model-2 \
    > experiments/PM2.5/model-2/run.log 2>&1 &
```

### Monitor training progress dynamically

```bash
python check_logs.py --pollutant PM2.5 --model model-2 --tail 20
```

---

## Model Architectures

Currently supported model pipelines:

| ID | Pipeline Type | Encoder | Forecasting Head | Gradients / Learning |
|----|---------------|---------|-------------------|----------------------|
| **`model-1`** | **Stage-by-Stage** | TS2Vec (Dilated Conv) | LSTM (2-layer) + MLP | **Frozen** TS2Vec embeddings. Gradients update the forecasting head only. |
| **`model-2`** | **Joint End-to-End** | TS2Vec (Dilated Conv) | LSTM (2-layer) + MLP | **Joint Backpropagation**. Gradients update the TS2Vec encoder and LSTM head simultaneously with differential learning rates (`lr*0.1` for encoder). |

- Detailed design specifications can be found in `models/model_1/MODEL-1.md` and `models/model_2/MODEL-2.md`.
- Adding a new model (e.g. `model-3`) is fully plug-and-play: simply add a folder `models/model_3/` with custom implementations and register the model variables.

---

## Data

- **Source:** Delhi CAAQMS (Continuous Ambient Air Quality Monitoring Stations)
- **Resolution:** 15-minute intervals
- **Year:** 2023
- **Stations:** 39 across Delhi (IMD, CPCB, DPCC, IITM networks)
- **Features used:** Target pollutant (normalized) + hour + day_of_week + day_of_month + month
- **Available pollutants:** PM2.5, PM10, NO, NO2, NOx, NH3, SO2, CO, Ozone, and more
