# evaluate_stations.py - Runs ONLY the evaluation part using existing embeddings
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os
import re
import glob
import logging
import datetime
import sys

# Setup logging
log_filename = f"evaluation_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(sys.stdout)
    ]
)

# ---- Step 1: Extract station names from CSV filenames ----
logging.info("Extracting station names from CSV files...")
csv_files = sorted(glob.glob('*.csv'))
station_names = []
for file_name in csv_files:
    match = re.search(r'site_\d+_(.+?)_15Min\.csv', file_name)
    if match:
        name = match.group(1).replace('_', ' ')
    else:
        name = file_name.replace('.csv', '')
    station_names.append(name)
    logging.info(f"  [{len(station_names)}] {name}")

logging.info(f"Total stations: {len(station_names)}")

# ---- Step 2: Load existing embeddings and rebuild targets ----
logging.info("Loading embeddings...")
embeddings = np.load('TS2Vec_Embeddings_Custom.npy')  # (39, 35040, 320)
logging.info(f"Embeddings shape: {embeddings.shape}")

# Rebuild targets from CSV files (in same order)
logging.info("Rebuilding targets from CSV files...")
all_targets = []
for file_name in csv_files:
    df = pd.read_csv(file_name)
    df['PM2.5'] = df['PM2.5 (µg/m³)'].interpolate(method='linear').bfill().ffill()
    all_targets.append(df['PM2.5'].values)

targets = np.array(all_targets)
targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
logging.info(f"Targets shape: {targets.shape}")

# ---- Step 3: Setup forecasting ----
horizon = 4  # 1 Hour Ahead Forecast
num_stations = embeddings.shape[0]
emb_dim = embeddings.shape[2]

X = embeddings[:, :-horizon, :]
y = targets[:, horizon:]

logging.info(f"Dataset mapped. X shape: {X.shape}, y shape: {y.shape}")

split_idx = int(X.shape[1] * 0.8)

# Train global Ridge Regression
X_train = X[:, :split_idx, :].reshape(-1, emb_dim)
y_train = y[:, :split_idx].flatten()

logging.info("Training the global Ridge Regression forecasting head...")
regressor = Ridge(alpha=1.0)
regressor.fit(X_train, y_train)
logging.info("Ridge Regression trained.")

# ---- Step 4: Per-Station Evaluation ----
os.makedirs('station_plots', exist_ok=True)

logging.info("\n" + "="*80)
logging.info("PER-STATION FORECASTING RESULTS (1 Hour Ahead)")
logging.info("="*80)

results = []

def compute_mape(y_true, y_pred):
    """Mean Absolute Percentage Error, ignoring near-zero actuals."""
    mask = np.abs(y_true) > 1.0
    if mask.sum() == 0:
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

for i in range(num_stations):
    name = station_names[i]

    X_test_i = X[i, split_idx:, :]
    y_test_i = y[i, split_idx:]

    pred_i = regressor.predict(X_test_i)

    rmse_i = np.sqrt(mean_squared_error(y_test_i, pred_i))
    mae_i = mean_absolute_error(y_test_i, pred_i)
    r2_i = r2_score(y_test_i, pred_i)
    mape_i = compute_mape(y_test_i, pred_i)

    results.append({
        'Station': name,
        'RMSE': round(rmse_i, 2),
        'MAE': round(mae_i, 2),
        'R2': round(r2_i, 4),
        'MAPE (%)': round(mape_i, 2)
    })

    logging.info(f"\n--- Station {i+1}/{num_stations}: {name} ---")
    logging.info(f"  RMSE:     {rmse_i:.2f} µg/m³")
    logging.info(f"  MAE:      {mae_i:.2f} µg/m³")
    logging.info(f"  R²:       {r2_i:.4f}")
    logging.info(f"  MAPE:     {mape_i:.2f}%")

    # ---- Plot ----
    plt.figure(figsize=(16, 6))

    plot_len = min(480, len(y_test_i))
    start_plot = min(1000, len(y_test_i) - plot_len)
    end_plot = start_plot + plot_len

    plt.plot(y_test_i[start_plot:end_plot], label="Actual PM2.5", color='#2c3e50', linewidth=2)
    plt.plot(pred_i[start_plot:end_plot], label="TS2Vec Forecast", color='#e74c3c', linewidth=2, linestyle='--')
    plt.title(f"TS2Vec Forecasting - 1 Hour Ahead - {name}", fontsize=14)
    plt.ylabel("PM2.5 (µg/m³)", fontsize=12)
    plt.xlabel("Timesteps (15-min intervals)", fontsize=12)
    plt.legend(loc="upper right", fontsize=12)
    plt.grid(True, alpha=0.3)

    textstr = f'RMSE: {rmse_i:.2f}\nMAE: {mae_i:.2f}\nR²: {r2_i:.4f}\nMAPE: {mape_i:.1f}%'
    plt.text(0.02, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    safe_name = name.replace(' ', '_').replace('/', '_')
    plot_path = f'station_plots/forecast_{safe_name}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info(f"  Plot saved: {plot_path}")

# ---- Summary CSV ----
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('RMSE')
results_df.to_csv('station_results_summary.csv', index=False)

logging.info("\n" + "="*80)
logging.info("SUMMARY TABLE (sorted by RMSE)")
logging.info("="*80)
logging.info("\n" + results_df.to_string(index=False))

# ---- Overall Metrics ----
logging.info("\n" + "="*80)
logging.info("OVERALL METRICS (across all stations)")
logging.info("="*80)
logging.info(f"  Mean RMSE:  {results_df['RMSE'].mean():.2f} µg/m³")
logging.info(f"  Mean MAE:   {results_df['MAE'].mean():.2f} µg/m³")
logging.info(f"  Mean R²:    {results_df['R2'].mean():.4f}")
logging.info(f"  Mean MAPE:  {results_df['MAPE (%)'].mean():.2f}%")
logging.info(f"\nResults saved to station_results_summary.csv")
logging.info(f"Individual plots saved to station_plots/ directory")
logging.info("\n=== EVALUATION COMPLETE ===")
