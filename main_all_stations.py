# %%
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import glob
import logging
import datetime
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
import math
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os
import re
import argparse

# Parse command line arguments to support multiple experiments
parser = argparse.ArgumentParser()
parser.add_argument('--pollutant', type=str, default='PM2.5', choices=['PM2.5', 'PM10'], help='Pollutant type to model')
parser.add_argument('--model', type=str, default='model-1', help='Model name/ID for the experiment')
args, unknown = parser.parse_known_args()

pollutant = args.pollutant
model_name = args.model

# Set up experiment directory
exp_dir = f"experiments/{pollutant}/{model_name}"
os.makedirs(exp_dir, exist_ok=True)

# Setup logging inside the experiment directory
log_filename = os.path.join(exp_dir, f"execution_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(sys.stdout)
    ]
)

logging.info(f"=== Experiment Configuration ===")
logging.info(f"  Pollutant: {pollutant}")
logging.info(f"  Model ID:  {model_name}")
logging.info(f"  Directory: {exp_dir}")
logging.info(f"=================================")

# Dynamic path variables
processed_input_path = os.path.join(exp_dir, 'Processed_TS2Vec_Input.npy')
target_raw_path = os.path.join(exp_dir, 'Target_Raw.npy')
station_names_path = os.path.join(exp_dir, 'Station_Names.npy')
embeddings_path = os.path.join(exp_dir, 'TS2Vec_Embeddings.npy')
ts2vec_weights_path = os.path.join(exp_dir, 'ts2vec_weights.pth')
forecast_head_best_path = os.path.join(exp_dir, 'forecast_head_best.pth')
forecast_head_current_path = os.path.join(exp_dir, 'forecast_head_current.pth')
station_plots_dir = os.path.join(exp_dir, 'station_plots')

# Only process data if it does not already exist in the experiment directory
if not os.path.exists(processed_input_path) or not os.path.exists(target_raw_path) or not os.path.exists(station_names_path):
    logging.info("Starting Data Processing for ALL stations...")
    csv_files = glob.glob('*.csv')
    logging.info(f"Found {len(csv_files)} CSV files.")

    if len(csv_files) == 0:
        logging.error("No CSV files found in the current directory!")
        sys.exit(1)

    all_data = []
    all_targets = []
    station_names = []

    for file_name in csv_files:
        try:
            df = pd.read_csv(file_name)
            df['Timestamp'] = pd.to_datetime(df['Timestamp'])

            # Determine the target column name dynamically
            col_name = f"{pollutant} (µg/m³)"
            if col_name not in df.columns:
                # Fallback to handle encoding variation of micro symbol (µ)
                matched_col = None
                for c in df.columns:
                    if c.startswith(pollutant) and ('g/m' in c or 'm³' in c or 'µ' in c):
                        matched_col = c
                        break
                if matched_col:
                    col_name = matched_col
                else:
                    logging.warning(f"Could not find column for {pollutant} in {file_name}. Skipping this station.")
                    continue

            # Interpolate missing values for this pollutant
            df[pollutant] = df[col_name].interpolate(method='linear').bfill().ffill()

            # Extract Temporal Features
            df['hour'] = df['Timestamp'].dt.hour
            df['day_of_week'] = df['Timestamp'].dt.dayofweek
            df['day_of_month'] = df['Timestamp'].dt.day
            df['month'] = df['Timestamp'].dt.month

            # Normalize pollutant column
            scaler_pollutant = StandardScaler()
            df[f'{pollutant}_norm'] = scaler_pollutant.fit_transform(df[[pollutant]])

            scaler_time = StandardScaler()
            time_features = ['hour', 'day_of_week', 'day_of_month', 'month']
            df[time_features] = scaler_time.fit_transform(df[time_features])

            features = [f'{pollutant}_norm'] + time_features
            data = df[features].values
            
            all_data.append(data)
            all_targets.append(df[pollutant].values)
            
            # Extract station name from filename
            match = re.search(r'site_\d+_(.+?)_15Min\.csv', file_name)
            if match:
                name = match.group(1).replace('_', ' ')
            else:
                name = file_name.replace('.csv', '')
            station_names.append(name)
            logging.info(f"  Processed: {name} ({file_name})")
        except Exception as e:
            logging.error(f"Error processing file {file_name}: {e}")

    data = np.array(all_data) # Shape: (Num_Stations, Seq_Len, Features)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0) # Remove NaNs or Infs
    targets = np.array(all_targets)
    targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)

    np.save(target_raw_path, targets)
    np.save(processed_input_path, data)
    np.save(station_names_path, np.array(station_names))

    logging.info(f"Data processed successfully. TS2Vec Input Shape: {data.shape}")
else:
    logging.info("Found existing raw processed data and targets in experiment folder. Skipping data extraction.")

# %%
class DilatedConvBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)

    def forward(self, x):
        res = x
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + res

class TS2VecEncoder(nn.Module):
    def __init__(self, input_dims=5, hidden_dims=64, output_dims=320, depth=10):
        super().__init__()
        self.input_projection = nn.Linear(input_dims, hidden_dims)

        self.dilated_blocks = nn.ModuleList([
            DilatedConvBlock(hidden_dims, 2**i) for i in range(depth)
        ])
        self.output_projection = nn.Linear(hidden_dims, output_dims)

    def forward(self, x, mask=None):
        x = self.input_projection(x)
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0)
        x = x.transpose(1, 2)
        for block in self.dilated_blocks:
            x = block(x)
        x = x.transpose(1, 2)
        return self.output_projection(x)

logging.info("TS2Vec Encoder Architecture Defined.")

# %%
def instance_contrastive_loss(z1, z2):
    B, T, D = z1.size()
    z = torch.cat([z1, z2], dim=0)
    z = z.transpose(0, 1)
    sim = torch.matmul(z, z.transpose(1, 2)) / math.sqrt(D)

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    target = torch.arange(B, device=z1.device)
    loss = (logits[:, :B, B-1:] + logits[:, B:, :B]).gather(2, target.unsqueeze(0).unsqueeze(2).expand(T, B, 1)).squeeze(2)
    return loss.mean()

def temporal_contrastive_loss(z1, z2):
    B, T, D = z1.size()
    z = torch.cat([z1, z2], dim=1)
    sim = torch.matmul(z, z.transpose(1, 2)) / math.sqrt(D)

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    target = torch.arange(T, device=z1.device)
    loss = (logits[:, :T, T-1:] + logits[:, T:, :T]).gather(2, target.unsqueeze(0).unsqueeze(2).expand(B, T, 1)).squeeze(2)
    return loss.mean()

def hierarchical_contrastive_loss(z1, z2, alpha=0.5):
    loss = torch.tensor(0., device=z1.device)
    while z1.size(1) > 1:
        loss += alpha * instance_contrastive_loss(z1, z2) + (1 - alpha) * temporal_contrastive_loss(z1, z2)
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    loss += instance_contrastive_loss(z1, z2)
    return loss

logging.info("Hierarchical Contrastive Loss Defined.")

# %%
class TS2VecDataset(Dataset):
    def __init__(self, data, crop_length=200):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.crop_length = crop_length
        self.num_stations = data.shape[0]
        self.total_len = data.shape[1]
        self.crops_per_station = self.total_len - self.crop_length

    def __len__(self):
        return self.num_stations * self.crops_per_station

    def __getitem__(self, idx):
        station_idx = idx // self.crops_per_station
        time_idx = idx % self.crops_per_station
        return self.data[station_idx, time_idx:time_idx + self.crop_length, :]

def train_ts2vec_from_scratch():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Training on: {device}")

    try:
        raw_data = np.load(processed_input_path)
    except FileNotFoundError:
        logging.error(f"Please ensure {processed_input_path} is available.")
        return

    dataset = TS2VecDataset(raw_data, crop_length=200)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = TS2VecEncoder(input_dims=5, hidden_dims=64, output_dims=320)
    
    if torch.cuda.device_count() > 1:
        logging.info(f"Using {torch.cuda.device_count()} GPUs via DataParallel!")
        model = nn.DataParallel(model)
        
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    epochs = 10
    model.train()

    logging.info("Starting Training...")
    for epoch in range(epochs):
        epoch_loss = 0
        for i, batch in enumerate(dataloader):
            batch = batch.to(device)
            optimizer.zero_grad()

            mask1 = (torch.rand(batch.shape[:2], device=device) < 0.5)
            mask2 = (torch.rand(batch.shape[:2], device=device) < 0.5)

            z1 = model(batch, mask=mask1)
            z2 = model(batch, mask=mask2)

            loss = hierarchical_contrastive_loss(z1, z2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            
            if (i + 1) % 500 == 0:
                logging.info(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(dataloader)}] | Loss: {loss.item():.4f}")

        logging.info(f"Epoch [{epoch+1}/{epochs}] Completed | Average Loss: {epoch_loss/len(dataloader):.4f}")

    logging.info("Saving model weights...")
    if isinstance(model, nn.DataParallel):
        torch.save(model.module.state_dict(), ts2vec_weights_path)
    else:
        torch.save(model.state_dict(), ts2vec_weights_path)
        
    logging.info("Extracting final embeddings...")
    model.eval()
    
    all_embeddings = []
    with torch.no_grad():
        for station_idx in range(raw_data.shape[0]):
            station_tensor = torch.tensor(raw_data[station_idx:station_idx+1], dtype=torch.float32).to(device)
            emb = model(station_tensor)
            all_embeddings.append(emb.cpu().numpy().squeeze(0))
            
    embeddings = np.array(all_embeddings)

    np.save(embeddings_path, embeddings)
    logging.info(f"Success! Custom Embeddings Saved. Shape: {embeddings.shape}")

if not os.path.exists(embeddings_path) or not os.path.exists(target_raw_path) or not os.path.exists(station_names_path):
    logging.info("Existing embeddings or targets not found. Training TS2Vec from scratch...")
    train_ts2vec_from_scratch()
else:
    logging.info(f"Found existing TS2Vec embeddings and target data in {exp_dir}. Skipping TS2Vec training to save time.")

# %%
# ============================================================================
# STAGE 2: SUPERVISED FORECASTING HEAD (LSTM + MLP)
# ============================================================================
import json

logging.info("=" * 80)
logging.info(f"STAGE 2: SUPERVISED FORECASTING HEAD (LSTM + MLP) for {pollutant}")
logging.info("=" * 80)

logging.info("Loading embeddings and raw targets...")
embeddings = np.load(embeddings_path)  # (Num_Stations, Seq_Len, 320)
targets = np.load(target_raw_path)  # (Num_Stations, Seq_Len)
station_names = np.load(station_names_path, allow_pickle=True).tolist()

horizon = 4       # 1 Hour Ahead (4 x 15min)
window_size = 16  # Use last 16 timesteps of embeddings as context
num_stations = embeddings.shape[0]
emb_dim = embeddings.shape[2]

logging.info(f"Embeddings shape: {embeddings.shape}")
logging.info(f"Targets shape:    {targets.shape}")
logging.info(f"Horizon:          {horizon} steps (1 hour)")
logging.info(f"Context window:   {window_size} steps ({window_size * 15} minutes)")

# ---- Forecasting Head Architecture ----
class ForecastingHead(nn.Module):
    """LSTM + MLP forecasting head on top of TS2Vec embeddings."""
    def __init__(self, input_dim=320, lstm_hidden=128, lstm_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0
        )
        self.mlp = nn.Sequential(
            nn.Linear(lstm_hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)           # (Batch, Window, lstm_hidden)
        last_hidden = lstm_out[:, -1, :]     # Take last timestep: (Batch, lstm_hidden)
        return self.mlp(last_hidden).squeeze(-1)  # (Batch,)


# ---- Forecast Dataset ----
class ForecastDataset(Dataset):
    def __init__(self, embeddings, targets, window_size=16, horizon=4):
        self.window_size = window_size
        self.horizon = horizon
        self.num_stations = embeddings.shape[0]
        self.seq_len = embeddings.shape[1]
        self.valid_len = self.seq_len - window_size - horizon + 1

        self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return self.num_stations * self.valid_len

    def __getitem__(self, idx):
        station_idx = idx // self.valid_len
        time_idx = idx % self.valid_len

        x = self.embeddings[station_idx, time_idx:time_idx + self.window_size, :]
        y = self.targets[station_idx, time_idx + self.window_size - 1 + self.horizon]
        return x, y, station_idx


# ---- Random Train/Val Split ----
full_dataset = ForecastDataset(embeddings, targets, window_size, horizon)

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

logging.info(f"Train samples: {len(train_dataset):,}")
logging.info(f"Val samples:   {len(val_dataset):,}")

train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

# ---- Initialize Model ----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
forecast_model = ForecastingHead(input_dim=emb_dim, lstm_hidden=128, lstm_layers=2, dropout=0.2)

if torch.cuda.device_count() > 1:
    logging.info(f"Using {torch.cuda.device_count()} GPUs for forecasting head!")
    forecast_model = nn.DataParallel(forecast_model)

forecast_model = forecast_model.to(device)
optimizer = torch.optim.AdamW(forecast_model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
criterion = nn.MSELoss()

total_params = sum(p.numel() for p in forecast_model.parameters() if p.requires_grad)
logging.info(f"Forecasting Head - Total trainable parameters: {total_params:,}")

# ---- Training Loop ----
epochs = 50
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 10

logging.info(f"Starting forecasting head training for {epochs} epochs...")

for epoch in range(epochs):
    # --- Train ---
    forecast_model.train()
    train_loss = 0
    for i, (x, y_batch, _) in enumerate(train_loader):
        x, y_batch = x.to(device), y_batch.to(device)
        optimizer.zero_grad()
        pred = forecast_model(x)
        loss = criterion(pred, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(forecast_model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()

        if (i + 1) % 200 == 0:
            logging.info(f"  Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}] | Train Loss: {loss.item():.4f}")

    avg_train_loss = train_loss / len(train_loader)

    # --- Validate ---
    forecast_model.eval()
    val_loss = 0
    with torch.no_grad():
        for x, y_batch, _ in val_loader:
            x, y_batch = x.to(device), y_batch.to(device)
            pred = forecast_model(x)
            loss = criterion(pred, y_batch)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)
    scheduler.step(avg_val_loss)

    current_lr = optimizer.param_groups[0]['lr']
    logging.info(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}")

    # Save current weights
    state_dict = forecast_model.module.state_dict() if isinstance(forecast_model, nn.DataParallel) else forecast_model.state_dict()
    torch.save(state_dict, forecast_head_current_path)

    # Save best weights
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(state_dict, forecast_head_best_path)
        logging.info(f"  >> New best model saved! Val Loss: {avg_val_loss:.4f}")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= early_stop_patience:
            logging.info(f"Early stopping triggered after {epoch+1} epochs (no improvement for {early_stop_patience} epochs)")
            break

logging.info(f"Forecasting head training complete. Best Val Loss: {best_val_loss:.4f}")

# ============================================================================
# STAGE 3: PER-STATION EVALUATION
# ============================================================================

logging.info("\n" + "=" * 80)
logging.info(f"STAGE 3: PER-STATION EVALUATION (using best model) for {pollutant}")
logging.info("=" * 80)

# Load best model
eval_model = ForecastingHead(input_dim=emb_dim, lstm_hidden=128, lstm_layers=2, dropout=0.0).to(device)
eval_model.load_state_dict(torch.load(forecast_head_best_path, map_location=device))
eval_model.eval()

os.makedirs(station_plots_dir, exist_ok=True)

results = []

def compute_mape(y_true, y_pred):
    mask = np.abs(y_true) > 1.0
    if mask.sum() == 0:
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

logging.info("Extracting per-station predictions on validation set...")
station_preds = {i: [] for i in range(num_stations)}
station_trues = {i: [] for i in range(num_stations)}

with torch.no_grad():
    for x, y_batch, s_idx_batch in val_loader:
        x = x.to(device)
        preds = eval_model(x).cpu().numpy()
        y_batch = y_batch.numpy()
        s_idx_batch = s_idx_batch.numpy()
        
        for p, t, s in zip(preds, y_batch, s_idx_batch):
            station_preds[s].append(p)
            station_trues[s].append(t)

for i in range(num_stations):
    name = station_names[i]

    all_preds = np.array(station_preds[i])
    all_true = np.array(station_trues[i])

    if len(all_true) == 0:
        logging.warning(f"No validation data for {name}!")
        continue

    rmse_i = np.sqrt(mean_squared_error(all_true, all_preds))
    mae_i = mean_absolute_error(all_true, all_preds)
    r2_i = r2_score(all_true, all_preds)
    mape_i = compute_mape(all_true, all_preds)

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

    # ---- Plot for this station ----
    station_emb = embeddings[i]
    station_tgt = targets[i]
    valid_len = len(station_tgt) - window_size - horizon + 1
    
    plot_len = min(480, valid_len)
    start_plot = valid_len - plot_len
    
    plot_x = []
    plot_y = []
    for j in range(start_plot, valid_len):
        plot_x.append(station_emb[j:j + window_size])
        plot_y.append(station_tgt[j + window_size - 1 + horizon])
        
    plot_x = torch.tensor(np.array(plot_x), dtype=torch.float32).to(device)
    with torch.no_grad():
        plot_preds = eval_model(plot_x).cpu().numpy()
    plot_true = np.array(plot_y)

    plt.figure(figsize=(16, 6))
    plt.plot(plot_true, label="Actual " + pollutant, color='#2c3e50', linewidth=2)
    plt.plot(plot_preds, label="TS2Vec + LSTM Forecast", color='#e74c3c', linewidth=2, linestyle='--')
    plt.title(f"TS2Vec + LSTM Forecasting - 1 Hour Ahead ({pollutant}) - {name}", fontsize=14)
    plt.ylabel(f"{pollutant} (µg/m³)", fontsize=12)
    plt.xlabel("Timesteps (15-min intervals)", fontsize=12)
    plt.legend(loc="upper right", fontsize=12)
    plt.grid(True, alpha=0.3)

    textstr = f'RMSE: {rmse_i:.2f}\nMAE: {mae_i:.2f}\nR²: {r2_i:.4f}\nMAPE: {mape_i:.1f}%'
    plt.text(0.02, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    safe_name = name.replace(' ', '_').replace('/', '_')
    plot_path = os.path.join(station_plots_dir, f'forecast_{safe_name}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info(f"  Plot saved: {plot_path}")

# ---- Summary CSV ----
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('RMSE')
results_df.to_csv(os.path.join(exp_dir, 'station_results_summary.csv'), index=False)

logging.info("\n" + "=" * 80)
logging.info(f"SUMMARY TABLE FOR {pollutant} (sorted by RMSE)")
logging.info("=" * 80)
logging.info("\n" + results_df.to_string(index=False))

# ---- Overall Metrics ----
logging.info("\n" + "=" * 80)
logging.info(f"OVERALL METRICS FOR {pollutant} (across all stations)")
logging.info("=" * 80)
logging.info(f"  Mean RMSE:  {results_df['RMSE'].mean():.2f} µg/m³")
logging.info(f"  Mean MAE:   {results_df['MAE'].mean():.2f} µg/m³")
logging.info(f"  Mean R²:    {results_df['R2'].mean():.4f}")
logging.info(f"  Mean MAPE:  {results_df['MAPE (%)'].mean():.2f}%")

# ---- Weights Summary ----
weights_info = {
    'ts2vec_encoder': ts2vec_weights_path,
    'forecast_head_best': forecast_head_best_path,
    'forecast_head_current': forecast_head_current_path,
    'best_val_loss': float(best_val_loss),
    'embeddings': embeddings_path
}
with open(os.path.join(exp_dir, 'weights_info.json'), 'w') as f:
    json.dump(weights_info, f, indent=2)

logging.info("\n" + "=" * 80)
logging.info("SAVED WEIGHTS")
logging.info("=" * 80)
logging.info(f"  ts2vec_weights.pth         - TS2Vec Encoder weights in {exp_dir}")
logging.info(f"  forecast_head_best.pth     - Best LSTM+MLP weights in {exp_dir}")
logging.info(f"  forecast_head_current.pth  - Latest LSTM+MLP weights in {exp_dir}")
logging.info(f"\nResults saved to {exp_dir}/station_results_summary.csv")
logging.info(f"Individual plots saved to {station_plots_dir}/ directory")
logging.info("\n=== EXECUTION COMPLETE ===")
