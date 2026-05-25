import os

def rewrite_main():
    content = """# %%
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
from torch.utils.data import DataLoader, Dataset
import math
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# Setup logging
log_filename = f"execution_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(sys.stdout)
    ]
)

logging.info("Starting Data Processing for ALL stations...")
csv_files = glob.glob('*.csv')
logging.info(f"Found {len(csv_files)} CSV files.")

if len(csv_files) == 0:
    logging.error("No CSV files found in the current directory!")
    sys.exit(1)

all_data = []
all_targets = []

for file_name in csv_files:
    try:
        df = pd.read_csv(file_name)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])

        # Interpolate missing PM2.5 values
        df['PM2.5'] = df['PM2.5 (µg/m³)'].interpolate(method='linear').bfill().ffill()

        # Extract Temporal Features
        df['hour'] = df['Timestamp'].dt.hour
        df['day_of_week'] = df['Timestamp'].dt.dayofweek
        df['day_of_month'] = df['Timestamp'].dt.day
        df['month'] = df['Timestamp'].dt.month

        # Normalize
        scaler_pm25 = StandardScaler()
        df['PM2.5_norm'] = scaler_pm25.fit_transform(df[['PM2.5']])

        scaler_time = StandardScaler()
        time_features = ['hour', 'day_of_week', 'day_of_month', 'month']
        df[time_features] = scaler_time.fit_transform(df[time_features])

        features = ['PM2.5_norm'] + time_features
        data = df[features].values
        
        all_data.append(data)
        all_targets.append(df['PM2.5'].values)
    except Exception as e:
        logging.error(f"Error processing file {file_name}: {e}")

data = np.array(all_data) # Shape: (Num_Stations, Seq_Len, Features)
targets = np.array(all_targets)

np.save('Target_PM25_Raw.npy', targets)
np.save('Processed_TS2Vec_Input.npy', data)

logging.info(f"Data processed successfully. TS2Vec Input Shape: {data.shape}")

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
        # Return all possible crops across all stations
        return self.num_stations * self.crops_per_station

    def __getitem__(self, idx):
        station_idx = idx // self.crops_per_station
        time_idx = idx % self.crops_per_station
        return self.data[station_idx, time_idx:time_idx + self.crop_length, :]

def train_ts2vec_from_scratch():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Training on: {device}")

    try:
        raw_data = np.load('Processed_TS2Vec_Input.npy')
    except FileNotFoundError:
        logging.error("Please ensure 'Processed_TS2Vec_Input.npy' is in the current directory.")
        return

    dataset = TS2VecDataset(raw_data, crop_length=200)
    # Increased batch size since dataset is huge
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = TS2VecEncoder(input_dims=5, hidden_dims=64, output_dims=320).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # With all stations data, 1 epoch is massive. We'll run 10 epochs.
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
            optimizer.step()

            epoch_loss += loss.item()
            
            if (i + 1) % 500 == 0:
                logging.info(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(dataloader)}] | Loss: {loss.item():.4f}")

        logging.info(f"Epoch [{epoch+1}/{epochs}] Completed | Average Loss: {epoch_loss/len(dataloader):.4f}")

    logging.info("Extracting final embeddings...")
    model.eval()
    
    # Process embeddings station by station to avoid OOM
    all_embeddings = []
    with torch.no_grad():
        for station_idx in range(raw_data.shape[0]):
            station_tensor = torch.tensor(raw_data[station_idx:station_idx+1], dtype=torch.float32).to(device)
            emb = model(station_tensor)
            all_embeddings.append(emb.cpu().numpy().squeeze(0))
            
    embeddings = np.array(all_embeddings)

    np.save('TS2Vec_Embeddings_Custom.npy', embeddings)
    logging.info(f"Success! Custom Embeddings Saved. Shape: {embeddings.shape}")

train_ts2vec_from_scratch()

# %%
logging.info("Loading embeddings and raw targets...")
embeddings = np.load('TS2Vec_Embeddings_Custom.npy') # (Num_Stations, Seq_Len, 320)
targets = np.load('Target_PM25_Raw.npy') # (Num_Stations, Seq_Len)

horizon = 4 # 1 Hour Ahead Forecast

# For forecasting, we extract input-output pairs
X = embeddings[:, :-horizon, :]
y = targets[:, horizon:]

logging.info(f"Dataset mapped. X shape: {X.shape}, y shape: {y.shape}")

split_idx = int(X.shape[1] * 0.8)

# Flatten across stations for Ridge Regression
X_train = X[:, :split_idx, :].reshape(-1, 320)
y_train = y[:, :split_idx].flatten()

X_test = X[:, split_idx:, :].reshape(-1, 320)
y_test = y[:, split_idx:].flatten()

logging.info("Training the forecasting head...")
regressor = Ridge(alpha=1.0)
regressor.fit(X_train, y_train)

predictions = regressor.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mae = mean_absolute_error(y_test, predictions)

logging.info("\\n--- Forecasting Results (1 Hour Ahead) ---")
logging.info(f"RMSE: {rmse:.2f} µg/m³")
logging.info(f"MAE:  {mae:.2f} µg/m³")

plt.figure(figsize=(16, 6))
# Plotting a 5-day slice of the test set for the FIRST station
plt.plot(y_test[1000:1480], label="Actual PM2.5 Concentration", color='#2c3e50', linewidth=2)
plt.plot(predictions[1000:1480], label="TS2Vec Forecast", color='#e74c3c', linewidth=2, linestyle='--')
plt.title("TS2Vec Representation Forecasting - 1 Hour Ahead (5-Day Window) - First Station", fontsize=14)
plt.ylabel("PM2.5 (µg/m³)", fontsize=12)
plt.xlabel("Timesteps (15-min intervals)", fontsize=12)
plt.legend(loc="upper right", fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig('forecast_plot.png')
logging.info("Plot saved to forecast_plot.png")
"""
    with open('main_all_stations.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Created main_all_stations.py")

if __name__ == "__main__":
    rewrite_main()
