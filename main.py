# %%
import logging
import datetime
import sys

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

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

file_name = "Raw_data_15Min_2023_site_103_CRRI_Mathura_Road_Delhi_IMD_15Min.csv"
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

# Save un-normalized PM2.5 targets for downstream evaluation
np.save('Target_PM25_Raw.npy', df['PM2.5'].values)

# Create and save TS2Vec Input Array (Batch_size, Seq_Len, Features)
features = ['PM2.5_norm'] + time_features
data = df[features].values
data = np.expand_dims(data, axis=0) # Shape becomes (1, 35040, 5)
np.save('Processed_TS2Vec_Input.npy', data)

logging.info(f"Data processed successfully. TS2Vec Input Shape: {data.shape}")

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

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

        # 10 blocks with dilation 1, 2, 4, 8, 16...
        self.dilated_blocks = nn.ModuleList([
            DilatedConvBlock(hidden_dims, 2**i) for i in range(depth)
        ])
        self.output_projection = nn.Linear(hidden_dims, output_dims)

    def forward(self, x, mask=None):
        # x shape: (Batch, Sequence_Length, Features)
        x = self.input_projection(x)

        # Apply binomial timestamp masking
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0)

        x = x.transpose(1, 2) # Switch to (Batch, Channels, Seq_Len) for Conv1d

        for block in self.dilated_blocks:
            x = block(x)

        x = x.transpose(1, 2) # Back to (Batch, Seq_Len, Channels)
        return self.output_projection(x)

logging.info("TS2Vec Encoder Architecture Defined.")

# %%
import torch
import torch.nn.functional as F
import math

def instance_contrastive_loss(z1, z2):
    B, T, D = z1.size()
    z = torch.cat([z1, z2], dim=0) # (2B, T, D)
    z = z.transpose(0, 1)          # (T, 2B, D)
    sim = torch.matmul(z, z.transpose(1, 2)) / math.sqrt(D) # (T, 2B, 2B)

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    target = torch.arange(B, device=z1.device)
    # Shape: (1, B, 1) expanded to (T, B, 1)
    loss = (logits[:, :B, B-1:] + logits[:, B:, :B]).gather(2, target.unsqueeze(0).unsqueeze(2).expand(T, B, 1)).squeeze(2)
    return loss.mean()

def temporal_contrastive_loss(z1, z2):
    B, T, D = z1.size()
    z = torch.cat([z1, z2], dim=1) # (B, 2T, D)
    sim = torch.matmul(z, z.transpose(1, 2)) / math.sqrt(D) # (B, 2T, 2T)

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    target = torch.arange(T, device=z1.device)
    # THE FIX: Changed to unsqueeze(2) so shape is (1, T, 1) expanding to (B, T, 1)
    loss = (logits[:, :T, T-1:] + logits[:, T:, :T]).gather(2, target.unsqueeze(0).unsqueeze(2).expand(B, T, 1)).squeeze(2)
    return loss.mean()

def hierarchical_contrastive_loss(z1, z2, alpha=0.5):
    loss = torch.tensor(0., device=z1.device)
    # Recursively apply max pooling and compute loss at different semantic scales
    while z1.size(1) > 1:
        loss += alpha * instance_contrastive_loss(z1, z2) + (1 - alpha) * temporal_contrastive_loss(z1, z2)
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    # Final instance loss at the global sequence level
    loss += instance_contrastive_loss(z1, z2)
    return loss

logging.info("Hierarchical Contrastive Loss Defined (Bug Fixed!).")

def hierarchical_contrastive_loss(z1, z2, alpha=0.5):
    loss = torch.tensor(0., device=z1.device)
    # Recursively apply max pooling and compute loss at different semantic scales
    while z1.size(1) > 1:
        loss += alpha * instance_contrastive_loss(z1, z2) + (1 - alpha) * temporal_contrastive_loss(z1, z2)
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    # Final instance loss at the global sequence level
    loss += instance_contrastive_loss(z1, z2)
    return loss

logging.info("Hierarchical Contrastive Loss Defined.")

# %%
from torch.utils.data import DataLoader, Dataset

class TS2VecDataset(Dataset):
    def __init__(self, data, crop_length=200):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.crop_length = crop_length
        self.total_len = data.shape[1]

    def __len__(self):
        # Generate all possible crops
        return self.total_len - self.crop_length

    def __getitem__(self, idx):
        # Random cropping for data augmentation
        start = np.random.randint(0, self.total_len - self.crop_length)
        end = start + self.crop_length
        return self.data[0, start:end, :]

def train_ts2vec_from_scratch():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Training on: {device}")

    # 1. Load Data
    try:
        raw_data = np.load('Processed_TS2Vec_Input.npy')
    except FileNotFoundError:
        logging.info("Please ensure 'Processed_TS2Vec_Input.npy' is in the current directory.")
        return

    dataset = TS2VecDataset(raw_data, crop_length=200)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # 2. Initialize Model & Optimizer
    model = TS2VecEncoder(input_dims=5, hidden_dims=64, output_dims=320).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # 3. Training Loop
    epochs = 100
    model.train()

    logging.info("Starting Training...")
    for epoch in range(epochs):
        epoch_loss = 0
        for batch in dataloader:
            batch = batch.to(device) # Shape: (Batch, Crop_Len, Features)
            optimizer.zero_grad()

            # Generate two binomial masks for the two augmented views
            mask1 = (torch.rand(batch.shape[:2], device=device) < 0.5)
            mask2 = (torch.rand(batch.shape[:2], device=device) < 0.5)

            # Forward pass: get representations for both views
            z1 = model(batch, mask=mask1)
            z2 = model(batch, mask=mask2)

            # Compute loss and update
            loss = hierarchical_contrastive_loss(z1, z2)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            logging.info(f"Epoch [{epoch+1}/{epochs}] | Loss: {epoch_loss/len(dataloader):.4f}")

    # 4. Inference: Extract Full Embeddings
    logging.info("Extracting final embeddings...")
    model.eval()
    with torch.no_grad():
        full_tensor = torch.tensor(raw_data, dtype=torch.float32).to(device)
        # To prevent Out-Of-Memory, we process the 35,040 steps in chunks if necessary,
        # but modern GPUs can usually handle this forward pass in one go.
        embeddings = model(full_tensor)
        embeddings = embeddings.cpu().numpy().squeeze(0)

    np.save('TS2Vec_Embeddings_Custom.npy', embeddings)
    logging.info(f"Success! Custom Embeddings Saved. Shape: {embeddings.shape}")

train_ts2vec_from_scratch()

# %%
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

logging.info("Loading embeddings and raw targets...")
# 1. Load your custom embeddings
embeddings = np.load('TS2Vec_Embeddings_Custom.npy') # Shape: (35040, 320)

# 2. Load the raw dataset to get the un-normalized target values
df = pd.read_csv('Raw_data_15Min_2023_site_103_CRRI_Mathura_Road_Delhi_IMD_15Min.csv')
df['PM2.5'] = df['PM2.5 (µg/m³)'].interpolate(method='linear').bfill().ffill()
targets = df['PM2.5'].values

# 3. Define the forecasting task
horizon = 4 # 4 intervals of 15 mins = 1 Hour Ahead Forecast

# X represents the temporal context at time `t`
X = embeddings[:-horizon]
# y represents the actual PM2.5 concentration at time `t + 1 hour`
y = targets[horizon:]

logging.info(f"Dataset mapped. X shape: {X.shape}, y shape: {y.shape}")

# 4. Train-Test Split (Strictly chronological to prevent future data leakage)
split_idx = int(len(X) * 0.8) # 80% Train, 20% Test
X_train, X_test = X[0:split_idx], X[split_idx:]
y_train, y_test = y[0:split_idx], y[split_idx:]

# 5. Train the Ridge Regression Model
logging.info("Training the forecasting head...")
regressor = Ridge(alpha=1.0)
regressor.fit(X_train, y_train)

# 6. Evaluate Accuracy
predictions = regressor.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mae = mean_absolute_error(y_test, predictions)

logging.info(f"\n--- Forecasting Results (1 Hour Ahead) ---")
logging.info(f"RMSE: {rmse:.2f} µg/m³")
logging.info(f"MAE:  {mae:.2f} µg/m³")

# 7. Visualize the results (Plotting a 5-day slice of the test set)
plt.figure(figsize=(16, 6))
# 480 timesteps = 5 days (4 * 24 * 5)
plt.plot(y_test[1000:1480], label="Actual PM2.5 Concentration", color='#2c3e50', linewidth=2)
plt.plot(predictions[1000:1480], label="TS2Vec Forecast", color='#e74c3c', linewidth=2, linestyle='--')
plt.title("TS2Vec Representation Forecasting - 1 Hour Ahead (5-Day Window)", fontsize=14)
plt.ylabel("PM2.5 (µg/m³)", fontsize=12)
plt.xlabel("Timesteps (15-min intervals)", fontsize=12)
plt.legend(loc="upper right", fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig('forecast_plot.png')
logging.info("Plot saved to forecast_plot.png")


