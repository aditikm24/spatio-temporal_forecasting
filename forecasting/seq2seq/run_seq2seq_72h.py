import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
import os

# Set global seeds for perfect reproducibility
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
np.random.seed(42)
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Adjust path to import from parent dirs
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from data_processing import load_and_process_stations
from forecasting.seq2seq.datasets import Seq2SeqEncoderDataset, Seq2SeqGraphForecastDataset
from forecasting.seq2seq.encoder import Seq2SeqSupervisedProjection, seq2seq_supervised_loss
from forecasting.seq2seq.graph_forecast import Seq2SeqFrozenGraphModel
from models.model_5.encoder import LSTMEncoder

def train_phase1_encoder(data, targets, window_size=200, seq_len=24, epochs=40, batch_size=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("--- Phase 1: Training Seq2Seq Supervised LSTM Encoder ---")
    
    dataset = Seq2SeqEncoderDataset(data, targets, crop_length=window_size, seq_len=seq_len)
    # Train/Val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    base_encoder = LSTMEncoder(input_dims=data.shape[2], hidden_dims=64, output_dims=320)
    model = Seq2SeqSupervisedProjection(base_encoder, seq_len=seq_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(x)
            loss = seq2seq_supervised_loss(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {total_loss/len(train_loader):.4f}")
        
    os.makedirs('forecasting/seq2seq', exist_ok=True)
    torch.save(model.encoder.state_dict(), 'forecasting/seq2seq/seq2seq_encoder.pth')
    print("Saved Phase 1 Encoder weights to forecasting/seq2seq/seq2seq_encoder.pth")
    return model.encoder

def extract_embeddings(data, encoder, window_size=200):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder.eval()
    all_emb = []
    print("Extracting frozen embeddings...")
    with torch.no_grad():
        for s in range(data.shape[0]):
            t = torch.tensor(data[s:s+1], dtype=torch.float32).to(device)
            emb = encoder(t)
            all_emb.append(emb.cpu().numpy().squeeze(0))
    return np.array(all_emb)

def train_phase2_graph(embeddings, targets, window_size=16, seq_len=24, epochs=60, batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("--- Phase 2: Training Seq2Seq Spatio-Temporal Graph ---")
    
    dataset = Seq2SeqGraphForecastDataset(embeddings, targets, window_size=window_size, seq_len=seq_len)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    model = Seq2SeqFrozenGraphModel(num_stations=embeddings.shape[0], seq_len=seq_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Eval
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x)
                val_loss += criterion(preds, y).item()
                
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {total_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        
    torch.save(model.state_dict(), 'forecasting/seq2seq/seq2seq_graph_model_72h.pth')
    print("Saved Phase 2 Graph weights to forecasting/seq2seq/seq2seq_graph_model_72h.pth")
    return model, val_loader

def evaluate_and_plot(model, val_loader, seq_len=24):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y, _ in val_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            
    all_preds = np.concatenate(all_preds, axis=0) # (Samples, Stations, seq_len)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Calculate metrics per horizon step
    rmses, maes, r2s, mapes = [], [], [], []
    for step in range(seq_len):
        p = all_preds[:, :, step].flatten()
        t = all_targets[:, :, step].flatten()
        
        mse = np.mean((p - t)**2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(p - t))
        
        ss_res = np.sum((t - p)**2)
        ss_tot = np.sum((t - np.mean(t))**2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        non_zero = t != 0
        if np.sum(non_zero) > 0:
            mape = np.mean(np.abs((t[non_zero] - p[non_zero]) / t[non_zero])) * 100
        else:
            mape = 0.0
            
        rmses.append(rmse)
        maes.append(mae)
        r2s.append(r2)
        mapes.append(mape)
        
    print(f"Overall Seq2Seq Mean RMSE across 72 hours: {np.mean(rmses):.4f}")
    print(f"Overall Seq2Seq Mean MAE across 72 hours: {np.mean(maes):.4f}")
    print(f"Overall Seq2Seq Mean R2 across 72 hours: {np.mean(r2s):.4f}")
    print(f"Overall Seq2Seq Mean MAPE across 72 hours: {np.mean(mapes):.4f}%")
    
    os.makedirs('forecasting/seq2seq', exist_ok=True)
    with open('forecasting/seq2seq/seq2seq_results_72h.txt', 'w') as f:
        f.write("Horizon_Step,RMSE,MAE,R2,MAPE\n")
        for step in range(seq_len):
            f.write(f"{step+1},{rmses[step]:.4f},{maes[step]:.4f},{r2s[step]:.4f},{mapes[step]:.4f}\n")
    
    hours = np.arange(1, seq_len + 1) * 0.25 # 15 min intervals
    plt.figure(figsize=(10, 6))
    plt.plot(hours, rmses, marker='o', linewidth=2, color='#2ecc71', label='Seq2Seq RMSE')
    plt.title('Seq2Seq Continuous 72-Hour Forecasting Accuracy', fontsize=14)
    plt.xlabel('Forecast Horizon (Hours Ahead)', fontsize=12)
    plt.ylabel('RMSE (µg/m³)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    os.makedirs('forecasting/seq2seq', exist_ok=True)
    plt.savefig('forecasting/seq2seq/seq2seq_forecast_degradation_72h.png', dpi=300, bbox_inches='tight')
    print("Saved plot to forecasting/seq2seq/seq2seq_forecast_degradation_72h.png")

if __name__ == "__main__":
    # Load data
    os.makedirs('experiments/PM2.5/model-6', exist_ok=True)
    data, targets, station_names = load_and_process_stations(
        pollutant='PM2.5',
        exp_dir='experiments/PM2.5/model-6',
        data_dir='data'
    )
    
    emb_path = 'experiments/PM2.5/model-6/TS2Vec_Embeddings.npy'
    if os.path.exists(emb_path):
        print(f"Loading existing high-quality embeddings from {emb_path}")
        embeddings = np.load(emb_path)
    else:
        # Run Phase 1
        encoder = train_phase1_encoder(data, targets, window_size=200, seq_len=288, epochs=30)
        
        # Extract Embeddings
        embeddings = extract_embeddings(data, encoder, window_size=200)
    
    # Run Phase 2
    model, val_loader = train_phase2_graph(embeddings, targets, window_size=16, seq_len=288, epochs=150)
    
    # Evaluate
    evaluate_and_plot(model, val_loader, seq_len=288)
