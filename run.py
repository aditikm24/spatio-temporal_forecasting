#!/usr/bin/env python3
"""
Delhi CAAQMS Pollutant Forecasting Pipeline
============================================
Usage:
    python run.py --pollutant PM2.5 --model model-1
    python run.py --pollutant PM10  --model model-1
    python run.py --pollutant PM2.5 --model model-2   # (future models)

Directory layout produced:
    experiments/<pollutant>/<model>/
        ├── Processed_TS2Vec_Input.npy
        ├── Target_Raw.npy
        ├── Station_Names.npy
        ├── TS2Vec_Embeddings.npy
        ├── ts2vec_weights.pth
        ├── forecast_head_best.pth
        ├── forecast_head_current.pth
        ├── station_results_summary.csv
        ├── weights_info.json
        ├── station_plots/
        └── execution_*.log
"""

import argparse
import datetime
import json
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Local imports ────────────────────────────────────────────────────────────
from data_processing import load_and_process_stations
from models import get_model_components


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="Train and evaluate a TS2Vec + LSTM forecasting pipeline."
    )
    p.add_argument('--pollutant', type=str, default='PM2.5',
                   help='Target pollutant (e.g. PM2.5, PM10)')
    p.add_argument('--model', type=str, default='model-1',
                   help='Model identifier (e.g. model-1, model-2)')

    # Hyper-parameters (sensible defaults matching model-1)
    p.add_argument('--ts2vec-epochs', type=int, default=10,
                   help='Number of TS2Vec pre-training epochs')
    p.add_argument('--forecast-epochs', type=int, default=50,
                   help='Max epochs for forecasting head')
    p.add_argument('--batch-size', type=int, default=256,
                   help='Batch size for TS2Vec training')
    p.add_argument('--forecast-batch-size', type=int, default=512,
                   help='Batch size for forecasting head')
    p.add_argument('--e2e-epochs', type=int, default=50,
                   help='End-to-End training epochs')
    p.add_argument('--e2e-batch-size', type=int, default=32,
                   help='Batch size for End-to-End models')
    p.add_argument('--lr', type=float, default=0.001,
                   help='Learning rate')
    p.add_argument('--early-stop-patience', type=int, default=10,
                   help='Early stopping patience for forecasting head')
    p.add_argument('--horizon', type=int, default=4,
                   help='Forecast horizon in timesteps (4 = 1 hour for 15-min data)')
    p.add_argument('--window-size', type=int, default=16,
                   help='Context window size in timesteps')
    p.add_argument('--data-dir', type=str, default='data',
                   help='Directory containing raw CSV station files')
    p.add_argument('--evaluate-only', action='store_true',
                   help='Skip training and just evaluate to generate metrics and plots')
    p.add_argument('--test-year', type=str, default=None,
                   help='Year for out-of-sample testing (e.g. 2022)')

    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 1 — TS2Vec Self-Supervised Pre-Training
# ═══════════════════════════════════════════════════════════════════════════════
def train_ts2vec(raw_data, args, paths, model_mod):
    """Train the TS2Vec encoder and extract embeddings."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Training on: {device}")

    dataset = model_mod.TS2VecDataset(raw_data, crop_length=200)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = model_mod.Encoder(input_dims=5, hidden_dims=64, output_dims=320)
    if torch.cuda.device_count() > 1:
        logging.info(f"Using {torch.cuda.device_count()} GPUs via DataParallel!")
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    logging.info("Starting Training...")
    for epoch in range(args.ts2vec_epochs):
        epoch_loss = 0
        for i, batch in enumerate(dataloader):
            batch = batch.to(device)
            optimizer.zero_grad()

            mask1 = (torch.rand(batch.shape[:2], device=device) < 0.5)
            mask2 = (torch.rand(batch.shape[:2], device=device) < 0.5)

            z1 = model(batch, mask=mask1)
            z2 = model(batch, mask=mask2)

            loss = model_mod.encoder_loss(z1, z2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            if (i + 1) % 500 == 0:
                logging.info(
                    f"Epoch [{epoch+1}/{args.ts2vec_epochs}], "
                    f"Step [{i+1}/{len(dataloader)}] | Loss: {loss.item():.4f}"
                )

        avg = epoch_loss / len(dataloader)
        logging.info(f"Epoch [{epoch+1}/{args.ts2vec_epochs}] Completed | Avg Loss: {avg:.4f}")

    # Save weights
    logging.info("Saving TS2Vec weights...")
    sd = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(sd, paths['ts2vec_weights'])

    # Extract embeddings
    logging.info("Extracting final embeddings...")
    model.eval()
    all_emb = []
    with torch.no_grad():
        for s in range(raw_data.shape[0]):
            t = torch.tensor(raw_data[s:s+1], dtype=torch.float32).to(device)
            emb = model(t)
            all_emb.append(emb.cpu().numpy().squeeze(0))
    embeddings = np.array(all_emb)

    np.save(paths['embeddings'], embeddings)
    logging.info(f"Embeddings saved. Shape: {embeddings.shape}")
    return embeddings


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 1c — Multi-Task TS2Vec Training (Model-9: Contrastive + Supervised)
# ═══════════════════════════════════════════════════════════════════════════════
def train_multitask_ts2vec(raw_data, targets, args, paths, model_mod):
    """Train the Target-Aware TS2Vec encoder with multi-task loss.

    Combines hierarchical_contrastive_loss with supervised MSE loss during
    Phase 1 pre-training. This forces TS2Vec embeddings to be both deeply
    contextualized AND target-aligned, without breaking the receptive field.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"[Multi-Task] Target-Aware TS2Vec Training on: {device}")

    dataset = model_mod.TS2VecDataset(raw_data, targets=targets, crop_length=200, horizon=args.horizon)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = model_mod.Encoder(input_dims=5, hidden_dims=64, output_dims=320)
    if torch.cuda.device_count() > 1:
        logging.info(f"Using {torch.cuda.device_count()} GPUs via DataParallel!")
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    logging.info("Starting Multi-Task TS2Vec Training (Contrastive + Supervised)...")
    for epoch in range(args.ts2vec_epochs):
        epoch_loss = 0
        for i, (batch, target_vals) in enumerate(dataloader):
            batch, target_vals = batch.to(device), target_vals.to(device)
            optimizer.zero_grad()

            # Contrastive branch: random masking (standard TS2Vec)
            mask1 = (torch.rand(batch.shape[:2], device=device) < 0.5)
            mask2 = (torch.rand(batch.shape[:2], device=device) < 0.5)

            core = model.module if isinstance(model, nn.DataParallel) else model
            z1 = core(batch, mask=mask1)
            z2 = core(batch, mask=mask2)

            # Supervised branch: unmasked forward with target prediction
            _, pred = core.forward_with_target(batch)

            # Combined multi-task loss
            loss = model_mod.encoder_loss(z1, z2, pred, target_vals, lam=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            if (i + 1) % 500 == 0:
                logging.info(
                    f"Epoch [{epoch+1}/{args.ts2vec_epochs}], "
                    f"Step [{i+1}/{len(dataloader)}] | Loss: {loss.item():.4f}"
                )

        avg = epoch_loss / len(dataloader)
        logging.info(f"Epoch [{epoch+1}/{args.ts2vec_epochs}] Completed | Avg Loss: {avg:.4f}")

    # Save encoder weights (discard the target_head)
    logging.info("Saving Target-Aware TS2Vec weights (target head discarded)...")
    if isinstance(model, nn.DataParallel):
        full_sd = model.module.state_dict()
    else:
        full_sd = model.state_dict()
    # Remove target_head keys so we only save the encoder
    encoder_sd = {k: v for k, v in full_sd.items() if not k.startswith('target_head')}
    torch.save(encoder_sd, paths['ts2vec_weights'])

    # Extract embeddings using just the encoder (no target head)
    logging.info("Extracting final target-aware embeddings...")
    model.eval()
    all_emb = []
    with torch.no_grad():
        core = model.module if isinstance(model, nn.DataParallel) else model
        for s in range(raw_data.shape[0]):
            t = torch.tensor(raw_data[s:s+1], dtype=torch.float32).to(device)
            emb = core(t)
            all_emb.append(emb.cpu().numpy().squeeze(0))
    embeddings = np.array(all_emb)

    np.save(paths['embeddings'], embeddings)
    logging.info(f"Target-Aware Embeddings saved. Shape: {embeddings.shape}")
    return embeddings


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 1b — Supervised LSTM Encoder Training (Ablation: Model-5, Model-6)
# ═══════════════════════════════════════════════════════════════════════════════
def train_supervised_encoder(raw_data, targets, args, paths, model_mod):
    """Train the LSTM encoder supervisedly and extract embeddings.

    This is the ablation alternative to train_ts2vec(). Instead of contrastive
    loss, the encoder is trained with MSE loss on pollutant forecasting.
    After training, the projection head is discarded and only the encoder
    embeddings are kept.
    """
    from models.model_5.encoder import SupervisedProjection

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"[Ablation] Supervised LSTM Encoder Training on: {device}")

    dataset = model_mod.TS2VecDataset(raw_data, targets=targets, crop_length=200, horizon=args.horizon)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    encoder = model_mod.Encoder(input_dims=raw_data.shape[2], hidden_dims=64, output_dims=320)
    model = SupervisedProjection(encoder)
    if torch.cuda.device_count() > 1:
        logging.info(f"Using {torch.cuda.device_count()} GPUs via DataParallel!")
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    model.train()
    logging.info("Starting Supervised Encoder Training...")
    for epoch in range(args.ts2vec_epochs):
        epoch_loss = 0
        for i, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            if (i + 1) % 500 == 0:
                logging.info(
                    f"Epoch [{epoch+1}/{args.ts2vec_epochs}], "
                    f"Step [{i+1}/{len(dataloader)}] | Loss: {loss.item():.4f}"
                )

        avg = epoch_loss / len(dataloader)
        logging.info(f"Epoch [{epoch+1}/{args.ts2vec_epochs}] Completed | Avg Loss: {avg:.4f}")

    # Save encoder weights (discard the projection head)
    logging.info("Saving LSTM encoder weights (projection head discarded)...")
    if isinstance(model, nn.DataParallel):
        encoder_sd = model.module.encoder.state_dict()
    else:
        encoder_sd = model.encoder.state_dict()
    torch.save(encoder_sd, paths['ts2vec_weights'])

    # Extract embeddings using just the encoder
    logging.info("Extracting final LSTM embeddings...")
    encoder_only = model_mod.Encoder(input_dims=raw_data.shape[2], hidden_dims=64, output_dims=320).to(device)
    encoder_only.load_state_dict(encoder_sd)
    encoder_only.eval()

    all_emb = []
    with torch.no_grad():
        for s in range(raw_data.shape[0]):
            t = torch.tensor(raw_data[s:s+1], dtype=torch.float32).to(device)
            emb = encoder_only(t)
            all_emb.append(emb.cpu().numpy().squeeze(0))
    embeddings = np.array(all_emb)

    np.save(paths['embeddings'], embeddings)
    logging.info(f"LSTM Embeddings saved. Shape: {embeddings.shape}")
    return embeddings


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 2 — Supervised Forecasting Head
# ═══════════════════════════════════════════════════════════════════════════════
def train_forecast_head(embeddings, targets, args, paths, model_mod):
    """Train the LSTM+MLP forecasting head."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    emb_dim = embeddings.shape[2]

    is_frozen_graph = getattr(model_mod, 'IS_FROZEN_GRAPH', False)
    if is_frozen_graph:
        full_dataset = model_mod.GraphForecastDataset(embeddings, targets, window_size=args.window_size, horizon=args.horizon)
    else:
        full_dataset = model_mod.ForecastDataset(embeddings, targets, args.window_size, args.horizon)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    logging.info(f"Train samples: {len(train_ds):,}  |  Val samples: {len(val_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=args.forecast_batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.forecast_batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    if is_frozen_graph:
        model = model_mod.FrozenGraphModel(
            num_stations=embeddings.shape[0], embed_dims=emb_dim, hidden_dims=64,
            lstm_hidden=128, lstm_layers=2, dropout=0.2
        )
    else:
        model = model_mod.ForecastingHead(input_dim=emb_dim, lstm_hidden=128, lstm_layers=2, dropout=0.2)
    if torch.cuda.device_count() > 1:
        logging.info(f"Using {torch.cuda.device_count()} GPUs for forecasting head!")
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3,
    )
    criterion = nn.MSELoss()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Forecasting Head — trainable parameters: {total_params:,}")

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(args.forecast_epochs):
        # --- Train ---
        model.train()
        train_loss = 0
        for i, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            if (i + 1) % 200 == 0:
                logging.info(f"  Epoch [{epoch+1}/{args.forecast_epochs}], "
                             f"Step [{i+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")

        avg_train = train_loss / len(train_loader)

        # --- Validate ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                loss = criterion(model(x), y)
                val_loss += loss.item()

        avg_val = val_loss / len(val_loader)
        scheduler.step(avg_val)
        lr = optimizer.param_groups[0]['lr']
        logging.info(f"Epoch [{epoch+1}/{args.forecast_epochs}] | "
                     f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | LR: {lr:.6f}")

        sd = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save(sd, paths['forecast_current'])

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(sd, paths['forecast_best'])
            logging.info(f"  >> New best model! Val Loss: {avg_val:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop_patience:
                logging.info(f"Early stopping at epoch {epoch+1}.")
                break

    logging.info(f"Forecasting training complete. Best Val Loss: {best_val_loss:.4f}")
    return best_val_loss, val_loader


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 3 — Per-Station Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_stations(embeddings, targets, station_names, args, paths, val_loader, model_mod):
    """Evaluate and plot per-station forecasting results."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    emb_dim = embeddings.shape[2]
    num_stations = embeddings.shape[0]

    is_frozen_graph = getattr(model_mod, 'IS_FROZEN_GRAPH', False)
    if is_frozen_graph:
        eval_model = model_mod.FrozenGraphModel(
            num_stations=num_stations, embed_dims=emb_dim, hidden_dims=64,
            lstm_hidden=128, lstm_layers=2, dropout=0.0
        ).to(device)
    else:
        eval_model = model_mod.ForecastingHead(input_dim=emb_dim, lstm_hidden=128,
                                               lstm_layers=2, dropout=0.0).to(device)

    eval_model.load_state_dict(torch.load(paths['forecast_best'], map_location=device))
    eval_model.eval()

    os.makedirs(paths['station_plots'], exist_ok=True)

    # Collect per-station predictions from validation set
    station_preds = {i: [] for i in range(num_stations)}
    station_trues = {i: [] for i in range(num_stations)}

    is_graph = getattr(model_mod, 'IS_GRAPH_MODEL', False)

    with torch.no_grad():
        for x, y, s_idx in val_loader:
            preds = eval_model(x.to(device)).cpu().numpy()
            y = y.numpy()
            
            if is_graph:
                for b in range(preds.shape[0]):
                    for s in range(num_stations):
                        station_preds[s].append(preds[b, s])
                        station_trues[s].append(y[b, s])
            else:
                s_idx = s_idx.numpy()
                for p, t, s in zip(preds, y, s_idx):
                    station_preds[s].append(p)
                    station_trues[s].append(t)

    results = []
    for i in range(num_stations):
        name = station_names[i]
        pred_arr = np.array(station_preds[i])
        true_arr = np.array(station_trues[i])

        if len(true_arr) == 0:
            logging.warning(f"No validation data for {name}!")
            continue

        rmse = np.sqrt(mean_squared_error(true_arr, pred_arr))
        mae = mean_absolute_error(true_arr, pred_arr)
        r2 = r2_score(true_arr, pred_arr)
        mape = _compute_mape(true_arr, pred_arr)

        results.append({
            'Station': name, 'RMSE': round(rmse, 2), 'MAE': round(mae, 2),
            'R2': round(r2, 4), 'MAPE (%)': round(mape, 2),
        })
        logging.info(f"\n--- {name} ---  RMSE: {rmse:.2f}  MAE: {mae:.2f}  "
                     f"R²: {r2:.4f}  MAPE: {mape:.2f}%")

        # ── Chronological Plotting ──
        valid_len = targets.shape[1] - args.window_size - args.horizon + 1
        plot_len = min(480, valid_len)
        start_idx = valid_len - plot_len
        
        plot_xs = []
        plot_ys = []
        for j in range(start_idx, valid_len):
            if is_graph or is_frozen_graph:
                plot_xs.append(embeddings[:, j:j + args.window_size, :])
            else:
                plot_xs.append(embeddings[i, j:j + args.window_size, :])
            plot_ys.append(targets[i, j + args.window_size - 1 + args.horizon])
            
        xt = torch.tensor(np.array(plot_xs), dtype=torch.float32).to(device)
        p_preds_list = []
        with torch.no_grad():
            chunk_size = 64
            for c_start in range(0, xt.shape[0], chunk_size):
                chunk = xt[c_start:c_start + chunk_size]
                chunk_preds = eval_model(chunk).cpu().numpy()
                p_preds_list.append(chunk_preds)
        p_preds = np.concatenate(p_preds_list, axis=0)
            
        if is_graph or is_frozen_graph:
            # p_preds: (plot_len, Num_Stations)
            p_preds = p_preds[:, i]
        else:
            # p_preds: (plot_len, 1) or (plot_len,)
            p_preds = p_preds.flatten()
            
        _plot_station(np.array(plot_ys), p_preds, name, rmse, mae, r2, mape, args, paths)

    # Summary
    import pandas as pd
    df = pd.DataFrame(results).sort_values('RMSE')
    suffix = f"_test_{args.test_year}" if getattr(args, 'test_year', None) else ""
    summary_path = os.path.join(paths['exp_dir'], f'station_results_summary{suffix}.csv')
    df.to_csv(summary_path, index=False)

    logging.info("\n" + "=" * 80)
    logging.info(f"SUMMARY ({args.pollutant} / {args.model})")
    logging.info("=" * 80)
    logging.info("\n" + df.to_string(index=False))
    logging.info(f"\n  Mean RMSE: {df['RMSE'].mean():.2f}   Mean MAE: {df['MAE'].mean():.2f}   "
                 f"Mean R²: {df['R2'].mean():.4f}   Mean MAPE: {df['MAPE (%)'].mean():.2f}%")
    return df


def _compute_mape(y_true, y_pred):
    mask = np.abs(y_true) > 1.0
    if mask.sum() == 0:
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def _plot_station(true_arr, pred_arr, name, rmse, mae, r2, mape, args, paths):
    plot_len = min(480, len(true_arr))
    
    true = true_arr[-plot_len:]
    preds = pred_arr[-plot_len:]

    plt.figure(figsize=(16, 6))
    plt.plot(true, label=f"Actual {args.pollutant}", color='#2c3e50', linewidth=2)
    plt.plot(preds, label="TS2Vec + LSTM Forecast", color='#e74c3c', linewidth=2, linestyle='--')
    plt.title(f"TS2Vec + LSTM — 1 Hour Ahead ({args.pollutant}) — {name}", fontsize=14)
    plt.ylabel(f"{args.pollutant} (µg/m³)", fontsize=12)
    plt.xlabel("Timesteps (15-min intervals)", fontsize=12)
    plt.legend(loc="upper right", fontsize=12)
    plt.grid(True, alpha=0.3)
    txt = f'RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nR²: {r2:.4f}\nMAPE: {mape:.1f}%'
    plt.text(0.02, 0.95, txt, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    safe = name.replace(' ', '_').replace('/', '_')
    plt.savefig(os.path.join(paths['station_plots'], f'forecast_{safe}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()

    # ── Paths ────────────────────────────────────────────────────────────────
    exp_dir = os.path.join('experiments', args.pollutant, args.model)
    os.makedirs(exp_dir, exist_ok=True)

    file_suffix = f"_{args.test_year}" if args.test_year else ""
    paths = {
        'exp_dir':          exp_dir,
        'processed_input':  os.path.join(exp_dir, f'Processed_TS2Vec_Input{file_suffix}.npy'),
        'target_raw':       os.path.join(exp_dir, f'Target_Raw{file_suffix}.npy'),
        'station_names':    os.path.join(exp_dir, f'Station_Names{file_suffix}.npy'),
        'embeddings':       os.path.join(exp_dir, f'TS2Vec_Embeddings{file_suffix}.npy'),
        'ts2vec_weights':   os.path.join(exp_dir, 'ts2vec_weights.pth'),
        'forecast_best':    os.path.join(exp_dir, 'forecast_head_best.pth'),
        'forecast_current': os.path.join(exp_dir, 'forecast_head_current.pth'),
        'station_plots':    os.path.join(exp_dir, f'station_plots{file_suffix}'),
    }

    # ── Logging ──────────────────────────────────────────────────────────────
    log_file = os.path.join(exp_dir,
                            f"execution_{datetime.datetime.now():%Y%m%d_%H%M%S}.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )

    logging.info("=" * 80)
    logging.info(f"  Pollutant : {args.pollutant}")
    logging.info(f"  Model     : {args.model}")
    logging.info(f"  Output    : {exp_dir}")
    logging.info("=" * 80)

    # ── Load model components dynamically ────────────────────────────────────
    model_mod = get_model_components(args.model)
    logging.info(f"Loaded model module: models.{args.model.replace('-', '_')}")

    # ── Stage 0: Data ────────────────────────────────────────────────────────
    if args.test_year:
        data_dir = f"data_{args.test_year}"
        file_suffix = f"_{args.test_year}"
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Test data directory '{data_dir}' not found!")
    else:
        data_dir = args.data_dir
        file_suffix = ""

    data, targets, station_names = load_and_process_stations(
        args.pollutant, exp_dir, data_dir=data_dir, file_suffix=file_suffix
    )

    # ── Route to the right pipeline ──────────────────────────────────────────
    if getattr(model_mod, 'HAS_CUSTOM_PIPELINE', False):
        # End-to-end pipeline (model-2+)
        if args.evaluate_only or args.test_year:
            logging.info("Skipping training. Running evaluation only.")
            full_dataset = model_mod.EndToEndDataset(data, targets, window_size=args.window_size, horizon=args.horizon)
            if args.test_year:
                val_ds = full_dataset
            else:
                train_size = int(0.8 * len(full_dataset))
                val_size = len(full_dataset) - train_size
                _, val_ds = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
            val_loader = DataLoader(val_ds, batch_size=args.e2e_batch_size, shuffle=False, num_workers=4, pin_memory=True)
            best_val_loss = 0.0
        else:
            best_val_loss, val_loader = train_end_to_end(
                data, targets, args, paths, model_mod,
            )
        evaluate_end_to_end(
            data, targets, station_names, args, paths, val_loader, model_mod,
        )
    else:
        # Standard 3-stage pipeline (model-1)
        if os.path.exists(paths['embeddings']):
            logging.info("Found existing TS2Vec embeddings.")
            embeddings = np.load(paths['embeddings'])
        else:
            if args.test_year:
                logging.info(f"Generating 2022 embeddings using {paths['ts2vec_weights']}")
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = model_mod.Encoder(input_dims=data.shape[2], hidden_dims=64, output_dims=320).to(device)
                sd = torch.load(paths['ts2vec_weights'], map_location=device, weights_only=True)
                # handle DataParallel prefix if present
                if list(sd.keys())[0].startswith('module.'):
                    sd = {k[7:]: v for k, v in sd.items()}
                model.load_state_dict(sd)
                model.eval()
                all_emb = []
                with torch.no_grad():
                    for s in range(data.shape[0]):
                        t = torch.tensor(data[s:s+1], dtype=torch.float32).to(device)
                        emb = model(t)
                        all_emb.append(emb.cpu().numpy().squeeze(0))
                embeddings = np.array(all_emb)
                np.save(paths['embeddings'], embeddings)
            elif args.evaluate_only:
                raise FileNotFoundError("Embeddings not found but evaluate-only flag is set!")
            else:
                # Route to supervised or contrastive encoder training
                if getattr(model_mod, 'IS_SUPERVISED_ENCODER', False):
                    embeddings = train_supervised_encoder(data, targets, args, paths, model_mod)
                elif getattr(model_mod, 'IS_MULTITASK_ENCODER', False):
                    embeddings = train_multitask_ts2vec(data, targets, args, paths, model_mod)
                else:
                    embeddings = train_ts2vec(data, args, paths, model_mod)

        if args.evaluate_only or args.test_year:
            logging.info("Skipping training. Running evaluation only.")
            emb_dim = embeddings.shape[2]
            is_frozen_graph = getattr(model_mod, 'IS_FROZEN_GRAPH', False)
            if is_frozen_graph:
                full_dataset = model_mod.GraphForecastDataset(embeddings, targets, window_size=args.window_size, horizon=args.horizon)
            else:
                full_dataset = model_mod.ForecastDataset(embeddings, targets, args.window_size, args.horizon)
            
            if args.test_year:
                val_ds = full_dataset
            else:
                train_size = int(0.8 * len(full_dataset))
                val_size = len(full_dataset) - train_size
                _, val_ds = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
                
            val_loader = DataLoader(val_ds, batch_size=args.forecast_batch_size, shuffle=False, num_workers=4, pin_memory=True)
            best_val_loss = 0.0
        else:
            best_val_loss, val_loader = train_forecast_head(
                embeddings, targets, args, paths, model_mod,
            )
        evaluate_stations(
            embeddings, targets, station_names, args, paths, val_loader, model_mod,
        )

    # ── Save metadata ────────────────────────────────────────────────────────
    info = {
        'pollutant': args.pollutant,
        'model': args.model,
        'best_val_loss': float(best_val_loss),
    }
    # Add paths for files that exist
    for key in ['ts2vec_weights', 'forecast_best', 'forecast_current', 'embeddings']:
        if key in paths and os.path.exists(paths[key]):
            info[key] = paths[key]
    with open(os.path.join(exp_dir, 'weights_info.json'), 'w') as f:
        json.dump(info, f, indent=2)

    logging.info("\n=== EXECUTION COMPLETE ===")


# ═══════════════════════════════════════════════════════════════════════════════
#  END-TO-END PIPELINE (model-2)
# ═══════════════════════════════════════════════════════════════════════════════
def train_end_to_end(data, targets, args, paths, model_mod):
    """Train TS2Vec encoder + LSTM head jointly with forecasting loss."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("=" * 80)
    logging.info("END-TO-END JOINT TRAINING (encoder + forecasting head)")
    logging.info("=" * 80)

    full_dataset = model_mod.EndToEndDataset(
        data, targets, window_size=args.window_size, horizon=args.horizon,
    )
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    logging.info(f"Train samples: {len(train_ds):,}  |  Val samples: {len(val_ds):,}")

    # Use smaller batch size since full backprop through encoder uses more memory
    bs = min(args.forecast_batch_size, 128)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Build end-to-end model
    model = model_mod.EndToEndModel(
        input_dims=5, hidden_dims=64, output_dims=320,
        encoder_depth=10, lstm_hidden=128, lstm_layers=2, dropout=0.2,
    )

    # Warm-start from model-1 TS2Vec weights if available
    m1_weights = os.path.join('experiments', args.pollutant, 'model-1', 'ts2vec_weights.pth')
    if os.path.exists(m1_weights):
        model.load_pretrained_encoder(m1_weights, device=device)
        logging.info(f"Loaded pre-trained TS2Vec weights from {m1_weights}")
    else:
        logging.info("No pre-trained TS2Vec weights found. Training from scratch.")

    # Use single GPU to leave room for PM10 training
    model = model.to(device)

    # Differential learning rates: slower for encoder, faster for head
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': args.lr * 0.1},
        {'params': model.forecast_head.parameters(), 'lr': args.lr},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3,
    )
    criterion = nn.MSELoss()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"End-to-End model — trainable parameters: {total_params:,}")
    logging.info(f"  Encoder LR: {args.lr * 0.1:.6f}  |  Head LR: {args.lr:.6f}")

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(args.forecast_epochs):
        model.train()
        train_loss = 0
        for i, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            if (i + 1) % 200 == 0:
                logging.info(f"  Epoch [{epoch+1}/{args.forecast_epochs}], "
                             f"Step [{i+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")

        avg_train = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                loss = criterion(model(x), y)
                val_loss += loss.item()

        avg_val = val_loss / len(val_loader)
        scheduler.step(avg_val)
        enc_lr = optimizer.param_groups[0]['lr']
        head_lr = optimizer.param_groups[1]['lr']
        logging.info(f"Epoch [{epoch+1}/{args.forecast_epochs}] | "
                     f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | "
                     f"Enc LR: {enc_lr:.6f} | Head LR: {head_lr:.6f}")

        # Save weights
        torch.save(model.state_dict(), paths['forecast_current'])
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), paths['forecast_best'])
            logging.info(f"  >> New best model! Val Loss: {avg_val:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop_patience:
                logging.info(f"Early stopping at epoch {epoch+1}.")
                break

    logging.info(f"End-to-end training complete. Best Val Loss: {best_val_loss:.4f}")

    # Save TS2Vec encoder weights separately for reuse
    best_state = torch.load(paths['forecast_best'], map_location=device)
    encoder_state = {k.replace('encoder.', ''): v
                     for k, v in best_state.items() if k.startswith('encoder.')}
    torch.save(encoder_state, paths['ts2vec_weights'])
    logging.info(f"Saved fine-tuned TS2Vec encoder weights to {paths['ts2vec_weights']}")

    return best_val_loss, val_loader


def evaluate_end_to_end(data, targets, station_names, args, paths, val_loader, model_mod):
    """Evaluate end-to-end model per station."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_stations = data.shape[0]

    eval_model = model_mod.EndToEndModel(
        input_dims=5, hidden_dims=64, output_dims=320,
        encoder_depth=10, lstm_hidden=128, lstm_layers=2, dropout=0.0,
    ).to(device)
    eval_model.load_state_dict(torch.load(paths['forecast_best'], map_location=device))
    eval_model.eval()

    os.makedirs(paths['station_plots'], exist_ok=True)

    station_preds = {i: [] for i in range(num_stations)}
    station_trues = {i: [] for i in range(num_stations)}

    is_graph = getattr(model_mod, 'IS_GRAPH_MODEL', False)

    with torch.no_grad():
        for x, y, s_idx in val_loader:
            preds = eval_model(x.to(device)).cpu().numpy()
            y = y.numpy()
            
            if is_graph:
                # preds: (B, N), y: (B, N)
                for b in range(preds.shape[0]):
                    for s in range(num_stations):
                        station_preds[s].append(preds[b, s])
                        station_trues[s].append(y[b, s])
            else:
                # preds: (B,), y: (B,)
                s_idx = s_idx.numpy()
                for p, t, s in zip(preds, y, s_idx):
                    station_preds[s].append(p)
                    station_trues[s].append(t)

    results = []
    for i in range(num_stations):
        name = station_names[i]
        pred_arr = np.array(station_preds[i])
        true_arr = np.array(station_trues[i])

        if len(true_arr) == 0:
            logging.warning(f"No validation data for {name}!")
            continue

        rmse = np.sqrt(mean_squared_error(true_arr, pred_arr))
        mae = mean_absolute_error(true_arr, pred_arr)
        r2 = r2_score(true_arr, pred_arr)
        mape = _compute_mape(true_arr, pred_arr)

        results.append({
            'Station': name, 'RMSE': round(rmse, 2), 'MAE': round(mae, 2),
            'R2': round(r2, 4), 'MAPE (%)': round(mape, 2),
        })
        logging.info(f"\n--- {name} ---  RMSE: {rmse:.2f}  MAE: {mae:.2f}  "
                     f"R²: {r2:.4f}  MAPE: {mape:.2f}%")

        # ── Chronological Plotting ──
        valid_len = targets.shape[1] - args.window_size - args.horizon + 1
        plot_len = min(480, valid_len)
        start_idx = valid_len - plot_len
        
        plot_xs = []
        plot_ys = []
        for j in range(start_idx, valid_len):
            if is_graph:
                plot_xs.append(data[:, j:j + args.window_size, :])
            else:
                plot_xs.append(data[i, j:j + args.window_size, :])
            plot_ys.append(targets[i, j + args.window_size - 1 + args.horizon])
            
        xt = torch.tensor(np.array(plot_xs), dtype=torch.float32).to(device)
        with torch.no_grad():
            p_preds = eval_model(xt).cpu().numpy()
            
        if is_graph:
            # p_preds: (plot_len, Num_Stations)
            p_preds = p_preds[:, i]
        else:
            # p_preds: (plot_len, 1) or (plot_len,)
            p_preds = p_preds.flatten()

        # Plot
        _plot_station_e2e(np.array(plot_ys), p_preds, name, rmse, mae, r2, mape, args, paths)

    import pandas as pd
    df = pd.DataFrame(results).sort_values('RMSE')
    suffix = f"_test_{args.test_year}" if getattr(args, 'test_year', None) else ""
    df.to_csv(os.path.join(paths['exp_dir'], f'station_results_summary{suffix}.csv'), index=False)

    logging.info("\n" + "=" * 80)
    logging.info(f"SUMMARY ({args.pollutant} / {args.model})")
    logging.info("=" * 80)
    logging.info("\n" + df.to_string(index=False))
    logging.info(f"\n  Mean RMSE: {df['RMSE'].mean():.2f}   Mean MAE: {df['MAE'].mean():.2f}   "
                 f"Mean R²: {df['R2'].mean():.4f}   Mean MAPE: {df['MAPE (%)'].mean():.2f}%")


def _plot_station_e2e(true_arr, pred_arr, name, rmse, mae, r2, mape, args, paths):
    """Plot forecast for a station using collected validation predictions."""
    plot_len = min(480, len(true_arr))
    
    true = true_arr[-plot_len:]
    preds = pred_arr[-plot_len:]

    plt.figure(figsize=(16, 6))
    plt.plot(true, label=f"Actual {args.pollutant}", color='#2c3e50', linewidth=2)
    plt.plot(preds, label="End-to-End Forecast", color='#27ae60', linewidth=2, linestyle='--')
    plt.title(f"End-to-End TS2Vec+LSTM — 1h Ahead ({args.pollutant}) — {name}", fontsize=14)
    plt.ylabel(f"{args.pollutant} (µg/m³)", fontsize=12)
    plt.xlabel("Timesteps (15-min intervals)", fontsize=12)
    plt.legend(loc="upper right", fontsize=12)
    plt.grid(True, alpha=0.3)
    txt = f'RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nR²: {r2:.4f}\nMAPE: {mape:.1f}%'
    plt.text(0.02, 0.95, txt, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    safe = name.replace(' ', '_').replace('/', '_')
    plt.savefig(os.path.join(paths['station_plots'], f'forecast_{safe}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()

