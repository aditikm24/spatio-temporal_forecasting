import os
import torch
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def merge_embeddings(pollutant):
    logging.info(f"Preparing fused embeddings for {pollutant}...")
    
    # Paths
    base_dir = f"experiments/{pollutant}"
    mod1_file = os.path.join(base_dir, "model-1", "TS2Vec_Embeddings.npy")
    mod5_file = os.path.join(base_dir, "model-5", "TS2Vec_Embeddings.npy")
    
    out_dir = os.path.join(base_dir, "model-8")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "TS2Vec_Embeddings.npy")
    
    # Load Model 1 (Unsupervised, 320-dim)
    if not os.path.exists(mod1_file):
        logging.error(f"Missing {mod1_file}. Run Model 1 first.")
        return
    logging.info(f"Loading {mod1_file}...")
    emb1 = np.load(mod1_file) # (Num_Stations, Num_Samples, WindowSize, 320)
    
    # Load Model 5 (Supervised, 160-dim)
    if not os.path.exists(mod5_file):
        logging.error(f"Missing {mod5_file}. Run Model 5 first.")
        return
    logging.info(f"Loading {mod5_file}...")
    emb5 = np.load(mod5_file) # (Num_Stations, Num_Samples, WindowSize, 160)
    
    # Merge
    logging.info(f"Merging features: Model 1 shape {emb1.shape}, Model 5 shape {emb5.shape}")
    fused_emb = np.concatenate([emb1, emb5], axis=-1)
    
    logging.info(f"Fused embeddings shape: {fused_emb.shape}. Saving to disk...")
    np.save(out_file, fused_emb)
    
    # Copy the necessary Station Names and Target arrays
    # They should be identical, so we just copy them from model-1
    import shutil
    for f in ["Target_Raw.npy", "Station_Names.npy", "Processed_TS2Vec_Input.npy"]:
        src = os.path.join(base_dir, "model-1", f)
        dst = os.path.join(out_dir, f)
        if os.path.exists(src):
            shutil.copyfile(src, dst)
            
    logging.info(f"Fusion complete for {pollutant}!\n")

if __name__ == "__main__":
    merge_embeddings("PM2.5")
    merge_embeddings("PM10")
    print("Done!")
