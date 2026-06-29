import numpy as np
import os

for pollutant in ['PM2.5', 'PM10']:
    print(f"Preparing hybrid embeddings for {pollutant}")
    # Load raw data
    raw_path = f"experiments/{pollutant}/model-1/Processed_TS2Vec_Input.npy"
    raw_data = np.load(raw_path) # (39, 35040, 5)
    
    # Load Model 1 TS2Vec embeddings
    emb_path = f"experiments/{pollutant}/model-1/TS2Vec_Embeddings.npy"
    ts2vec_emb = np.load(emb_path) # (39, 35040, 320)
    
    # Concatenate
    hybrid_emb = np.concatenate([ts2vec_emb, raw_data], axis=-1) # (39, 35040, 325)
    
    # Save to Model 7
    out_dir = f"experiments/{pollutant}/model-7"
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "TS2Vec_Embeddings.npy"), hybrid_emb)
    
    # Copy targets and station names
    tgt_path = f"experiments/{pollutant}/model-1/Target_Raw.npy"
    sn_path = f"experiments/{pollutant}/model-1/Station_Names.npy"
    os.system(f"cp '{tgt_path}' '{out_dir}/'")
    os.system(f"cp '{sn_path}' '{out_dir}/'")
    os.system(f"cp '{raw_path}' '{out_dir}/'")

print("Done!")
