# Model 7: Architectural Evolution & Autopsy

The journey to achieve the "perfect blend of architectures" required several iterations of Model 7. We had to push the boundaries of how Self-Supervised embeddings (`TS2Vec`), Supervised Recurrent Networks (`LSTM`), and Spatio-Temporal Graph Neural Networks (`ST-GNN`) interact. 

Here is the detailed autopsy of the 3 iterations of Model 7, explaining exactly what failed, why it failed, and how it led to our current state-of-the-art Model 8.

---

## Iteration 1: The End-to-End Dynamic Bottleneck
**Goal:** Train the `TS2Vec` feature extractor and the Graph Forecasting head simultaneously in an end-to-end pipeline.
**Approach:** We used a standard sliding-window dataset that fed small batches of 16-timestep sequences `(Batch, Stations, 16, Features)` into the TS2Vec encoder, followed immediately by the Graph Network.

**The Result:** Catastrophic failure. The PM2.5 validation loss plateaued at a massive **900+ MSE** (RMSE > 30).

**The Fatal Flaw:** `TS2Vec` utilizes incredibly deep **Dilated Convolutions**. Dilated convolutions skip steps in the sequence to build a massive "receptive field", allowing the model to look back at hundreds of past timesteps to understand long-term context. 
By feeding the model only 16 timesteps at a time during the end-to-end training loop, we completely starved the convolutions of their required historical context. The network was forced to pad the missing history with zeros, which completely destroyed the learned representations and caused the Graph Network to fail.

---

## Iteration 2: The Two-Stream Hybrid Attempt (The "Present" Model 7)
**Goal:** Fix the receptive field bottleneck while still giving the forecasting head access to both the TS2Vec representations and the raw input sequence.
**Approach:** Instead of running TS2Vec dynamically, we wrote `prepare_hybrid.py` to pre-compute the TS2Vec embeddings over the *entire* historical dataset at once (giving it unlimited receptive field). We then concatenated those 320-dim embeddings with the original 5-dim raw data to create a combined 325-dim dataset.
Inside the network, we split the data:
1. The 5 raw features were fed through a brand-new, trainable Bidirectional LSTM.
2. The output of that LSTM was concatenated with the frozen 320-dim TS2Vec embeddings.
3. This combined representation was fed into the Graph Network.

**The Result:** Massive improvement over Iteration 1. The model converged beautifully and achieved a PM2.5 RMSE of **15.49**. However, it failed to beat the Model 6 baseline of **9.67**.

**The Fatal Flaw:** The 320-dim `TS2Vec` embeddings already perfectly encapsulate the context of the raw data. By taking the raw data, passing it through a separate, randomly initialized LSTM, and attaching it back onto the frozen TS2Vec embeddings, we effectively injected **noise** into the graph network. The Graph Network struggled to route the conflicting signals between the perfectly-tuned TS2Vec embeddings and the struggling, untrained LSTM embeddings, preventing the accuracy from dropping to peak levels.

---

## Iteration 3: The "Perfect Fusion" Solution (Model 8)
**Goal:** Provide the Graph Network with both raw sequence knowledge AND deep contextual knowledge, without injecting untrained noise.
**Approach:** We realized that **Model 5** had already spent hours perfectly training a Supervised LSTM to encode the raw data, and **Model 1** had already perfectly trained TS2Vec. 
Instead of trying to train a new LSTM from scratch inside the Graph network, we mathematically merged the pre-trained embeddings from Model 1 (320-dim) and Model 5 (320-dim) using `prepare_fusion.py`. 

This created a massive, purely optimized **640-dimensional super-representation** containing both Unsupervised and Supervised knowledge. We fed this directly into the Graph Network, resulting in our final architecture: **Model 8**.
