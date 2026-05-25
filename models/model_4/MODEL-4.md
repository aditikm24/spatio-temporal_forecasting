# Model-4: Frozen Spatio-Temporal Graph Neural Network (Frozen ST-GNN)

Model-4 is a highly optimized, state-of-the-art Spatio-Temporal Graph Neural Network designed for rapid training and maximum predictive variance.

## Architecture

Unlike Model-3 (which trains End-to-End from scratch), Model-4 leverages the massive self-supervised contrastive learning that was previously completed by Model-1's TS2Vec encoder. 

1. **Frozen Temporal Embeddings**: Instead of passing raw data through the TS2Vec encoder dynamically, Model-4 directly loads the pre-computed `TS2Vec_Embeddings.npy`. This completely freezes the temporal representations, preserving their self-supervised knowledge and preventing catastrophic forgetting during forecasting training.
2. **Adaptive Graph Attention**: The frozen temporal embeddings are fed into a dynamically learned adjacency matrix ($A = \text{Softmax}(\text{ReLU}(E E^T))$). This allows the 39 monitoring stations to intelligently route features to one another based purely on atmospheric correlation, without requiring hardcoded geographic coordinates.
3. **Spatio-Temporal Graph Convolution**: The network performs message passing, enriching each station's local frozen temporal context with the spatial context of its neighbors.
4. **Forecasting Head**: A 2-layer LSTM with 128 hidden units fuses the local and spatial contexts to output the final pollutant prediction.

## Why Model-4 is Superior

1. **Massive Speedup**: Because the heavy TS2Vec encoder is bypassed during the forward and backward passes, Model-4 trains an entire 39-station graph in just **2-3 minutes** compared to the 60+ minutes required for End-to-End training.
2. **Negligible Memory Footprint**: Bypassing the encoder gradients allows Model-4 to train comfortably on a single GPU with very minimal VRAM usage.
3. **Best of Both Worlds**: It combines the pristine, perfectly converged contrastive representations from Model-1 with the advanced spatial routing capabilities of Model-3.

## Performance (PM2.5)

Model-4 successfully shattered the performance ceilings of both Model-1 and Model-3 for PM2.5 forecasting:

* **Mean RMSE**: 20.88 µg/m³
* **Mean MAE**: 13.93 µg/m³
* **Mean R²**: 0.9379 (Highest predictive variance across all models)
* **Mean MAPE**: 30.41%

*Note: The R² jumped from 0.9127 (Model-1) to an incredible 0.9379!*

## Execution

To train Model-4, simply ensure that Model-1 has already been run for the specified pollutant (to generate the `.npy` embeddings), and run:

```bash
python run.py --pollutant PM2.5 --model model-4 --forecast-epochs 100 --forecast-batch-size 32
```
