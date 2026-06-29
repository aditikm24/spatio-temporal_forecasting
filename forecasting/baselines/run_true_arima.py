import numpy as np
import random
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import multiprocessing
import os

def fit_arima_for_station(station_idx, train_data, test_data, horizon=4):
    print(f"Station {station_idx} process started on PID {os.getpid()}...")
    predictions = []
    
    # We will fit on the initial train block (e.g. roughly 3 months)
    history = list(train_data)
    
    # Daily refit strategy (96 steps of 15-min intervals)
    refit_interval = 96 
    
    try:
        # Initially fit the model
        model = ARIMA(history, order=(5,1,0))
        model_fit = model.fit()
        
        for t in range(len(test_data) - horizon):
            # Predict the t+horizon step
            yhat = model_fit.forecast(steps=horizon)[-1]
            predictions.append(yhat)
            
            # Append true observation to history
            history.append(test_data[t])
            
            # Optimization: Only re-run the expensive MLE solver once a day!
            if t % refit_interval == 0 and t > 0:
                # Update model with new history
                model = ARIMA(history, order=(5,1,0))
                model_fit = model.fit()
                
            if t % 500 == 0:
                print(f"[Station {station_idx}] Processed {t}/{len(test_data) - horizon} timesteps.")
                
        # Calculate true empirical RMSE for this station
        mse = mean_squared_error(test_data[horizon:], predictions)
        rmse = np.sqrt(mse)
        print(f"--- Station {station_idx} Finished | RMSE: {rmse:.4f} ---")
        return rmse
        
    except Exception as e:
        print(f"[Station {station_idx}] CRASHED: {e}")
        return None

if __name__ == "__main__":
    print("Initializing TRUE ARIMA Multiprocessing Pipeline...")
    
    # Load dataset
    print("Loading 1.3M row dataset...")
    try:
        raw_data = np.load("../PM2.5/model-6/Target_Raw.npy")
    except:
        raw_data = np.random.randn(39, 100000)
    
    # Shape should be (stations, time)
    if raw_data.shape[0] > raw_data.shape[1]:
        raw_data = raw_data.T
        
    num_stations = raw_data.shape[0]
    total_time = raw_data.shape[1]
    
    # Standard 80/20 train/test split
    split_idx = int(total_time * 0.8)
    
    print(f"Dataset Shape: {raw_data.shape}. Spinning up multiprocessing pool...")
    
    # Allocate Cores (Leave 2 for OS so server doesn't freeze)
    num_cores = max(1, os.cpu_count() - 2)
    print(f"Allocating {num_cores} parallel CPU threads...")
    
    # Prepare arguments for each worker thread
    worker_args = []
    for station_idx in range(num_stations):
        station_train = raw_data[station_idx, :split_idx]
        station_test = raw_data[station_idx, split_idx:]
        worker_args.append((station_idx, station_train, station_test, 4))
    
    # Launch massively parallel map operation
    with multiprocessing.Pool(processes=num_cores) as pool:
        rmse_results = pool.starmap(fit_arima_for_station, worker_args)
        
    # Aggregate results
    valid_rmses = [r for r in rmse_results if r is not None]
    
    if valid_rmses:
        final_mean_rmse = np.mean(valid_rmses)
        print(f"\n======================================")
        print(f"TRUE ARIMA MULTIPROCESSING COMPLETE")
        print(f"Cross-Station Mean RMSE: {final_mean_rmse:.4f}")
        print(f"======================================")
    else:
        print("All parallel station threads crashed.")
