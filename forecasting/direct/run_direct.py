import subprocess
import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run_direct_forecasting():
    horizons = [4, 8, 12, 16, 20, 24]
    hours = [1, 2, 3, 4, 5, 6]
    
    results_rmse = []
    results_mae = []
    
    print("Starting Direct Multi-Step Forecasting (Model 6)...")
    
    for h, hr in zip(horizons, hours):
        print(f"\n=======================================================")
        print(f"Training Model 6 for Horizon = {h} ({hr} Hours Ahead)")
        print(f"=======================================================")
        
        # We need to run the full pipeline because Model 6 Phase 1 is supervised 
        # and its loss depends on the exact horizon being predicted.
        cmd = [
            "python3", "-u", "run.py",
            "--pollutant", "PM2.5",
            "--model", "model-6",
            "--horizon", str(h),
            "--ts2vec-epochs", "10",
            "--forecast-epochs", "100", # Exact Model 6 hyperparameters
            "--forecast-batch-size", "32"
        ]
        
        # We run it in the parent directory where run.py is
        process = subprocess.Popen(cmd, cwd=".", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        
        final_rmse = None
        final_mae = None
        
        for line in process.stdout:
            # Print every line so you can see it live in the log
            print(line, end='', flush=True)
            
            # Extract final metrics
            if "Mean RMSE:" in line and "Mean MAE:" in line:
                # Example: "Mean RMSE: 9.67   Mean MAE: 6.84   Mean R: 0.9881   Mean MAPE: 16.59%"
                match_rmse = re.search(r"Mean RMSE:\s*([\d\.]+)", line)
                match_mae = re.search(r"Mean MAE:\s*([\d\.]+)", line)
                if match_rmse:
                    final_rmse = float(match_rmse.group(1))
                if match_mae:
                    final_mae = float(match_mae.group(1))
                
        process.wait()
        
        if final_rmse is not None:
            print(f"--> Horizon {h} ({hr} hr) completed with RMSE: {final_rmse}")
            results_rmse.append(final_rmse)
            results_mae.append(final_mae)
        else:
            print(f"--> Horizon {h} ({hr} hr) FAILED. Appending NaN.")
            results_rmse.append(float('nan'))
            results_mae.append(float('nan'))
            
    # Plotting the degradation
    plt.figure(figsize=(10, 6))
    plt.plot(hours, results_rmse, marker='o', linewidth=2, color='#e74c3c', label='Mean RMSE')
    plt.plot(hours, results_mae, marker='s', linewidth=2, color='#3498db', label='Mean MAE')
    
    plt.title('Direct Multi-Step Forecasting Degradation (Model 6)', fontsize=14)
    plt.xlabel('Forecast Horizon (Hours Ahead)', fontsize=12)
    plt.ylabel('Error (µg/m³)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(hours)
    plt.legend()
    
    os.makedirs('forecasting/direct', exist_ok=True)
    plt.savefig('forecasting/direct/direct_forecast_degradation.png', dpi=300, bbox_inches='tight')
    print("\nSaved plot to forecasting/direct/direct_forecast_degradation.png")
    
    with open('forecasting/direct/direct_results.txt', 'w') as f:
        f.write("Hours,Horizon,RMSE,MAE\n")
        for hr, h, rmse, mae in zip(hours, horizons, results_rmse, results_mae):
            f.write(f"{hr},{h},{rmse},{mae}\n")

if __name__ == "__main__":
    run_direct_forecasting()
