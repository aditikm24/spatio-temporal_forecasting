import os
import subprocess
import time
import sys

def run_command(cmd, log_file):
    print(f"Running command: {cmd}")
    print(f"Logging to: {log_file}")
    with open(log_file, "w") as f:
        p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
    return p

def main():
    # 1. Create all experiment directories
    os.makedirs("experiments/PM2.5/model-5", exist_ok=True)
    os.makedirs("experiments/PM10/model-5", exist_ok=True)
    os.makedirs("experiments/PM2.5/model-6", exist_ok=True)
    os.makedirs("experiments/PM10/model-6", exist_ok=True)

    print("Created experiment directories.")

    # 2. Launch Model-5 for PM2.5 (GPU 1) and PM10 (GPU 2)
    # Using defaults: --ts2vec-epochs 10 --forecast-epochs 100 --forecast-batch-size 32
    cmd_pm25_m5 = "CUDA_VISIBLE_DEVICES=1 python3 -u run.py --pollutant PM2.5 --model model-5 --forecast-epochs 100 --forecast-batch-size 32"
    cmd_pm10_m5 = "CUDA_VISIBLE_DEVICES=2 python3 -u run.py --pollutant PM10 --model model-5 --forecast-epochs 100 --forecast-batch-size 32"

    p_pm25 = run_command(cmd_pm25_m5, "experiments/PM2.5/model-5/run.log")
    p_pm10 = run_command(cmd_pm10_m5, "experiments/PM10/model-5/run.log")

    print("Launched Model-5 experiments in the background. Waiting for both to complete...")

    # Wait for both processes to complete
    while True:
        status_pm25 = p_pm25.poll()
        status_pm10 = p_pm10.poll()
        
        if status_pm25 is not None and status_pm10 is not None:
            break
            
        time.sleep(10)

    print(f"Model-5 processes completed. PM2.5 exit code: {status_pm25}, PM10 exit code: {status_pm10}")

    if status_pm25 != 0 or status_pm10 != 0:
        print("Warning: One of the Model-5 runs failed. Check run logs.")

    # 3. Copy embeddings and weights from Model-5 to Model-6
    print("Copying Stage 1 outputs from model-5 to model-6...")
    
    # PM2.5 copy
    subprocess.run("cp experiments/PM2.5/model-5/*.npy experiments/PM2.5/model-6/", shell=True)
    subprocess.run("cp experiments/PM2.5/model-5/ts2vec_weights.pth experiments/PM2.5/model-6/", shell=True)
    
    # PM10 copy
    subprocess.run("cp experiments/PM10/model-5/*.npy experiments/PM10/model-6/", shell=True)
    subprocess.run("cp experiments/PM10/model-5/ts2vec_weights.pth experiments/PM10/model-6/", shell=True)

    time.sleep(2)

    # 4. Launch Model-6 for PM2.5 (GPU 1) and PM10 (GPU 2)
    # Using Model-6: --forecast-epochs 100 --forecast-batch-size 32
    cmd_pm25_m6 = "CUDA_VISIBLE_DEVICES=1 python3 -u run.py --pollutant PM2.5 --model model-6 --forecast-epochs 100 --forecast-batch-size 32"
    cmd_pm10_m6 = "CUDA_VISIBLE_DEVICES=2 python3 -u run.py --pollutant PM10 --model model-6 --forecast-epochs 100 --forecast-batch-size 32"

    print("Launching Model-6 experiments...")
    p_pm25_6 = run_command(cmd_pm25_m6, "experiments/PM2.5/model-6/run.log")
    p_pm10_6 = run_command(cmd_pm10_m6, "experiments/PM10/model-6/run.log")

    print("Launched Model-6 experiments in the background. Waiting for both to complete...")
    
    while True:
        status_pm25_6 = p_pm25_6.poll()
        status_pm10_6 = p_pm10_6.poll()
        
        if status_pm25_6 is not None and status_pm10_6 is not None:
            break
            
        time.sleep(10)

    print(f"Model-6 processes completed. PM2.5 exit code: {status_pm25_6}, PM10 exit code: {status_pm10_6}")
    print("Ablation experiments run complete!")

if __name__ == "__main__":
    main()
