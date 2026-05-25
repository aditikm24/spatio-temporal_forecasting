import paramiko
import time

def run_pm10_model4():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected to SSH. Launching PM10 model-4 (Frozen ST-GNN) on GPU 2...")
        
        # 1. Create target directory
        client.exec_command(f"cd {directory} && mkdir -p experiments/PM10/model-4")
        time.sleep(1)
        
        # 2. Copy the Stage 1 outputs from model-1
        client.exec_command(f"cd {directory} && cp experiments/PM10/model-1/*.npy experiments/PM10/model-4/")
        client.exec_command(f"cd {directory} && cp experiments/PM10/model-1/ts2vec_weights.pth experiments/PM10/model-4/")
        time.sleep(2)

        # 3. Launch using nohup with CUDA_VISIBLE_DEVICES=2
        cmd = f"cd {directory} && CUDA_VISIBLE_DEVICES=2 nohup python3 -u run.py --pollutant PM10 --model model-4 --forecast-epochs 100 --forecast-batch-size 32 > experiments/PM10/model-4/run.log 2>&1 &"
        client.exec_command(cmd)
        print("PM10 model-4 launched! Waiting 5 seconds for log creation...")
        time.sleep(5)
        
        # 4. Tail logs to verify startup
        print("Tailing experiments/PM10/model-4/run.log to verify startup:\n")
        tail_cmd = f"cd {directory} && tail -n 25 -f experiments/PM10/model-4/run.log"
        stdin, stdout, stderr = client.exec_command(tail_cmd)
        
        start_time = time.time()
        while time.time() - start_time < 30:
            if stdout.channel.recv_ready():
                line = stdout.channel.recv(4096).decode('utf-8', errors='ignore')
                print(line, end='')
                if "Epoch [1/" in line and "Step [" in line:
                    print("\n[SUCCESS] PM10 model-4 experiment has successfully started training on GPU 2!")
                    break
            time.sleep(0.5)
            
        print("\nDetaching. The PM10 model-4 training will run safely in the background.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    run_pm10_model4()
