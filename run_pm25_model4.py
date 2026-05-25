import paramiko
import time

def run_pm25_model4():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected to SSH. Launching PM2.5 model-4 (Frozen ST-GNN) on GPU 0...")
        
        # 1. Create target directory
        client.exec_command(f"cd {directory} && mkdir -p experiments/PM2.5/model-4")
        time.sleep(2)
        
        # 2. Launch using nohup with CUDA_VISIBLE_DEVICES=1
        cmd = f"cd {directory} && CUDA_VISIBLE_DEVICES=1 nohup python3 -u run.py --pollutant PM2.5 --model model-4 --forecast-epochs 100 --forecast-batch-size 32 > experiments/PM2.5/model-4/run.log 2>&1 &"
        client.exec_command(cmd)
        print("PM2.5 model-4 launched! Waiting 5 seconds for log creation...")
        time.sleep(5)
        
        # 3. Tail logs to verify startup
        print("Tailing experiments/PM2.5/model-4/run.log to verify startup:\n")
        tail_cmd = f"cd {directory} && tail -n 50 -f experiments/PM2.5/model-4/run.log"
        stdin, stdout, stderr = client.exec_command(tail_cmd)
        
        start_time = time.time()
        while time.time() - start_time < 90:
            if stdout.channel.recv_ready():
                line = stdout.channel.recv(4096).decode('utf-8', errors='ignore')
                print(line, end='')
                if "Epoch [1/" in line and "Step [" in line:
                    print("\n[SUCCESS] PM2.5 model-4 experiment has successfully started training on GPU 0!")
                    break
            time.sleep(0.5)
            
        print("\nDetaching. The PM2.5 model-4 training will run safely in the background.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    run_pm25_model4()
