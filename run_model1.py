import paramiko
import time

def run_model1():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected to SSH. Preparing PM2.5 and PM10 Model-1...")
        
        # 1. Delete existing embeddings to force re-training of TS2Vec
        client.exec_command(f"cd {directory} && rm -f experiments/PM2.5/model-1/TS2Vec_Embeddings.npy")
        client.exec_command(f"cd {directory} && rm -f experiments/PM10/model-1/TS2Vec_Embeddings.npy")
        time.sleep(2)
        
        # 2. Launch PM2.5 on GPU 0
        cmd1 = f"cd {directory} && CUDA_VISIBLE_DEVICES=0 nohup python3 -u run.py --pollutant PM2.5 --model model-1 > experiments/PM2.5/model-1/run.log 2>&1 &"
        client.exec_command(cmd1)
        print("PM2.5 Model-1 launched on GPU 0!")

        # 3. Launch PM10 on GPU 1
        client.exec_command(f"cd {directory} && mkdir -p experiments/PM10/model-1")
        cmd2 = f"cd {directory} && CUDA_VISIBLE_DEVICES=1 nohup python3 -u run.py --pollutant PM10 --model model-1 > experiments/PM10/model-1/run.log 2>&1 &"
        client.exec_command(cmd2)
        print("PM10 Model-1 launched on GPU 1!")
        
        print("Both models launched successfully! Detaching...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    run_model1()
