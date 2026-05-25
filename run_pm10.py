import paramiko
import time

def run_pm10_experiment():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected to SSH. Running PM10 model-1 experiment...")
        cmd = f"cd {directory} && python3 -u main.py --pollutant PM10 --model model-1"
        stdin, stdout, stderr = client.exec_command(cmd)
        
        # Read output in real-time
        while True:
            if stdout.channel.recv_ready():
                print(stdout.channel.recv(4096).decode('utf-8', errors='ignore'), end='')
            if stderr.channel.recv_ready():
                print(stderr.channel.recv(4096).decode('utf-8', errors='ignore'), end='')
                
            if stdout.channel.exit_status_ready():
                # Flush remaining output
                while stdout.channel.recv_ready():
                    print(stdout.channel.recv(4096).decode('utf-8', errors='ignore'), end='')
                while stderr.channel.recv_ready():
                    print(stderr.channel.recv(4096).decode('utf-8', errors='ignore'), end='')
                break
            time.sleep(0.1)
                
        print(f"\n\nFinished with exit code: {stdout.channel.recv_exit_status()}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    run_pm10_experiment()
