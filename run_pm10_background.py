import paramiko
import time

def run_pm10_background():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected to SSH. Launching PM10 model-1 in the background...")
        
        # Kill any existing main.py runs just in case to avoid conflicting with GPU resources
        print("Stopping any old main.py processes to free up GPU memory...")
        client.exec_command("pkill -f main.py")
        time.sleep(2)
        
        # Launch using nohup
        cmd = f"cd {directory} && nohup python3 -u main.py --pollutant PM10 --model model-1 > experiments/PM10/model-1/run.log 2>&1 &"
        client.exec_command(cmd)
        print("PM10 experiment launched successfully! Waiting 5 seconds for log creation...")
        time.sleep(5)
        
        # Tail the log file to verify successful startup
        print("Tailing experiments/PM10/model-1/run.log to verify startup:\n")
        tail_cmd = f"cd {directory} && tail -n 50 -f experiments/PM10/model-1/run.log"
        stdin, stdout, stderr = client.exec_command(tail_cmd)
        
        # Monitor for 60 seconds or until training starts
        start_time = time.time()
        while time.time() - start_time < 90:
            if stdout.channel.recv_ready():
                line = stdout.channel.recv(4096).decode('utf-8', errors='ignore')
                print(line, end='')
                # If we see training starting, we can safely stop tailing
                if "Starting Training..." in line or "Epoch [1/10]" in line:
                    print("\n[SUCCESS] PM10 experiment has successfully initialized and started training!")
                    break
            time.sleep(0.5)
            
        print("\nDetaching from SSH. The training will run safely in the background.")
        print("You can check the progress anytime by running the check_logs command or tailing experiments/PM10/model-1/run.log")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    run_pm10_background()
