import paramiko
import argparse
import sys

def check_logs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pollutant', type=str, default='PM10', choices=['PM2.5', 'PM10'], help='Pollutant type')
    parser.add_argument('--model', type=str, default='model-1', help='Model name/ID')
    parser.add_argument('--tail', type=int, default=50, help='Number of lines to view')
    args = parser.parse_args()

    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'
    exp_dir = f"experiments/{args.pollutant}/{args.model}"

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print(f"Connected to SSH. Checking logs in {exp_dir}...")
        
        # 1. First, check if run.log exists (nohup output)
        stdin, stdout, stderr = client.exec_command(f"cd {directory} && if [ -f {exp_dir}/run.log ]; then echo 'yes'; else echo 'no'; fi")
        run_log_exists = stdout.read().decode('utf-8').strip() == 'yes'
        
        if run_log_exists:
            print(f"--- Tailing experiments/{args.pollutant}/{args.model}/run.log (Last {args.tail} lines) ---")
            stdin, stdout, stderr = client.exec_command(f"cd {directory} && tail -n {args.tail} {exp_dir}/run.log")
            print(stdout.read().decode('utf-8'))
        else:
            # 2. Otherwise look for latest python-generated execution_*.log inside exp_dir
            stdin, stdout, stderr = client.exec_command(f"cd {directory} && ls -t {exp_dir}/execution_*.log | head -n 1")
            latest_log = stdout.read().decode('utf-8').strip()
            
            if latest_log:
                print(f"--- Tailing {latest_log} (Last {args.tail} lines) ---")
                stdin, stdout, stderr = client.exec_command(f"cd {directory} && tail -n {args.tail} {latest_log}")
                print(stdout.read().decode('utf-8'))
            else:
                print(f"No log files found in {exp_dir}!")
                
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    check_logs()
