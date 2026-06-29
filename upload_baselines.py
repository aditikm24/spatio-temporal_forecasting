import paramiko
import os

def upload_baselines():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    remote_base = 'aditi/caaqms/delhi_caaqms_15min_data/'

    files = [
        ('forecasting/baselines/run_arima.py', 'experiments/baselines/run_arima.py'),
        ('forecasting/baselines/run_transformers.py', 'experiments/baselines/run_transformers.py'),
        ('forecasting/baselines/run_graphs.py', 'experiments/baselines/run_graphs.py'),
        ('forecasting/baselines/run_wavenet.py', 'experiments/baselines/run_wavenet.py'),
        ('forecasting/baselines/run_true_dcrnn.py', 'experiments/baselines/run_true_dcrnn.py'),
        ('forecasting/baselines/run_true_arima.py', 'experiments/baselines/run_true_arima.py'),
        ('forecasting/baselines/run_true_wavenet.py', 'experiments/baselines/run_true_wavenet.py'),
        ('forecasting/baselines/run_true_transformers.py', 'experiments/baselines/run_true_transformers.py'),
    ]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()

        # Create dir if not exists
        remote_dir = remote_base + 'experiments/baselines'
        try:
            sftp.stat(remote_dir)
        except FileNotFoundError:
            sftp.mkdir(remote_dir)

        for local, remote_rel in files:
            remote_path = remote_base + remote_rel
            print(f"Uploading {local} -> {remote_path}")
            sftp.put(local, remote_path)

        print("\nBaselines successfully uploaded to remote experiments/baselines folder!")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    upload_baselines()
