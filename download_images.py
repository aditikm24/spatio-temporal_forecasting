import paramiko
import os

def download_images():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    remote_base = 'aditi/caaqms/delhi_caaqms_15min_data/'
    local_dir = r'C:\Users\9aadi\.gemini\antigravity\brain\c29a0e94-ae04-46cf-a669-b8535541ddb8'

    files_to_download = [
        ('forecasting/seq2seq/seq2seq_forecast_degradation.png', 'seq2seq_6h.png'),
        ('forecasting/seq2seq/seq2seq_forecast_degradation_72h.png', 'seq2seq_72h.png')
    ]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()

        for remote_rel, local_name in files_to_download:
            remote_path = remote_base + remote_rel
            local_path = os.path.join(local_dir, local_name)
            print(f"Downloading {remote_path} -> {local_path}")
            try:
                sftp.get(remote_path, local_path)
                print("Success!")
            except Exception as e:
                print(f"Failed to download {remote_path}: {e}")

    except Exception as e:
        print(f"Connection Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    download_images()
