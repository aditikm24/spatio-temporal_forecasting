import paramiko

def list_files():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()
        files = sftp.listdir(directory)
        csv_files = [f for f in files if f.endswith('.csv')]
        print(f"Total CSV files found: {len(csv_files)}")
        for i, f in enumerate(csv_files[:10]):
            print(f)
        if len(csv_files) > 10:
            print(f"... and {len(csv_files) - 10} more.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    list_files()
