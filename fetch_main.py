import paramiko

def fetch_file():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    file_path = 'aditi/caaqms/delhi_caaqms_15min_data/main.py'
    local_path = 'main.py'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()
        sftp.get(file_path, local_path)
        print("Downloaded main.py successfully")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    fetch_file()
