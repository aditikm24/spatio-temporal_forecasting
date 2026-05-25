import paramiko

def upload_and_run():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()
        sftp.put('evaluate_stations.py', directory + 'evaluate_stations.py')
        print("Uploaded evaluate_stations.py successfully.")
        
        print("Running evaluate_stations.py...")
        stdin, stdout, stderr = client.exec_command(f"cd {directory} && python3 -u evaluate_stations.py")
        
        while True:
            if stdout.channel.recv_ready():
                print(stdout.channel.recv(4096).decode('utf-8'), end='')
            if stderr.channel.recv_ready():
                print(stderr.channel.recv(4096).decode('utf-8'), end='')
                
            if stdout.channel.exit_status_ready():
                # Flush remaining output
                while stdout.channel.recv_ready():
                    print(stdout.channel.recv(4096).decode('utf-8'), end='')
                while stderr.channel.recv_ready():
                    print(stderr.channel.recv(4096).decode('utf-8'), end='')
                break
                
        print(f"\n\nFinished with exit code: {stdout.channel.recv_exit_status()}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    upload_and_run()
