import paramiko

def run_smoke():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()
        sftp.put('smoke_test.py', 'aditi/caaqms/delhi_caaqms_15min_data/smoke_test.py')
        print("Uploaded smoke_test.py successfully.")
        
        print("Executing smoke_test.py...")
        stdin, stdout, stderr = client.exec_command("cd aditi/caaqms/delhi_caaqms_15min_data/ && python3 -u smoke_test.py")
        
        while True:
            if stdout.channel.recv_ready():
                print(stdout.channel.recv(1024).decode('utf-8'), end='')
            if stderr.channel.recv_ready():
                print(stderr.channel.recv(1024).decode('utf-8'), end='')
                
            if stdout.channel.exit_status_ready():
                break
                
        print("\nSmoke test finished with exit code:", stdout.channel.recv_exit_status())
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    run_smoke()
