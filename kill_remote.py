import paramiko

def kill_remote():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        stdin, stdout, stderr = client.exec_command("pkill -f main.py")
        print("Killed main.py remotely.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    kill_remote()
