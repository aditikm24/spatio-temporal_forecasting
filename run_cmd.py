import paramiko
import sys

def run_remote_command(cmd):
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        stdin, stdout, stderr = client.exec_command(cmd)
        
        # We read outputs blockingly
        out = stdout.read().decode('utf-8', errors='ignore')
        err = stderr.read().decode('utf-8', errors='ignore')
        
        if out:
            print("=== STDOUT ===")
            print(out)
        if err:
            print("=== STDERR ===")
            print(err)
            
        print(f"=== EXIT CODE: {stdout.channel.recv_exit_status()} ===")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = " ".join(sys.argv[1:])
    else:
        cmd = "ls -la aditi/caaqms/"
    print(f"Running remote command: {cmd}")
    run_remote_command(cmd)
