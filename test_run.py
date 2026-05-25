import paramiko
import time

def test_run():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected. Running main.py...")
        # Start the script with unbuffered output
        stdin, stdout, stderr = client.exec_command("cd aditi/caaqms/delhi_caaqms_15min_data/ && python3 -u main.py")
        
        # Read output for a short while to check for errors
        for i in range(15): # Wait up to 15 seconds
            if stdout.channel.recv_ready():
                print(stdout.channel.recv(1024).decode('utf-8'), end='')
            if stderr.channel.recv_ready():
                print("STDERR: ", stderr.channel.recv(1024).decode('utf-8'), end='')
            
            if stdout.channel.exit_status_ready():
                break
            time.sleep(1)
            
        print("\n\nTest run completed or timed out.")
        
        # Explicitly close the channel to stop the command if it's still running
        stdout.channel.close()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    test_run()
