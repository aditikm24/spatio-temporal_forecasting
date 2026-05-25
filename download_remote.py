import paramiko
import os
import sys

def progress_callback(transferred, total):
    percent = (transferred / total) * 100
    print(f"\rDownloading: {transferred / (1024*1024):.2f} MB / {total / (1024*1024):.2f} MB ({percent:.2f}%)", end='')

def download_workspace():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    remote_file = '/home/air/caaqms_workspace.zip'
    
    # Ensure Desktop folder exists
    desktop_dir = os.path.join(os.path.expanduser('~'), 'Desktop', 'Remote_CAAQMS_Project')
    os.makedirs(desktop_dir, exist_ok=True)
    local_file = os.path.join(desktop_dir, 'caaqms_workspace.zip')

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        print(f"Connecting to {hostname}...")
        client.connect(hostname, username=username, password=password, timeout=30)
        client.get_transport().set_keepalive(15)
        sftp = client.open_sftp()
        
        remote_size = sftp.stat(remote_file).st_size
        local_size = 0
        if os.path.exists(local_file):
            local_size = os.path.getsize(local_file)
            
        if local_size < remote_size:
            print(f"Starting/resuming download to {local_file} from {local_size} bytes...")
            with sftp.open(remote_file, 'rb') as rf:
                rf.prefetch()
                rf.seek(local_size)
                with open(local_file, 'ab') as lf:
                    chunk_size = 1024 * 1024 * 5 # 5 MB chunks
                    while local_size < remote_size:
                        data = rf.read(chunk_size)
                        if not data:
                            break
                        lf.write(data)
                        local_size += len(data)
                        progress_callback(local_size, remote_size)
                        
            print("\nDownload complete!")
            print("Cleaning up remote zip file...")
            sftp.remove(remote_file)
            print("Cleanup complete!")
        else:
            print("\nFile already fully downloaded!")
            try:
                sftp.remove(remote_file)
            except:
                pass
        
    except Exception as e:
        print(f"\nError occurred: {e}")
    finally:
        if 'sftp' in locals():
            sftp.close()
        client.close()

if __name__ == "__main__":
    download_workspace()
