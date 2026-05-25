import paramiko

def migrate():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected to SSH. Restructuring remote directories...")
        
        # 1. Create target directories
        cmds = [
            f"cd {directory} && mkdir -p experiments/PM2.5/model-1",
            f"cd {directory} && mkdir -p experiments/PM10/model-1"
        ]
        for cmd in cmds:
            stdin, stdout, stderr = client.exec_command(cmd)
            print(stdout.read().decode().strip())
            err = stderr.read().decode().strip()
            if err:
                print("Error:", err)
            
        # 2. Move existing PM2.5 files (we move them to avoid taking double disk space)
        files_to_move = {
            'Processed_TS2Vec_Input.npy': 'experiments/PM2.5/model-1/Processed_TS2Vec_Input.npy',
            'Target_PM25_Raw.npy': 'experiments/PM2.5/model-1/Target_Raw.npy',
            'Station_Names.npy': 'experiments/PM2.5/model-1/Station_Names.npy',
            'TS2Vec_Embeddings_Custom.npy': 'experiments/PM2.5/model-1/TS2Vec_Embeddings.npy',
            'ts2vec_weights.pth': 'experiments/PM2.5/model-1/ts2vec_weights.pth',
            'forecast_head_best.pth': 'experiments/PM2.5/model-1/forecast_head_best.pth',
            'forecast_head_current.pth': 'experiments/PM2.5/model-1/forecast_head_current.pth',
            'station_results_summary.csv': 'experiments/PM2.5/model-1/station_results_summary.csv',
            'weights_info.json': 'experiments/PM2.5/model-1/weights_info.json',
        }
        
        for src, dest in files_to_move.items():
            cmd = f"cd {directory} && if [ -f {src} ]; then mv {src} {dest}; echo 'Moved {src} to {dest}'; else echo '{src} not found, skipping'; fi"
            stdin, stdout, stderr = client.exec_command(cmd)
            print(stdout.read().decode().strip())
            err = stderr.read().decode().strip()
            if err:
                print("Error:", err)
            
        # Move the station_plots directory
        cmd = f"cd {directory} && if [ -d station_plots ]; then mv station_plots experiments/PM2.5/model-1/; echo 'Moved station_plots directory'; else echo 'station_plots directory not found, skipping'; fi"
        stdin, stdout, stderr = client.exec_command(cmd)
        print(stdout.read().decode().strip())
        err = stderr.read().decode().strip()
        if err:
            print("Error:", err)
            
        print("Restructuring complete.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    migrate()
