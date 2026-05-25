import paramiko

def convert_excel():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        print("Connected to SSH. Converting PM2.5 Model-4 CSV to Excel...")
        
        # We write a small python script on the remote server and run it
        py_script = """
import pandas as pd
import os

csv_path = 'experiments/PM2.5/model-4/station_results_summary.csv'
excel_path = 'experiments/PM2.5/model-4/station_results_summary.xlsx'

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    df.to_excel(excel_path, index=False)
    print(f'Successfully created {excel_path}')
else:
    print(f'File not found: {csv_path}')
"""
        # Save the script on remote
        sftp = client.open_sftp()
        with sftp.file(f'{directory}/tmp_convert.py', 'w') as f:
            f.write(py_script)
        sftp.close()

        # Execute it
        cmd = f"cd {directory} && python3 tmp_convert.py"
        stdin, stdout, stderr = client.exec_command(cmd)
        print(stdout.read().decode())
        err = stderr.read().decode()
        if err:
            print("Error:", err)
        
        # Cleanup
        client.exec_command(f"rm {directory}/tmp_convert.py")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    convert_excel()
