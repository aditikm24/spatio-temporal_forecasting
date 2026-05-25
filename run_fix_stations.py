import paramiko

def fix_stations():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    directory = 'aditi/caaqms/delhi_caaqms_15min_data/'

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(hostname, username=username, password=password)
        py_script = """
import os, glob

d23 = glob.glob('data/*.csv')
d22 = glob.glob('data_2022/*.csv')

s23 = set([os.path.basename(x).split('site_')[1].split('_Delhi')[0] for x in d23 if 'site_' in x])
s22 = set([os.path.basename(x).split('site_')[1].split('_Delhi')[0] for x in d22 if 'site_' in x])

extra = s22 - s23
missing = s23 - s22
print("Extra in 2022:", extra)
print("Missing in 2022:", missing)

for f in d22:
    for e in extra:
        if e in f:
            print("Removing extra file:", f)
            os.remove(f)
"""
        sftp = client.open_sftp()
        with sftp.file(f'{directory}/tmp_diff.py', 'w') as f:
            f.write(py_script)
        sftp.close()

        cmd = f"cd {directory} && python3 tmp_diff.py"
        stdin, stdout, stderr = client.exec_command(cmd)
        print(stdout.read().decode())
        print(stderr.read().decode())
        
        # also delete the generated Target and Processed Inputs so they can be regenerated with 39 stations
        client.exec_command(f"cd {directory} && rm -f experiments/PM2.5/model-4/*2022*.npy")

    finally:
        client.close()

if __name__ == "__main__":
    fix_stations()
