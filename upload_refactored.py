import paramiko
import os

def upload_all():
    hostname = '172.26.83.151'
    username = 'air'
    password = '12345'
    remote_base = 'aditi/caaqms/delhi_caaqms_15min_data/'

    files = [
        ('run.py',                          'run.py'),
        ('data_processing.py',              'data_processing.py'),
        ('README.md',                       'README.md'),
        ('models/__init__.py',              'models/__init__.py'),
        ('models/model_1/__init__.py',      'models/model_1/__init__.py'),
        ('models/model_1/encoder.py',       'models/model_1/encoder.py'),
        ('models/model_1/forecast_head.py', 'models/model_1/forecast_head.py'),
        ('models/model_1/datasets.py',      'models/model_1/datasets.py'),
        ('models/model_1/MODEL-1.md',       'models/model_1/MODEL-1.md'),
        ('models/model_2/__init__.py',      'models/model_2/__init__.py'),
        ('models/model_2/encoder.py',       'models/model_2/encoder.py'),
        ('models/model_2/forecast_head.py', 'models/model_2/forecast_head.py'),
        ('models/model_2/end_to_end.py',    'models/model_2/end_to_end.py'),
        ('models/model_2/MODEL-2.md',       'models/model_2/MODEL-2.md'),
        ('models/model_3/__init__.py',      'models/model_3/__init__.py'),
        ('models/model_3/encoder.py',       'models/model_3/encoder.py'),
        ('models/model_3/forecast_head.py', 'models/model_3/forecast_head.py'),
        ('models/model_3/graph.py',         'models/model_3/graph.py'),
        ('models/model_3/end_to_end.py',    'models/model_3/end_to_end.py'),
        ('models/model_3/MODEL-3.md',       'models/model_3/MODEL-3.md'),
        ('models/model_4/__init__.py',      'models/model_4/__init__.py'),
        ('models/model_4/graph_forecast.py','models/model_4/graph_forecast.py'),
        ('models/model_4/datasets.py',      'models/model_4/datasets.py'),
        ('models/model_4/MODEL-4.md',       'models/model_4/MODEL-4.md'),
    ]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()

        # Create dirs
        for d in ['models/model_1', 'models/model_2', 'models/model_3', 'models/model_4']:
            remote_dir = remote_base + d
            try:
                sftp.stat(remote_dir)
            except FileNotFoundError:
                sftp.mkdir(remote_dir)

        for local, remote_rel in files:
            remote_path = remote_base + remote_rel
            print(f"  {local} -> {remote_rel}")
            sftp.put(local, remote_path)

        print("\nAll files uploaded!")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    upload_all()
