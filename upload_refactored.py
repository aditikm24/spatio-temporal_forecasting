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
        ('run_ablation_jobs.py',            'run_ablation_jobs.py'),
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
        ('models/model_5/__init__.py',      'models/model_5/__init__.py'),
        ('models/model_5/encoder.py',       'models/model_5/encoder.py'),
        ('models/model_5/datasets.py',      'models/model_5/datasets.py'),
        ('models/model_5/MODEL-5.md',       'models/model_5/MODEL-5.md'),
        ('models/model_6/__init__.py',      'models/model_6/__init__.py'),
        ('models/model_6/graph_forecast.py','models/model_6/graph_forecast.py'),
        ('models/model_6/datasets.py',      'models/model_6/datasets.py'),
        ('models/model_6/MODEL-6.md',       'models/model_6/MODEL-6.md'),
        ('models/model_7/__init__.py',      'models/model_7/__init__.py'),
        ('models/model_7/graph_forecast.py','models/model_7/graph_forecast.py'),
        ('models/model_7/MODEL-7-HISTORY.md','models/model_7/MODEL-7-HISTORY.md'),
        ('prepare_hybrid.py',               'prepare_hybrid.py'),
        ('models/model_8/__init__.py',      'models/model_8/__init__.py'),
        ('models/model_8/graph_forecast.py','models/model_8/graph_forecast.py'),
        ('models/model_8/MODEL-8.md',       'models/model_8/MODEL-8.md'),
        ('prepare_fusion.py',               'prepare_fusion.py'),
        ('models/model_9/__init__.py',      'models/model_9/__init__.py'),
        ('models/model_9/encoder.py',       'models/model_9/encoder.py'),
        ('models/model_9/graph_forecast.py','models/model_9/graph_forecast.py'),
        ('forecasting/direct/run_direct.py',       'forecasting/direct/run_direct.py'),
        ('forecasting/seq2seq/datasets.py', 'forecasting/seq2seq/datasets.py'),
        ('forecasting/seq2seq/encoder.py',  'forecasting/seq2seq/encoder.py'),
        ('forecasting/seq2seq/graph_forecast.py', 'forecasting/seq2seq/graph_forecast.py'),
        ('forecasting/seq2seq/run_seq2seq.py', 'forecasting/seq2seq/run_seq2seq.py'),
        ('forecasting/seq2seq/run_seq2seq_72h.py', 'forecasting/seq2seq/run_seq2seq_72h.py'),
    ]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        client.connect(hostname, username=username, password=password)
        sftp = client.open_sftp()

        # Create dirs
        for d in ['models/model_1', 'models/model_2', 'models/model_3', 'models/model_4', 'models/model_5', 'models/model_6', 'models/model_7', 'models/model_8', 'models/model_9', 'forecasting', 'forecasting/direct', 'forecasting/seq2seq']:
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
