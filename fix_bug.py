import paramiko

def fix_bug():
    # 1. First, fetch the current main_all_stations.py
    with open('main_all_stations.py', 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 2. Add np.nan_to_num
    nan_fix = """data = np.array(all_data) # Shape: (Num_Stations, Seq_Len, Features)
data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0) # FIX: Remove any sneaky NaNs or Infs
targets = np.array(all_targets)
targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
"""
    content = content.replace("data = np.array(all_data) # Shape: (Num_Stations, Seq_Len, Features)", nan_fix)

    # 3. Add gradient clipping
    grad_clip = """            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # FIX: Gradient Clipping
            optimizer.step()"""
    content = content.replace("            loss.backward()\n            optimizer.step()", grad_clip)
    
    # Write it back
    with open('main_all_stations.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Fixed locally.")

if __name__ == "__main__":
    fix_bug()
