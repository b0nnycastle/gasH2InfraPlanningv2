import copy, json, os

def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d

def write_manifest(run_dir, cfg, extras=None):
    os.makedirs(run_dir, exist_ok=True)
    m = {'config': cfg}
    if extras: m.update(extras)
    with open(os.path.join(run_dir, 'manifest.json'),'w') as f:
        json.dump(m, f, indent=2)

def append_summary_row(path, row_dict):
    import pandas as pd, os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame([row_dict])
    if os.path.exists(path):
        df0 = pd.read_csv(path)
        df = pd.concat([df0, df], ignore_index=True)
    df.to_csv(path, index=False)
