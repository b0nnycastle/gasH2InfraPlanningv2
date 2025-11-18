import os, json
import time
import numpy as np
from pathlib import Path
import pandas as pd

def _json_default(o):
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient='records')
    if isinstance(o, pd.Series):
        return o.to_dict()
    if isinstance(o, (set,)):
        return list(o)
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

def safe_json(obj):
    """
    Recursively convert numpy / pandas to vanilla Python so json.dump never fails.
    - DataFrames -> list-of-records
    - Series -> list
    - numpy scalars -> float/int
    """
    if isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [safe_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')
    if isinstance(obj, pd.Series):
        return obj.to_list()
    try:
        # Try Pyomo value, etc.
        return float(obj)
    except Exception:
        return obj


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    
def make_run_dir(name: str) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("results", f"{name}_{ts}")
    ensure_dir(run_dir)
    return run_dir

def write_artifacts_bundle(run_dir, cfg, data, cand_h2, cand_ch4, econ, solver_info):
    
    # Ensure dirs exist
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "candidates"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "scenarios", "_figs"), exist_ok=True)
    
    # ensure all dirs exist
    ensure_dir(os.path.join(run_dir, "inputs"))
    ensure_dir(os.path.join(run_dir, "candidates"))
    ensure_dir(os.path.join(run_dir, "charts"))
    ensure_dir(os.path.join(run_dir, "maps"))
    ensure_dir(os.path.join(run_dir, "tables"))
    
    
    # persist inputs
    data.nodes_df.to_csv(os.path.join(run_dir, "inputs", "nodes.csv"), index=False)
    data.sites_df.to_csv(os.path.join(run_dir, "inputs", "sites.csv"), index=False)
    data.ports_df.to_csv(os.path.join(run_dir, "inputs", "ports.csv"), index=False)

    
    
    cand_h2.to_csv(os.path.join(run_dir, "candidates", "h2_candidates.csv"), index=False)
    cand_ch4.to_csv(os.path.join(run_dir, "candidates", "ch4_candidates.csv"), index=False)

    # Economic summary & solver info (if not already written elsewhere)
    with open(os.path.join(run_dir, "economic_summary.json"), "w") as f:
        json.dump(econ, f, indent=2, default=_json_default)
    
    
    
    with open(os.path.join(run_dir, "solver_summary.json"), "w") as f:
        json.dump(solver_info, f, indent=2, default=_json_default)
        
    # config echo
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=_json_default)
        
    
    # if the econ dict contains any DataFrames, also export them as CSVs
    for k, v in list(econ.items()):
        if isinstance(v, pd.DataFrame):
            v.to_csv(os.path.join(run_dir, "tables", f"{k}.csv"), index=False)
     
 

    #with open(run_path / "results" / "economic_summary.json", 'w') as f: json.dump(econ['summary'], f, indent=2)
    #pd.DataFrame([econ['summary']]).to_csv(run_path / "results" / "economic_summary.csv", index=False)
   