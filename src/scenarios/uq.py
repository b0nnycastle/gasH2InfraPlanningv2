import numpy as np
from SALib.sample import saltelli
from SALib.analyze import sobol
from copy import deepcopy
from .runner import run_scenario
import json, os

def _set_nested(cfg, dotted_key, value):
    keys = dotted_key.split('.')
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value

def run_sobol(base_cfg: dict, variables: list, N: int = 256):
    problem = {
        'num_vars': len(variables),
        'names': [v['name'] for v in variables],
        'bounds': [v['bounds'] for v in variables]
    }
    X = saltelli.sample(problem, N, calc_second_order=False)
    Y = []; run_dirs = []
    for row in X:
        cfg = deepcopy(base_cfg)
        for name, val in zip(problem['names'], row):
            _set_nested(cfg, name, float(val))
        cfg['run']['name'] = cfg['run']['name'] + "_sobol"
        rd = run_scenario(cfg); run_dirs.append(rd)
        with open(os.path.join(rd, 'results', 'economic_summary.json'),'r') as f:
            em = json.load(f)
        Y.append(em.get('profit', 0.0))
    Y = np.array(Y)
    Si = sobol.analyze(problem, Y, calc_second_order=False)
    return Si, run_dirs
