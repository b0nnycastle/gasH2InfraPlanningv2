from copy import deepcopy
from .runner import run_scenario
import itertools

def _set_nested(cfg, dotted_key, value):
    keys = dotted_key.split('.')
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value

def run_grid(base_cfg: dict, grid: dict):
    names = list(grid.keys())
    values = [grid[k] for k in names]
    run_dirs = []
    for combo in itertools.product(*values):
        cfg = deepcopy(base_cfg)
        for k, v in zip(names, combo):
            _set_nested(cfg, k, v)
        cfg['run']['name'] = cfg['run']['name'] + f"_grid_{'_'.join(str(v) for v in combo)}"
        rd = run_scenario(cfg); run_dirs.append(rd)
    return run_dirs
