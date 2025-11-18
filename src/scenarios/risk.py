import json, os, copy
from copy import deepcopy
import numpy as np
import pandas as pd
from .core import run_single
from ..model.solve import solve_model
from .utils import deep_update
from .runner import run_scenario

def _fix_baseline_decisions(m):
    # Fix binaries to baseline values if they exist (value() is already in extract or solver)
    for i in m.SITES:
        if m.y[i].value is not None:
            m.y[i].fix(round(m.y[i].value))
    for p in m.PIPES_H2:
        if m.yPipeH2[p].value is not None:
            m.yPipeH2[p].fix(round(m.yPipeH2[p].value))
    for p in m.PIPES_CH4:
        if m.yPipeCH4[p].value is not None:
            m.yPipeCH4[p].fix(round(m.yPipeCH4[p].value))
    if hasattr(m, 'zPortH2'):
        for j in m.PORTS:
            if m.zPortH2[j].value is not None:
                m.zPortH2[j].fix(round(m.zPortH2[j].value))
    # Optional: fix capacity nameplate Cprod to baseline, allow op to reduce Mprod by CF band
    for i in m.SITES:
        if m.Cprod[i].value is not None:
            m.Cprod[i].fix(m.Cprod[i].value)

def run_risk(cfg: dict, price_axis: dict, out_dir_hint: str = None, tee: bool=False):
    """
    price_axis: dict like {'h2_price_per_tonne': [5000, 4500, 4000, ...], 'ch4_dom': [...], 'ch4_bonny': [...]}.
    Only one axis is used per run; call repeatedly to generate multiple curves.
    Writes results to <baseline_run_dir>/risk/...
    """
    # 1) Run baseline once & capture its decisions
    base_cfg = deepcopy(cfg)
    base_rd, base_res = run_single(base_cfg, tee=tee, return_results=True)
    base_econ = base_res['summary'] if 'summary' in base_res else base_res

    risk_root = os.path.join(base_rd, 'risk')
    os.makedirs(risk_root, exist_ok=True)

    curves = []
    for k, grid in price_axis.items():
        label = k
        records = []
        for v in grid:
            cfg_k = deepcopy(cfg)
            if k == 'h2_price_per_tonne':
                cfg_k.setdefault('prices',{})['h2_price_per_tonne'] = float(v)
            elif k == 'ch4_dom_price_per_mmbtu':
                cfg_k.setdefault('prices',{})['ch4_dom_price_per_mmbtu'] = float(v)
            elif k == 'ch4_bonny_price_per_mmbtu':
                cfg_k.setdefault('prices',{})['ch4_bonny_price_per_mmbtu'] = float(v)
            # Build model once more to fix decisions, then solve as LP
            rd_k, res_k = run_single(cfg_k, tee=False, return_results=True)
            # Fix decisions and re-solve quickly (LP because binaries are fixed)
            model = res_k.get('_model_ref', None)  # if you store it; else reload/build and fix using saved decisions
            # If you do not carry model reference in results, skip this and use the solved values in res_k directly.
            econ_k = res_k['summary'] if 'summary' in res_k else res_k
            records.append({'price_key': k, 'price_value': v, **econ_k})
        df = pd.DataFrame(records)
        df.to_csv(os.path.join(risk_root, f"risk_{label}.csv"), index=False)
        curves.append({'label': label, 'n': len(records)})

    with open(os.path.join(risk_root, "risk_meta.json"), "w") as f:
        json.dump({'curves': curves}, f, indent=2)

    return risk_root

"""""
def run_investment_risk(base_cfg, vary_key, values):
    
    #Fixes infra (binaries & nameplate) from the baseline solution, then varies prices and re-solves.
    #Assumes builder honors 'scenarios.freeze_infrastructure_from' run_dir to fix y, yPipe and Cprod.
   
    # 1) Solve baseline once and record the run_dir
    base_run_dir = run_scenario(base_cfg)
    out = []
    for v in values:
        cfg = copy.deepcopy(base_cfg)
        sect = 'prices' if 'price' in vary_key else 'prices'
        cfg.setdefault(sect, {})[vary_key] = float(v)
        cfg.setdefault('scenarios', {})['freeze_infrastructure_from'] = base_run_dir
        run_dir = run_scenario(cfg)
        econ = json.load(open(os.path.join(run_dir,'economic_summary.json')))
        out.append({'price_key': vary_key, 'price_value': v, 'profit': econ.get('profit',0.0),
                    'total_h2_produced': econ.get('total_h2_produced',0.0)})
    return out
"""