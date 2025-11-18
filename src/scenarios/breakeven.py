import copy, json, os
from time import time
import pandas as pd
from ..viz import maps, charts
from .core import run_single
from ..io.loaders import load_inputs
from copy import deepcopy
from typing import Tuple, Dict, Any, Optional
import math
from datetime import datetime
from .core import run_single  # must only build/solve/extract once


def _profit_from_results(results: dict) -> float:
    # Expect results['econ']['profit'] – fall back defensively if needed
    try:
        if float(results['summary']['profit']) is None:
            print("[WARN] Profit value in results is None or failed to extract from results")
        
        return float(results['summary']['profit'])
   
    except Exception:
        # If earlier scaffolds stored directly as 'profit'
        if 'profit' in results:
            print("[WARN] Profit value extracted from results['profit'] instead of results['summary']['profit']...results indexing faulty...already pulls summary dict in extraction")
            return float(results['profit'])
        raise

def _profit_at_price(base_cfg: Dict[str, Any], h2_price: float,
                     early_mip_gap: float, early_timelimit_s: int=None, return_results: bool=False, breakeven_found_flag = False, verbose: bool=False, tee: bool=False) -> Tuple[float, Dict[str, Any], str]:
    
    cfg = deepcopy(base_cfg)
    run_opts = cfg.setdefault('run', {})
    cfg.setdefault('prices', {})
    cfg['prices']['h2_price_per_tonne'] = float(h2_price)
    
    # Loosen solver for bracket probes
    if early_mip_gap is not None:
        run_opts['mip_gap'] = early_mip_gap
    if early_timelimit_s is not None:
        run_opts['time_limit_sec'] = early_timelimit_s
    if tee is None:
        tee = bool(run_opts.get('tee', False))
        
   
    #cfg['solve']['tee'] = tee
    
    run_dir, results = run_single(cfg, tee=tee, return_results=True, breakeven_found_flag=False)   # returns run_dir and dict with econ / KPIs
    
    if run_dir is None and verbose:
        print("[WARN] No results extracted from model. (run_single, failed to create directory name from config)")
    
    if results is None and verbose:
        print("[WARN] No results extracted from model. (run_single, returned None results)")
        
    
    econ = results['econ'] 
    profit = _profit_from_results(results['econ'])
    
    total_h2_produced = econ['summary'].get('total_h2_produced', 0.0)
    total_h2_shipped  = econ['summary'].get('total_h2_shipped', 0.0)

    # treat degenerate “no production / no flow” as non-profitable for bracketing
    degenerate = (
        total_h2_produced <= 1e-6 and
        total_h2_shipped  <= 1e-6
    )
    if degenerate:
        profit = -abs(profit)  # ensure it looks non-profitable
        
    return profit, run_dir, results

def run_breakeven(cfg: Dict[str, Any]) -> Tuple[float, Dict[str, Any], str]:
    """
    Returns (breakeven_price, final_results, final_run_dir).
    Assumes base_cfg['prices']['h2_price_per_tonne'] is None.
    """
    base_cfg = deepcopy(cfg)
    base_run_dir = base_cfg['run']['name']
    #run_opts = base_cfg.get('run', {})
    
    be = base_cfg.get('scenarios', {}).get('breakeven', {})
    # defaults are conservative; can be set in YAML
    lo = float(be.get('bracket_low_per_tonne', 0.0))
    hi = float(be.get('bracket_high_per_tonne', 2.0e4))
    tol = float(be.get('abs_tolerance_per_tonne', 10.0))
    tol_profit = float(be.get('abs_tolerance_profit', 50000.0))
    maxit = int(be.get('max_iterations', 30))

    early_gap = float(be.get('early_mip_gap', 0.25))
    early_tl  = int(be.get('early_timelimit_s', 120))
    final_gap = float(be.get('final_mip_gap', base_cfg.get('solve', {}).get('mip_gap', 0.05)))
    final_tl  = int(be.get('final_timelimit_s', base_cfg.get('solve', {}).get('timelimit_s', 1800)))
    tee = bool(be.get('tee_output', False))

    
    plo, rdlo, reslo = _profit_at_price(base_cfg, lo, early_gap, early_tl, verbose=False, tee=tee)
    
    
    if plo > 0:
        # If the system is profitable even at $0/t (unlikely), shift lo downward
        lo = 0.0
        plo = -abs(plo)

    # Ensure upper bound is profitable; expand if needed
    phi, rdhi, reshi = _profit_at_price(base_cfg, hi, early_gap, early_tl, verbose=False, tee=False)
    it = 0
    while (phi is None or phi < 0) and it < maxit:
        lo = hi
        hi *= 2.0
        phi, rdhi, reshi = _profit_at_price(base_cfg, hi, early_gap, early_tl, verbose=False, tee=False)
        it += 1
    
    total_h2_produced_hi = reshi['econ']['summary'].get('total_h2_produced', 0.0)
    if (phi is None or phi < 0) or total_h2_produced_hi < 0.5:
        # Could not find a profitable bracket; return failure marker
        return math.nan, {'note': '[Breakeven] Could not find a profitable bracket'}, ''

    # Bisection
    for k in range(maxit):
        mid = 0.5 * (lo + hi)
        pmid, rdmid, resmid = _profit_at_price(base_cfg, mid, early_gap, early_tl, verbose=False, tee=False)
        if pmid is None:
            pmid = -1e9  # treat failure as non-profitable
        if tee:
            print(f"[Breakeven] Iter {k+1}: Price = {mid/1000:.2f} $/kg -> Profit = {pmid:.2f} $")
            
        tot_h2_mid = resmid['econ']['summary'].get('total_h2_produced', 0.0)
        if abs(pmid) < tol_profit and tot_h2_mid > 0.5:
            # Close enough to zero profit and non-degenerate
            lo, hi = mid, mid
            breakeven = mid
            break
        if pmid > 0 and tot_h2_mid > 0.5:
            hi = mid
        else:
            lo = mid
        if (hi - lo) < tol:
            breakeven = 0.5 * (lo + hi)
            break
    else:
        breakeven = 0.5 * (lo + hi)

    

    # Final tight solve at converged price for reporting artifacts
    cfg_final = deepcopy(base_cfg)
    cfg_final['prices']['h2_price_per_tonne'] = float(breakeven)
    cfg_final['run']['name'] = base_cfg.get('run', {}).get('name', 'breakeven_run') + f"_breakeven_{int(breakeven)/1000:.2f}_per_kg"
    # ensure unique run name including timestamp
    #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    #cfg_final['run']['name'] = f"{cfg_final['run']['name']}_{timestamp}"
    cfg_final['run']['mip_gap'] = final_gap
    cfg_final['run']['time_limit_sec'] = final_tl
    if tee is None:
        tee = bool(cfg_final.get('run', {}).get('tee', False))
    p_final, run_dir, results = _profit_at_price(cfg_final, breakeven, final_gap, final_tl, breakeven_found_flag = True, verbose=False, tee=tee)
    
    if results is None:
        print("[WARN] No results extracted from final breakeven solve.")
    return breakeven, results, run_dir


def find_breakeven_price(base_cfg, max_iter=20, tol_profit=1e4):
    lo, hi = 0.0, 20000.0
    def _profit_at(price):
        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault('prices',{})['h2_price_per_tonne'] = float(price)
        run_dir = run_single(cfg)
        econ = json.load(open(os.path.join(run_dir,'economic_summary.json')))
        return float(econ.get('profit', 0.0)), float(econ.get('total_h2_produced', 0.0)), run_dir
    p_hi, q_hi, rd_hi = _profit_at(hi)
    it=0
    while (p_hi<0.0 or q_hi<=0.0) and it< 8:
        lo=hi; hi*=2.0
        p_hi, q_hi, rd_hi = _profit_at(hi); it+=1
    best_dir = rd_hi
    for _ in range(max_iter):
        mid = 0.5*(lo+hi)
        p_mid, q_mid, rd_mid = _profit_at(mid)
        best_dir = rd_mid
        if abs(p_mid)<tol_profit and q_mid>0.0:
            return mid, best_dir
        if p_mid>=0.0 and q_mid>0.0:
            hi = mid
        else:
            lo = mid
    return 0.5*(lo+hi), best_dir
