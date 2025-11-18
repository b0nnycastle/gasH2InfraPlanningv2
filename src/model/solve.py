import numpy as np
import pyomo.environ as pe
import os, json
import pandas as pd
from pyomo.opt import SolverFactory



def solve_model(m, run_cfg: dict, tee: bool=False):
    solver_name = run_cfg.get('solver', 'gurobi').lower()
    mip_gap = float(run_cfg.get('mip_gap', 0.05))
    timelimit = int(run_cfg.get('timelimit_s', 1800))
    threads = run_cfg.get('threads', 0)
    tee = bool(run_cfg.get('tee', False)) if tee is None else tee

    solver = pe.SolverFactory(solver_name)
    
    
    if solver_name.startswith('gurobi'):
        try:
            solver = pe.SolverFactory('gurobi')
            
            solver.options['MIPGap'] = mip_gap
            if timelimit is not None:
                solver.options['TimeLimit'] = timelimit
            if threads and threads>0:
                solver.options['Threads'] = threads
                
        except Exception:
            print("[WARN] Gurobi not found; falling back to CBC")
            solver_name = 'cbc'

    else:
        solver = pe.SolverFactory('cbc')
        solver.options['allowableGap'] = mip_gap
        solver.options['threads'] = threads if threads and threads>0 else 1

    results = solver.solve(m, tee=tee, timelimit=timelimit, load_solutions=True)
    
    status = str(results.solver.status)
    term = str(results.solver.termination_condition)
    bnd = getattr(results.solver, 'best_bound', None)
    obj = pe.value(m.OBJ) if m.OBJ.active else None
    
    info = {
        'solver': solver_name,
        'status': status,
        'termination': term,
        'best_bound': bnd,
        'objective': obj,
        'mip_gap': mip_gap,
        'time_limit_sec': timelimit,
        'threads': threads,
        'tee': tee,
     
    }
    if tee:
        print(f"Solver status: {results.solver.status}, termination: {results.solver.termination_condition}")
    return info


"""""
def solve_model(model, ctx, cfg, cand_h2, cand_ch4, run_dir):
    backend = cfg.get('solve', {}).get('backend', 'mock').lower()
    os.makedirs(run_dir, exist_ok=True)
    # write placeholder networks and production
    h2 = cand_h2.copy()
    ch4 = cand_ch4.copy()
    if 'From' not in h2.columns:
        h2['From']=[]; h2['To']=[]; h2['Length_km']=[]
    h2['Flow_tonnes_yr'] = 0.0
    ch4['Flow_tonnes_yr']= 0.0
    h2.to_csv(os.path.join(run_dir,'h2_network.csv'), index=False)
    ch4.to_csv(os.path.join(run_dir,'ch4_network.csv'), index=False)
    # production summary
    sites = model.SITES if hasattr(model,'SITES') else []
    prod = pd.DataFrame([{'Site_ID': i, 'Site_Name': f'site_{i}','H2_Produced_tonnes_yr':0.0} for i in sites])
    prod.to_csv(os.path.join(run_dir,'production_summary.csv'), index=False)

    results = {"status": "ok", "termination": backend}
    with open(os.path.join(run_dir,'solver_results.json'),'w') as f:
        json.dump(results, f, indent=2)
    return results
"""