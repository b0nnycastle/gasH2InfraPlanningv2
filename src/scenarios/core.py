from copy import deepcopy
import os, time, json

from ..model.extract import extract_results
from ..io.loaders import load_inputs
from ..topo.knn_pruner import BalancedKNNGreedy
from ..model.builders import build_model
from ..model.solve import solve_model
from ..io.writers import write_artifacts_bundle, ensure_dir, safe_json
from ..utils.ids import make_run_dir
from ..viz import maps, charts
import datetime as dt


def _timestamp():
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")



def _build_candidates(data, cfg):
    node_coords = dict(
        zip(
            data.nodes_df['NodeID'].astype(int),
            zip(data.nodes_df['Latitude'], data.nodes_df['Longitude'])
        )
    )

    topo = cfg['topology']
    # H2 pruning
    pruner_h2 = BalancedKNNGreedy(
        max_dist=topo['max_dist_km'],
        k_out=topo['k_out'],
        k_in=topo['k_in'],
        ports=set(data.ports_df['NodeID'].astype(int)),
        sites=set(data.sites_df['NodeID'].astype(int)),
        ensure_port_reachability=topo.get('ensure_port_reachability', True),
        k_site2port=topo.get('k_site2port', 1),
        k_port2site=topo.get('k_port2site', topo['k_in']),
        node_coords=node_coords,
        synthesize_missing_edges=topo.get('synthesize_missing_edges', True)
    )
    cand_h2 = pruner_h2.balanced_knn_greedy(data.pipe_h2_df)

    # CH4 pruning – always allow port reachability (Bonny)
    pruner_ch4 = BalancedKNNGreedy(
        max_dist=topo['max_dist_km'],
        k_out=topo['k_out'],
        k_in=topo['k_in'],
        ports=set(data.ports_df['NodeID'].astype(int)),
        sites=set(data.sites_df['NodeID'].astype(int)),
        ensure_port_reachability=True,
        k_site2port=1,
        k_port2site=topo['k_in'],
        node_coords=node_coords,
        synthesize_missing_edges=True
    )
    cand_ch4 = pruner_ch4.balanced_knn_greedy(data.pipe_ch4_df)

    return cand_h2, cand_ch4

    


def run_single(cfg: dict, tee: bool=None, return_results: bool = False, breakeven_found_flag:bool=False, is_scenario_suite: bool = False, verbose: bool = True):     
    """Single run (baseline or any one configuration).
    Returns:
        - run_dir (str) if return_results is False
        - (run_dir (str), results (dict)) if return_results is True
    """
    cfg_local = deepcopy(cfg)
    run_name = cfg_local['run']['name']
    export_price = cfg_local['prices'].get('ch4_bonny_price_per_mmbtu', 4.0)
    carbon_price = cfg_local['prices'].get('carbon_price_per_tonne', 0.0)
    feed_stock_price = cfg_local['prices'].get('ch4_price_per_mmbtu', 1.10)
    domestic_price = cfg_local['prices'].get('ch4_dom_price_per_mmbtu', 2.42)
    
    if not is_scenario_suite:
        os.makedirs(f"results/breakeven_ep_{export_price}_fsp_{feed_stock_price}_cp_{carbon_price}", exist_ok=True)
    
        run_dir = os.path.join(f"results/breakeven_ep_{export_price}_fsp_{feed_stock_price}_cp_{carbon_price}", f"{run_name}_{_timestamp()}")
        
    else:
        #run_dir = make_run_dir(cfg['run'].get('base_run_dir', 'results/scenario_suite_runs'), run_name)
        run_dir = make_run_dir(run_name=run_name)

    
    data = load_inputs(run_dir)
    
    cand_h2, cand_ch4 = _build_candidates(data, cfg_local)
    
    ensure_dir(os.path.join(run_dir, "candidates"))
    ensure_dir(os.path.join(run_dir, "inputs"))
    ensure_dir(os.path.join(run_dir, "charts"))
    ensure_dir(os.path.join(run_dir, "maps"))
    
    cand_h2.to_csv(os.path.join(run_dir, "candidates", "h2_candidates.csv"), index=False)
    cand_ch4.to_csv(os.path.join(run_dir, "candidates", "ch4_candidates.csv"), index=False)
    
    #cand_h2.to_csv(os.path.join(run_dir,'inputs','pipe_h2_candidates_pruned.csv'), index=False)
    #cand_ch4.to_csv(os.path.join(run_dir,'inputs','pipe_ch4_candidates_pruned.csv'), index=False)
    

    # 3) Build model + constraints
    model, ctx = build_model(data, cand_h2, cand_ch4, cfg_local)
    
   


    #cfg_local = deepcopy(cfg)
    
    if tee is None:
        tee = bool(cfg_local.get('run', {}).get('tee', False))
    
    # 4) Solve 
    
    solver_info = solve_model(model, cfg_local.get('run', {}), tee=tee)

    # 5) Economics & exports
    out = extract_results(model, data, cand_h2, cand_ch4, cfg_local, ctx)
    
    #econ = out.get('summary', {})
    
    # Always write a canonical JSON; avoid DataFrame/NumPy serialization issues
    ensure_dir(os.path.join(run_dir, "results"))
    econ_json_path = os.path.join(run_dir, "economic_summary.json")
    with open(econ_json_path, "w") as f:
        json.dump(safe_json(out), f, indent=2)
    
    if out is None:
        # print a warning and return empty results
        print("[WARN] No results extracted from model. (run_single, failed to create directory name from config)")
        out = {}
    if run_dir is None:
        print("[WARN] No results extracted from model. (run_single, extract_results returned None)")    
    
    # Bundle writer (additional artifacts)
    try:
        write_artifacts_bundle(run_dir, cfg_local, data, cand_h2, cand_ch4, out, solver_info)
    except Exception as e:
        print(f"[WARN] write_artifacts_bundle failed: {e}")
        
    # 5) Persist artifacts & figures
    #write_artifacts_bundle(run_dir, cfg_local, data, cand_h2, cand_ch4, out, solver_info)
    
    if return_results:
       

        # Always return results when requested
        return run_dir, {'econ': out, 'solver': solver_info}
    
    if breakeven_found_flag:
        return run_dir, {'econ': out, 'solver': solver_info}

    else:
        return run_dir