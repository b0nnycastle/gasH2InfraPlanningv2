import os, json, copy
import numpy as np
from time import time
from typing import Any, Dict, Tuple, Optional, Union
from copy import deepcopy
import uuid
import pandas as pd
from ..io.load_yaml import load_yaml
from ..io.writers import write_artifacts_bundle, ensure_dir
from ..io.loaders import load_inputs
from .space import build_grid, build_mc, build_lhs, build_risk
from .core import run_single
from .breakeven import run_breakeven     
from ..metrics.compute import compute_all_metrics
from ..viz import maps, charts
from .utils import deep_update, write_manifest, append_summary_row
from ..topo.knn_pruner import BalancedKNNGreedy
from ..model.builders import build_model
from ..model.solve import solve_model
from ..model.extract import extract_results
from ..viz import maps, charts, distributions, spider, bars, style
from ..qa.checks import run_qa
from ..utils.ids import make_run_dir



def _scenario_id():
    return time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]

def _merge(base_cfg, delta):
    cfg = copy.deepcopy(base_cfg)
    deep_update(cfg, delta)
    return cfg

def _normalize_cfg(cfg_or_yaml: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Accept a YAML filepath or a dict; return a deep-copied config dict."""
    if isinstance(cfg_or_yaml, str):
        cfg = load_yaml(cfg_or_yaml)
    else:
        cfg = deepcopy(cfg_or_yaml)
    # Ensure essential sections exist
    cfg.setdefault('run', {}).setdefault('name', 'nigeria_h2_run')
    cfg.setdefault('topology', {})
    cfg.setdefault('prices', {})
    cfg.setdefault('solve', {})
    cfg.setdefault('options', {})
    return cfg


def _safe_mkdir(p): os.makedirs(p, exist_ok=True)

def _safe_num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except: return np.nan

def _safe_delta(new, base):
    a = _safe_num(new); b = _safe_num(base)
    if np.isnan(a) and np.isnan(b): return np.nan
    if np.isnan(a): return np.nan
    if np.isnan(b): return np.nan
    return a - b



def _collect_core_metrics(e):
    # core subset used for deltas/plots; extend as needed
    keys = [
        'profit','revenue_total','revenue_h2','revenue_ch4_domestic','revenue_ch4_bonny',
        'cost_total','cost_h2_pipe_capex','cost_h2_pipe_fixed_opex','cost_ch4_pipe_capex',
        'total_h2_produced','total_h2_shipped','total_ch4_shipped',
        'total_h2_pipeline_length_km','total_ch4_pipeline_length_km',
        'lcot_h2_per_tonne_km_avg','lcot_ch4_per_tonne_km_avg','samt_h2_per_tonne_km','samt_ch4_per_tonne_km'
    ]
    out = {}
    for k in keys:
        v = e.get(k, None)
        if v is None: out[k] = np.nan
        else:
            vv = _safe_num(v)
            out[k] = vv
    return out



def _ensure_run_dir(r):
    """Return a path string whether r is a str or (run_dir, results)."""
    if isinstance(r, str):
        return r
    if isinstance(r, (list, tuple)) and len(r) >= 1 and isinstance(r[0], str):
        return r[0]
    raise TypeError(f"Expected run_dir str or (run_dir, results), got: {type(r)}")



def _build_candidates(data, cfg, ensure_port_reachability_h2: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Balanced-kNN pruning for H2 & CH4 (v2 semantics), with optional reachability synthesis."""
    run_dir = cfg['run']['name']  # only used for logging; saving is done by caller
    k_out = int(cfg['topology'].get('k_out', 25))
    k_in  = int(cfg['topology'].get('k_in', 25))
    maxd  = float(cfg['topology'].get('max_dist_km', 650))
    ensure_port_reachability = bool(cfg['topology'].get('ensure_port_reachability', True))
    k_site2port = int(cfg['topology'].get('k_site2port', 1))
    k_port2site = int(cfg['topology'].get('k_port2site', k_in))
    synth = bool(cfg['topology'].get('synthesize_missing_edges', True))

    node_coords = dict(zip(
        data.nodes_df['NodeID'].astype(int),
        zip(data.nodes_df['Latitude'], data.nodes_df['Longitude'])
    ))

    # H2 candidates
    pruner_h2 = BalancedKNNGreedy(
        max_dist=maxd, k_out=k_out, k_in=k_in,
        ports=set(data.ports_df['NodeID'].astype(int)),
        sites=set(data.sites_df['NodeID'].astype(int)),
        ensure_port_reachability=ensure_port_reachability and ensure_port_reachability_h2,
        k_site2port=k_site2port, k_port2site=k_port2site,
        node_coords=node_coords, synthesize_missing_edges=synth
    )
    cand_h2 = pruner_h2.balanced_knn_greedy(data.pipe_h2_df)
    

    # CH4 candidates (always ensure Bonny reachable)
    pruner_ch4 = BalancedKNNGreedy(
        max_dist=maxd, k_out=k_out, k_in=k_in,
        ports=set(data.ports_df['NodeID'].astype(int)),
        sites=set(data.sites_df['NodeID'].astype(int)),
        ensure_port_reachability=True,     # CH4: enforce reachability to ports (Bonny)
        k_site2port=1, k_port2site=k_in,
        node_coords=node_coords, synthesize_missing_edges=True
    )
    cand_ch4 = pruner_ch4.balanced_knn_greedy(data.pipe_ch4_df)

    return cand_h2.reset_index(drop=True), cand_ch4.reset_index(drop=True)

def _run_once(cfg: Dict[str, Any]) -> str:
    """
    v2-style single run: load data -> prune -> build -> solve -> extract -> artifacts & plots.
    Returns run_dir.
    """
    run_dir = make_run_dir(cfg['run']['name'])
    #assert run_dir is not None, "Run directory could not be created."
    #print(run_dir)
    data = load_inputs(run_dir)
    #assert data is not None, "Input data could not be loaded."
    #print("I get here. Input data is:")
    #print(data.nodes_df)
    #print(data.existing_pipelines_gdf)
    #assert data is not None, "Input data could not be loaded for breakeven run."
    assert data.existing_pipelines_gdf is not None, "existing_pipelines_gdf could not be loaded for run_once. see runner.py."
   
    
        
    cfg_local = deepcopy(cfg)

    # Build candidate edges with balanced-kNN pruning (keeps indices 0..n-1)
    cand_h2, cand_ch4 = _build_candidates(data, cfg_local, ensure_port_reachability_h2=cfg_local['topology'].get('ensure_port_reachability', True))

    # Persist candidates for traceability
    if not cfg_local['run']['name'].startswith('breakeven'):
        if not cfg_local['scenarios']['compute_breakeven']:
                
            (os.makedirs(f"{run_dir}/candidates", exist_ok=True))
            cand_h2.to_csv(f"{run_dir}/candidates/h2_candidates.csv", index=False)
            cand_ch4.to_csv(f"{run_dir}/candidates/ch4_candidates.csv", index=False)

    # Build & solve
    model, ctx = build_model(data, cand_h2, cand_ch4, cfg)
    results = solve_model(model, cfg_local['run'])

    # Extract summary & KPIs
    econ = extract_results(model, data, cand_h2, cand_ch4, cfg_local, ctx)
    

    # QA + artifacts bundle
    try:
        run_qa(model, data, econ, cfg_local)
    except Exception:
        pass
    write_artifacts_bundle(run_dir, cfg_local, data, cand_h2, cand_ch4, econ, results)
    ensure_dir(os.path.join(run_dir, "maps"))
    ensure_dir(os.path.join(run_dir, "charts"))
    ensure_dir(os.path.join(run_dir, "figures"))
    # Visuals
    try:
        maps.make_network_map(run_dir, data, econ)
        maps.make_network_map_static(run_dir, data, econ)   # optional static map
        charts.make_economic_waterfall(run_dir, econ)
        charts.make_pipeline_bars(run_dir, econ)
        
        
    except Exception:
        pass

    print(f"Run complete: {run_dir}")
    return run_dir



"""""
def run_scenario(baseline_yaml: str):
    cfg = load_yaml(baseline_yaml)
    p = cfg.get('prices',{}).get('h2_price_per_tonne', None)
    if p is None and cfg.get('scenarios',{}).get('compute_breakeven', False):
        be, rd = find_breakeven_price(cfg)
        return rd
    run_dir = run_single(cfg)
    econ = json.load(open(os.path.join(run_dir,'economic_summary.json')))
    metrics = compute_all_metrics(run_dir, econ_summary=econ, breakeven_per_tonne=None)
    with open(os.path.join(run_dir,'metrics.json'),'w') as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame([metrics]).to_csv(os.path.join(run_dir,'metrics.csv'), index=False)
"""



def run_scenario(cfg_or_yaml: Union[str, Dict[str, Any]]) -> str:
    """
    Unified entry point:
      - If given a YAML path, loads it; if dict, uses it directly.
      - If prices.h2_price_per_tonne is None (or scenarios.compute_breakeven true),
        runs breakeven (bracket + bisection) using v4 core.run_single under the hood.
      - Else runs the v2-style single run (_run_once).
    Returns run_dir.
    """
    cfg = _normalize_cfg(cfg_or_yaml)

    # Breakeven trigger: explicit flag OR null H2 price
    want_be = cfg.get('scenarios', {}).get('compute_breakeven', False)
    p = cfg.get('prices', {}).get('h2_price_per_tonne', None)
    if want_be or p is None:
        # run_breakeven() repeatedly calls core.run_single(cfg) with price overrides
        be_price, results, run_dir = run_breakeven(cfg)
        #print(f"Breakeven run complete: {run_dir}")
        
        assert run_dir is not None, "Breakeven run did not produce a valid run directory. check runner.py run_scenario."
        
        data = load_inputs(run_dir)
        # sanity check
        assert data is not None, "Input data could not be loaded for breakeven run."
        assert data.existing_pipelines_gdf is not None, "existing_pipelines_gdf could not be loaded for breakeven run."
        
        cfg_local = deepcopy(cfg)
        cfg_local['prices']['h2_price_per_tonne'] = be_price

        # Build candidate edges with balanced-kNN pruning (keeps indices 0..n-1)
        cand_h2, cand_ch4 = _build_candidates(data, cfg_local, ensure_port_reachability_h2=cfg_local['topology'].get('ensure_port_reachability', True))

        # Persist candidates for traceability
        
                    
        (os.makedirs(f"{run_dir}/candidates", exist_ok=True))
        cand_h2.to_csv(f"{run_dir}/candidates/h2_candidates.csv", index=False)
        cand_ch4.to_csv(f"{run_dir}/candidates/ch4_candidates.csv", index=False)

        # Build & solve
        model, ctx = build_model(data, cand_h2, cand_ch4, cfg)
        results = solve_model(model, cfg_local['run'])

        # Extract summary & KPIs
        econ = extract_results(model, data, cand_h2, cand_ch4, cfg_local, ctx)
        

        # QA + artifacts bundle
        try:
            run_qa(model, data, econ, cfg_local)
        except Exception:
            pass
        write_artifacts_bundle(run_dir, cfg_local, data, cand_h2, cand_ch4, econ, results)
        ensure_dir(os.path.join(run_dir, "maps"))
        ensure_dir(os.path.join(run_dir, "charts"))
        ensure_dir(os.path.join(run_dir, "figures"))
        # Visuals
        try:
            maps.make_network_map(run_dir, data, econ)
            maps.make_network_map_static(run_dir, data, econ)   # optional static map
            charts.make_economic_waterfall(run_dir, econ)
            charts.make_pipeline_bars(run_dir, econ)
            
            
        except Exception:
            pass

        #print(f"Run complete: {run_dir}")
        
        """""
        data = load_inputs(run_dir)
        
        #run_dir = _run_once(cfg_final)
        
        results['breakeven'] = {}
        results['breakeven']['h2_price_per_tonne'] = be_price
        results['breakeven']['profit'] = results['econ']['summary']['profit']
        #results['breakeven']['h2_price_per_tonne'] = int(breakeven)
        #results['breakeven']['profit_at_breakeven'] = p_final
    
        
        # add breakeven run dir as subdir
        
        results['breakeven']['run_dir'] = run_dir
        base_dir = os.path.dirname(run_dir)
    
        (os.makedirs(run_dir, exist_ok=True))
        
        
        
        # Load economic summary and add it to results under 'summary' key
        #with open(os.path.join(base_dir, 'economic_summary.json'), 'r') as f:
            #econ_summary = json.load(f)
            #results['breakeven']['summary'] = econ_summary
            #json.dump(results, open(os.path.join(run_dir, 'breakeven_results.json'), 'w'),
            #indent=4)
            
        
        try:
            # Write metrics.json/csv for consistency with v4
            metrics = {
                'breakeven_h2_price_per_tonne': be_price,
                'profit_at_breakeven': results['econ']['summary']['profit'],
                **(results.get('econ', {}) or {})
            }
            with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
                json.dump(metrics, f, indent=2)
            pd.DataFrame([metrics]).to_csv(os.path.join(run_dir, 'metrics.csv'), index=False)
        except Exception:
            pass
    


        # Visuals - safely get econ summary from results
        econ = results['econ']
        
        cand_h2 = data.pipe_h2_df
        cand_ch4 = data.pipe_ch4_df
        
        write_artifacts_bundle(run_dir, cfg, data, cand_h2, cand_ch4, econ, results)
        ensure_dir(os.path.join(run_dir, "maps"))
        ensure_dir(os.path.join(run_dir, "charts"))
        ensure_dir(os.path.join(run_dir, "figures"))
        # Visuals
        try:
            maps.make_network_map(run_dir, data, econ)
            maps.make_network_map_static(run_dir, data, econ)   # optional static map
            charts.make_economic_waterfall(run_dir, econ)
            charts.make_pipeline_bars(run_dir, econ)
            
            
        except Exception:
            pass
    

        # assert that file paths are created for maps and charts
        ensure_dir(os.path.join(run_dir, "maps"))
        ensure_dir(os.path.join(run_dir, "charts"))
        ensure_dir(os.path.join(run_dir, "figures"))
        try:
            # optional static map
            charts.make_pipeline_bars(run_dir, econ)
            maps.make_network_map(run_dir, data, econ)
            maps.make_network_map_static(run_dir, data, econ) 
        except Exception as e:
            print(f"[WARN] Breakeven visualization failed: {e}")
        """""

        return run_dir

    # Otherwise, do a single fixed-price run (v2 flow)
    return _run_once(cfg)




# Optional explicit file-based wrapper if other code expects it:
def run_scenario_file(baseline_yaml: str) -> str:
    return run_scenario(baseline_yaml)





def run_suite(baseline_yaml: str, sweep_yaml=None, mc_yaml=None, lhs_yaml=None, risk_yaml=None, n_samples=None, include_breakeven: bool = False, parallel=False) -> str:
    base_cfg = load_yaml(baseline_yaml)
    base_run_dir, base_results = run_single(base_cfg, tee=bool(base_cfg.get('run', {}).get('tee', False)), return_results=True, is_scenario_suite=True)
    base_econ = base_results.get('econ', {})
    
    
    #collect_base_metrics = _collect_core_metrics(base_econ)
    
    
    
    
    base_run_dir = _ensure_run_dir(base_run_dir)
    
    suite_root = os.path.join(base_run_dir, 'scenarios')
    _safe_mkdir(suite_root); _safe_mkdir(os.path.join(suite_root, '_figs'))
    
    with open(os.path.join(base_run_dir, 'economic_summary.json')) as f:
        base_econ = json.load(f)
    
    #:
    
    if include_breakeven or (base_cfg.get('scenarios', {}).get('compute_breakeven', False)
                             and (base_cfg['h2_price_per_tonne'] == "null" or base_cfg['h2_price_per_tonne'] is None)):
        be_price, _, _ = run_breakeven(base_cfg)
    else:
        be_price = None
        
    base_metrics = compute_all_metrics(base_run_dir, econ_summary=base_econ, breakeven_per_tonne=be_price)
        

        
    rows = []
    rows.append({'scenario':'baseline', **base_metrics})

    deltas = []
    if sweep_yaml:
        sweep_spec = load_yaml(sweep_yaml)
        deltas += build_grid(base_cfg, sweep_spec)
    if mc_yaml:
        mc_spec = load_yaml(mc_yaml)
        deltas += build_mc(base_cfg, mc_spec, n_samples=mc_spec.get('mc',{}).get('n_samples', (n_samples or 100)))
        
    if lhs_yaml:
        lhs_spec = load_yaml(lhs_yaml)
        deltas += build_lhs(base_cfg, lhs_spec, n_samples=n_samples or lhs_spec.get('n_samples', 200))

    if risk_yaml:
        risk_spec = load_yaml(risk_yaml)
        deltas += build_risk(base_cfg, risk_spec)
        
    
    for d in deltas:
        cfg = _merge(base_cfg, d)
        run_dir = run_single(cfg, return_results=False, is_scenario_suite=True)
        run_dir = _ensure_run_dir(run_dir)
        econ = json.load(open(os.path.join(run_dir,'economic_summary.json')))
        #print(f"Loaded economic summary from {run_dir} for scenario suite aggregation.")
        metrics = compute_all_metrics(run_dir, econ_summary=econ, breakeven_per_tonne=None, cfg=cfg)
        rel = {}
        for k, v in metrics.items():
            bv = base_metrics.get(k, None)
            if isinstance(v,(int,float)) and isinstance(bv,(int,float)) and abs(bv)>1e-12:
                v = _safe_num(v)
                bv = _safe_num(bv)
                if np.isnan(v) or np.isnan(bv):
                    rel[k+'_rel'] = np.nan
                    rel[k+'_delta'] = np.nan
                else:
                
                    rel[k+'_rel'] = v / bv
                    rel[k+'_delta'] = v - bv
        rows.append({'scenario': cfg.get('name','scenario'), **d, **metrics, **rel})
        
 
 
    os.makedirs(os.path.join(base_run_dir, 'results', 'scenarios'), exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(base_run_dir, 'results', 'scenarios', '_summary.csv'), index=False)
    
    # find any infinite values and replace with nan
    summary.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    
    # Suite-level plots
    try:
        from ..viz.bars import plot_suite_bars
        from ..viz.spider import plot_spider
        from ..viz.distributions import plot_mc_distributions
        plot_suite_bars(summary, save_path=base_run_dir+'/scenarios/_figs/suite_bars.png')
        plot_spider(summary, baseline_row=summary.iloc[0], save_path=base_run_dir+'/scenarios/_figs/sensitivity_spider.png')
        if mc_yaml:
            plot_mc_distributions(summary, save_prefix=base_run_dir+'/scenarios/_figs/mc_')
    except Exception as e:
        print(f"[WARN] suite plotting skipped: {e}")
        
    return base_run_dir


"""


def run_suite(baseline_yaml: str, sweep_yaml: str=None, mc_yaml: str=None, lhs_yaml: str=None, n_samples:int=10, include_breakeven: bool = False, tee:bool=False, parallel:bool=False) -> str:
    base_cfg = load_yaml(baseline_yaml)
    
    if include_breakeven or (base_cfg.get('scenarios', {}).get('compute_breakeven', False)
                             and (base_cfg['h2_price_per_tonne'] == "null" or base_cfg['h2_price_per_tonne'] is None)):
        be_price, _, _ = run_breakeven(base_cfg)
        #base_cfg['prices']['h2_price_per_tonne'] = be_price
    else:
        be_price = None
        
    
    base_rd, base_results = run_single(base_cfg, tee=tee, return_results=True, is_scenario_suite=True)
    base_econ = base_results.get('econ', {})['summary']
    base_metrics = _collect_core_metrics(base_econ)

    suite_root = os.path.join(base_rd, 'scenarios')
    _safe_mkdir(suite_root); _safe_mkdir(os.path.join(suite_root, '_figs'))

    rows = []
    # ---- One-at-a-time sweep ----
    if sweep_yaml:
        sweep = load_yaml(sweep_yaml)  # dict of {path: [values]}
        for kpath, values in sweep.items():
            for v in values:
                cfg = deepcopy(base_cfg)
                # set value given "dot.path" (e.g., prices.h2_price_per_tonne)
                d = cfg
                keys = kpath.split('.')
                for kk in keys[:-1]:
                    d = d.setdefault(kk, {})
                d[keys[-1]] = v
                rd, results = run_single(cfg, tee=tee, return_results=True, is_scenario_suite=True)
                econ = results.get('econ', {})['summary']
                met = _collect_core_metrics(econ)
                delta = {f"delta_{k}": _safe_delta(met[k], base_metrics.get(k, np.nan)) for k in met}
                row = {'scenario':'sweep', 'param':kpath, 'value':v, 'run_dir':rd}
                row.update(met); row.update(delta)
                rows.append(row)

    # ---- Monte Carlo ----
    if mc_yaml and n_samples>0:
        spec = load_yaml(mc_yaml)
        # Build samples
        samples = []
        rng = np.random.default_rng(spec.get('seed', 1234))
        for _ in range(n_samples):
            cfg = deepcopy(base_cfg)
            for kpath, dist in spec.get('distributions', {}).items():
                if dist['type'] == 'uniform':
                    s = rng.uniform(dist['low'], dist['high'])
                elif dist['type'] == 'normal':
                    s = rng.normal(dist['mean'], dist['std'])
                else:
                    continue
                d = cfg
                keys = kpath.split('.')
                for kk in keys[:-1]:
                    d = d.setdefault(kk, {})
                d[keys[-1]] = float(s)
            samples.append(cfg)

        for idx, cfg in enumerate(samples):
            rd, results = run_single(cfg, tee=False, return_results=True, is_scenario_suite=True)
            econ = results.get('econ', {})['summary']
            met = _collect_core_metrics(econ)
            delta = {f"delta_{k}": _safe_delta(met[k], base_metrics.get(k, np.nan)) for k in met}
            row = {'scenario':'mc', 'sample':idx, 'run_dir':rd}
            row.update(met); row.update(delta)
            rows.append(row)

    # ---- LHS (optional) ----
    if lhs_yaml and n_samples>0:
        # If you already have a sampler in `src/scenarios/uq.py`, call it here similarly to MC.
        pass

    # Save aggregated results and plots
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(suite_root, '_summary.csv'), index=False)

        # --- Plots (simple, robust) ---
        try:
            import matplotlib
            matplotlib.use('Agg')  # non-interactive
            import matplotlib.pyplot as plt

            # 1) Bars of mean delta for key KPIs
            kpis = ['profit','total_h2_produced','total_ch4_shipped','total_h2_pipeline_length_km','total_ch4_pipeline_length_km']
            dcols = [f"delta_{k}" for k in kpis if f"delta_{k}" in df.columns]
            if dcols:
                mean_deltas = df[dcols].apply(np.nanmean).rename(lambda s: s.replace('delta_',''))
                fig = plt.figure()
                mean_deltas.plot(kind='bar')
                plt.title('Scenario mean Δ vs baseline')
                plt.tight_layout()
                fig.savefig(os.path.join(suite_root, '_figs', 'suite_bars.png'))
                plt.close(fig)

            # 2) MC histograms (if any mc rows)
            if 'scenario' in df.columns and (df['scenario']=='mc').any():
                mcf = df[df['scenario']=='mc']
                for k in ['profit','total_h2_produced','total_ch4_shipped']:
                    if k in mcf.columns:
                        vals = mcf[k].to_numpy(dtype=float)
                        vals = vals[np.isfinite(vals)]
                        if vals.size:
                            fig = plt.figure()
                            plt.hist(vals, bins=30)
                            plt.title(f'MC distribution: {k}')
                            plt.tight_layout()
                            fig.savefig(os.path.join(suite_root, '_figs', f'mc_hist_{k}.png'))
                            plt.close(fig)
        except Exception as e:
            print(f"[WARN] suite plotting skipped: {e}")
    
    return base_rd
"""