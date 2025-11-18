import os, json
import pandas as pd
import numpy as np
import math

def _safe_csv(path, cols=None):
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols or [])
    df = pd.read_csv(path)
    if cols:
        for c in cols:
            if c not in df.columns: df[c]=np.nan
        df = df[cols]
    return df


def _calculate_lcoh_variants(econ, tot_h2_prod, tot_h2_exported):
    """
    Calculate 5 LCOH (Levelized Cost of Hydrogen) variants.

    Returns:
        dict with lcoh_export, lcoh_pipeline, lcoh_production, lcoh_with_ccs, lcoh_fully_loaded
    """
    # Extract costs from economic summary
    # Pipeline costs
    pipeline_costs = (
        econ.get('cost_h2_pipe_capex', 0.0) +
        econ.get('cost_h2_pipe_fixed_opex', 0.0) +
        econ.get('cost_h2_interconnection', 0.0) +
        econ.get('cost_h2_inlet_capex', 0.0) +
        econ.get('cost_h2_inlet_fixed_opex', 0.0) +
        econ.get('cost_h2_inlet_var_opex', 0.0)
    )

    # Production costs (SMR + site activation + feedstock)
    production_costs = (
        econ.get('cost_site_activation', 0.0) +
        econ.get('cost_smr_fixed', 0.0) +
        econ.get('cost_smr_var', 0.0) +
        econ.get('cost_feedstock_ch4', 0.0) +
        econ.get('cost_electricity', 0.0)
    )

    # CCS costs (capture + sequestration)
    ccs_costs = (
        econ.get('cost_co2_capture_factor', 0.0) +
        econ.get('cost_sequestration', 0.0)
    )

    # CH4 network costs
    ch4_network_costs = (
        econ.get('cost_ch4_pipe_capex', 0.0) +
        econ.get('cost_ch4_opex_var_tkm', 0.0) +
        econ.get('cost_ch4_interconnection', 0.0) +
        econ.get('cost_ch4_inlet_capex', 0.0) +
        econ.get('cost_ch4_inlet_var_opex', 0.0)
    )

    # Carbon penalty
    carbon_penalty = econ.get('carbon_penalty_uncaptured', 0.0)

    # Return requirement
    return_req = econ.get('return_requirement', 0.0)

    # Total system cost
    total_cost = econ.get('cost_total', 0.0) + return_req

    # 1. LCOH Export: Total cost per tonne H2 exported (at port)
    lcoh_export = total_cost / max(tot_h2_exported, 1e-9) if tot_h2_exported > 0 else np.inf

    # 2. LCOH Pipeline: H2 pipeline costs per tonne H2 produced
    lcoh_pipeline = pipeline_costs / max(tot_h2_prod, 1e-9) if tot_h2_prod > 0 else np.inf

    # 3. LCOH Production: Production costs (without CCS) per tonne H2 produced
    lcoh_production = production_costs / max(tot_h2_prod, 1e-9) if tot_h2_prod > 0 else np.inf

    # 4. LCOH with CCS: Production + CCS costs per tonne H2 produced
    lcoh_with_ccs = (production_costs + ccs_costs) / max(tot_h2_prod, 1e-9) if tot_h2_prod > 0 else np.inf

    # 5. LCOH Fully Loaded: All costs (production + CCS + H2 pipeline + CH4 network + carbon + return) per tonne H2 produced
    lcoh_fully_loaded = total_cost / max(tot_h2_prod, 1e-9) if tot_h2_prod > 0 else np.inf

    return {
        'lcoh_export_per_tonne': lcoh_export,
        'lcoh_pipeline_per_tonne': lcoh_pipeline,
        'lcoh_production_per_tonne': lcoh_production,
        'lcoh_with_ccs_per_tonne': lcoh_with_ccs,
        'lcoh_fully_loaded_per_tonne': lcoh_fully_loaded,
        # Also break out cost components for analysis
        'cost_production': production_costs,
        'cost_ccs': ccs_costs,
        'cost_h2_pipeline': pipeline_costs,
        'cost_ch4_pipeline': ch4_network_costs,
    }


def _calculate_cost_of_abatement(econ, tot_h2_prod, cfg_path=None):
    """
    Calculate cost of CO2 abatement ($/tonne CO2).

    Cost of abatement = (Total cost with CCS - Cost without CCS) / CO2 captured

    For this calculation:
    - CO2 captured = (CO2 per H2 * capture rate * H2 produced)
    - Cost without CCS = Total cost - CCS costs
    - Cost with CCS = Total cost

    Returns:
        float: Cost of abatement in $/tonne CO2
    """
    # CCS costs
    ccs_costs = (
        econ.get('cost_co2_capture_factor', 0.0) +
        econ.get('cost_sequestration', 0.0)
    )

    # Get capture rate and CO2 intensity from config or use defaults
    # Default: 9.9 kg CO2 per kg H2, 90% capture
    co2_per_h2_kg_per_kg = 9.9
    capture_rate = 0.90

    # Try to load from config if available
    if cfg_path and os.path.exists(cfg_path):
        try:
            import yaml
            with open(cfg_path, 'r') as f:
                cfg = yaml.safe_load(f)
                co2_per_h2_kg_per_kg = cfg.get('physics', {}).get('co2_per_h2_prod_kg_per_kg', 9.9)
                capture_rate = cfg.get('physics', {}).get('capture_rate', 0.90)
        except:
            pass

    # Calculate CO2 captured (tonnes)
    co2_captured = co2_per_h2_kg_per_kg * capture_rate * tot_h2_prod

    if co2_captured > 1e-9:
        cost_of_abatement = ccs_costs / co2_captured
    else:
        cost_of_abatement = np.inf

    return {
        'cost_of_abatement_per_tonne_co2': cost_of_abatement,
        'total_co2_captured_tonnes': co2_captured,
        'total_co2_emitted_tonnes': co2_per_h2_kg_per_kg * (1 - capture_rate) * tot_h2_prod,
    }


def _calculate_payback_period(econ, discount_rate=0.09, project_lifetime=30.0):
    """
    Calculate simple payback period using 9% discount rate.

    Payback period = Year when cumulative discounted cash flows turn positive

    Simple approach: Annual net cash flow = Revenue - Operating costs
                     Initial investment = Capex costs

    For H2 system:
    - Initial investment = All capex (H2 pipes, CH4 pipes, compression equipment, SMR fixed, site activation)
    - Annual revenue = All revenues (H2 sales, CH4 sales)
    - Annual opex = All operating costs (variable costs, opex, feedstock, electricity, CCS)

    Returns:
        float: Payback period in years (inf if never pays back)
    """
    # Extract revenues
    total_revenue = econ.get('revenue_total', 0.0)

    # Extract capex (one-time investment costs)
    capex = (
        econ.get('cost_site_activation', 0.0) +
        econ.get('cost_h2_pipe_capex', 0.0) +
        econ.get('cost_h2_inlet_capex', 0.0) +
        econ.get('cost_ch4_pipe_capex', 0.0) +
        econ.get('cost_ch4_inlet_capex', 0.0) + 
        econ.get('cost_h2_interconnection', 0.0) +
        econ.get('cost_ch4_interconnection', 0.0) + 
        econ.get('cost_smr_fixed', 0.0) + 
        econ.get('cost_co2_capture_factor', 0.0) 
        
        
    )

    # Extract opex (annual operating costs)
    fixed_opex = (
        
        
        econ.get('cost_h2_pipe_fixed_opex', 0.0) +
        econ.get('cost_h2_inlet_fixed_opex', 0.0) 
        
    )
    
    var_opex = (econ.get('cost_smr_var', 0.0) +
        econ.get('cost_sequestration', 0.0) +
        econ.get('cost_feedstock_ch4', 0.0) +
        econ.get('cost_h2_inlet_var_opex', 0.0) +
        econ.get('cost_ch4_opex_var_tkm', 0.0) +
        econ.get('cost_ch4_inlet_var_opex', 0.0) +
        econ.get('cost_electricity', 0.0) +
        econ.get('carbon_penalty_uncaptured', 0.0) 
        
    )
    
    opex = fixed_opex + var_opex
    # Annual net cash flow
    annual_net_cf = total_revenue - opex

    if annual_net_cf <= 0 or capex == 0:
        return np.inf
    
    # estimate total capex over project lifetime by calculating PV of annuity
    if discount_rate > 0:
        annuity_factor = (1 - (1 + discount_rate) ** -project_lifetime) / discount_rate
        capex_req = capex * annuity_factor
    else:
        capex_req = capex * project_lifetime
        return capex_req / annual_net_cf
        
    

    

    # Calculate payback using NPV formula
    # NPV = -Capex + sum_{t=1}^{n} (Net CF) / (1 + r)^t
    # Solve for when NPV = 0

    # Simplified: Use formula for perpetuity with initial investment
    # For annuity: PV = CF * [1 - (1+r)^-n] / r
    # Solve: Capex = CF * [1 - (1+r)^-n] / r
    # Rearrange: (1+r)^-n = 1 - (Capex * r / CF)
    # n = -ln(1 - Capex*r/CF) / ln(1+r)
    """""
    ratio = (capex * discount_rate) / annual_net_cf

    if ratio >= 1.0:
        return np.inf

    try:
        payback_years = -np.log(1 - ratio) / np.log(1 + discount_rate)
        return max(payback_years, 0.0)
    except:
        return np.inf
    """
    # The formula to find 'n' (payback period) is derived from the PV of an annuity formula:
    # PV = C * [ (1 - (1 + r)^-n) / r ]
    # We solve for n: n = -log(1 - (PV * r) / C) / log(1 + r)
    try:
        numerator = -math.log(1 - (capex_req * discount_rate) / annual_net_cf)
        denominator = math.log(1 + discount_rate)
        payback_period = numerator / denominator
        return max(payback_period, 0.0)
    
    except:
        return np.inf
    


def compute_all_metrics(run_dir, econ_summary=None, breakeven_per_tonne=None, cfg_path=None, cfg=None):
    """
    Compute comprehensive metrics for a scenario run.

    Includes:
    - SAMTs (System Average Minimum Tariff) for H2 and CH4
    - 5 LCOH variants
    - Cost of CO2 abatement
    - Payback period (9% discount)
    - All network statistics

    Args:
        run_dir: Path to run directory
        econ_summary: Optional pre-loaded economic summary dict
        breakeven_per_tonne: Optional breakeven H2 price
        cfg_path: Optional path to config file for reading capture rate, etc.

    Returns:
        dict: Comprehensive metrics dictionary
    """
    # Load economic summary
    econ_path = os.path.join(run_dir, 'economic_summary.json')
    if econ_summary is None:
        if os.path.exists(econ_path):
            with open(econ_path, 'r') as f:
                econ = json.load(f)
        else:
            econ = {}
    else:
        # If econ_summary is from extract_results, it's nested under 'summary'
        if 'summary' in econ_summary:
            econ = econ_summary['summary']
        else:
            econ = econ_summary

    # Load network CSVs
    h2 = _safe_csv(os.path.join(run_dir, 'h2_network.csv'))
    ch4 = _safe_csv(os.path.join(run_dir, 'ch4_network.csv'))
    prod = _safe_csv(os.path.join(run_dir, 'production_summary.csv'))

    """"
    # Basic network statistics
    tot_h2_len = float(h2['Length_km'].sum()) if 'Length_km' in h2.columns else 0.0
    tot_ch4_len = float(ch4['Length_km'].sum()) if 'Length_km' in ch4.columns else 0.0
    tot_h2_ship = float(h2['Flow_tonnes_yr'].sum()) if 'Flow_tonnes_yr' in h2.columns else 0.0
    tot_ch4_ship = float(ch4['Flow_tonnes_yr'].sum()) if 'Flow_tonnes_yr' in ch4.columns else 0.0
    tot_h2_prod = float(prod['H2_Produced_tonnes_yr'].sum()) if 'H2_Produced_tonnes_yr' in prod.columns else 0.0

    # Get H2 exported (from economic summary or infer from network)
    tot_h2_exported = float(econ.get('total_h2_shipped', tot_h2_ship))
    if 'h2_port_inbound_t' in econ and econ['h2_port_inbound_t'] > 0:
        tot_h2_exported = float(econ['h2_port_inbound_t'])

    # SAMT calculations (System Average Minimum Tariff)
    cost_h2_build = (
        econ.get('cost_h2_pipe_capex', 0.0) +
        econ.get('cost_h2_pipe_fixed_opex', 0.0)
    )
    cost_ch4_build = (
        econ.get('cost_ch4_pipe_capex', 0.0) +
        econ.get('cost_ch4_opex_var_tkm', 0.0)
    )

    samt_h2 = (cost_h2_build / (max(tot_h2_ship, 1e-9) * max(tot_h2_len, 1e-9))) if (tot_h2_ship > 0 and tot_h2_len > 0) else np.inf
    samt_ch4 = (cost_ch4_build / (max(tot_ch4_ship, 1e-9) * max(tot_ch4_len, 1e-9))) if (tot_ch4_ship > 0 and tot_ch4_len > 0) else np.inf

    # LCOH variants
    lcoh_metrics = _calculate_lcoh_variants(econ, tot_h2_prod, tot_h2_exported)

    # Cost of abatement
    abatement_metrics = _calculate_cost_of_abatement(econ, tot_h2_prod, cfg_path)

    # Payback period
    discount_rate = cfg['costs'].get('discount_rate', 0.09) if cfg is not None else 0.09
    project_lifetime = cfg['costs'].get('project_lifetime_years', 30.0) if cfg is not None else 30.0
    
    payback_years = _calculate_payback_period(econ, discount_rate=discount_rate, project_lifetime=project_lifetime)
    """
    
        
        
        
    discount_rate = cfg['costs'].get('discount_rate', 0.09) if cfg is not None else 0.09
    project_lifetime = cfg['costs'].get('project_lifetime_years', 30.0) if cfg is not None else 30.0
    payback_years = _calculate_payback_period(econ, discount_rate=discount_rate, project_lifetime=project_lifetime)

    # Extract capex (one-time investment costs)
    capex = (econ.get('cost_site_activation', 0.0) +
        econ.get('cost_h2_pipe_capex', 0.0) +
        econ.get('cost_h2_inlet_capex', 0.0) +
        econ.get('cost_ch4_pipe_capex', 0.0) +
        econ.get('cost_ch4_inlet_capex', 0.0) + 
        econ.get('cost_h2_interconnection', 0.0) +
        econ.get('cost_ch4_interconnection', 0.0) + 
        econ.get('cost_smr_fixed', 0.0) + 
        econ.get('cost_co2_capture_factor', 0.0)      
    )

    # Extract opex (annual operating costs)
    fixed_opex = (econ.get('cost_h2_pipe_fixed_opex', 0.0) +
        econ.get('cost_h2_inlet_fixed_opex', 0.0)
        
    )
    
    var_opex = (econ.get('cost_smr_var', 0.0) +
        econ.get('cost_sequestration', 0.0) +
        econ.get('cost_feedstock_ch4', 0.0) +
        econ.get('cost_h2_inlet_var_opex', 0.0) +
        econ.get('cost_ch4_opex_var_tkm', 0.0) +
        econ.get('cost_ch4_inlet_var_opex', 0.0) +
        econ.get('cost_electricity', 0.0) +
        econ.get('carbon_penalty_uncaptured', 0.0) 
        
    )
    
    # Compile comprehensive metrics
    
    metrics = {
        # Economic summary
        "profit": float(econ.get('profit', 0.0)),
        "revenue_total": float(econ.get('revenue_total', 0.0)),
        "revenue_h2": float(econ.get('revenue_h2', 0.0)),
        "revenue_ch4_domestic": float(econ.get('revenue_ch4_domestic', 0.0)),
        "revenue_ch4_bonny": float(econ.get('revenue_ch4_bonny', 0.0)),
        "cost_total": float(econ.get('cost_total', 0.0)),
        "capex_annualized": float(capex),
        "fixed_opex_annual": float(fixed_opex),
        "var_opex_annual": float(var_opex),

        # SAMTs
        "samt_h2_per_tonne_km": float(econ.get('samt_h2_per_tonne_km', 0.0)),      #samt_h2,
        "samt_ch4_per_tonne_km": float(econ.get('samt_ch4_per_tonne_km', 0.0)),            #samt_ch4,

        # LCOH variants (5 types)
        #**lcoh_metrics,
        "lcoh_production_per_tonne": float(econ.get('lcoh_prod', np.nan)),   #lcoh_metrics['lcoh_production_per_tonne'],
        "lcoh_pipeline_per_tonne": float(econ.get('lcoh_trans', np.nan)),     #lcoh_metrics['lcoh_pipeline_per_tonne'],
        "lcoh_fully_loaded_per_tonne": float(econ.get('lcoh_system', np.nan)),  #lcoh_metrics['lcoh_fully_loaded_per_tonne'],

        # Cost of abatement
        'cost_of_abatement_total': float(econ.get('co2_abatement_cost_total', 0.0)),   #abatement_metrics['cost_of_abatement_per_tonne_co2'],
        'total_co2_captured_tonnes': float(econ.get('co2_captured_tonnes', 0.0)),
        #'total_co2_emitted_tonnes': co2_per_h2_kg_per_kg * (1 - capture_rate) * tot_h2_prod,


        # Payback period
        "payback_years": payback_years,

        # Breakeven
        "h2_breakeven_per_tonne": float(breakeven_per_tonne) if breakeven_per_tonne is not None else np.nan,

        # Optimal port
        "optimal_h2_port_name": econ.get('h2_port_name', None),
        "optimal_h2_port_node_id": int(econ.get('h2_port_node_id', 0)) if econ.get('h2_port_node_id') is not None else None,

        # Production & capacity
        "total_h2_produced_tonnes_yr": float(econ.get('total_h2_produced', 0.0)), #if 'total_h2_produced' in econ else tot_h2_prod,
        "total_h2_exported_tonnes_yr": float(econ.get('total_h2_exported', 0.0)),      #tot_h2_exported,
        "total_h2_capacity_built": float(econ.get('total_h2_capacity', 0.0)),

        # Network statistics
        "total_h2_pipeline_length_km": float(econ.get('total_h2_pipeline_length_km', 0.0)),     #tot_h2_len,
        "total_ch4_pipeline_length_km":float(econ.get('total_ch4_pipeline_length_km', 0.0)),        #tot_ch4_len,
        "total_h2_network_throughput_tonnes_yr": float(econ.get('total_h2_shipped', 0.0)),       #tot_h2_ship,
        "total_ch4_network_throughput_tonnes_yr": float(econ.get('total_ch4_shipped', 0.0)),      #tot_ch4_ship,
        "total_ch4_to_bonny_tonnes_yr": float(econ.get('total_ch4_exported_bonny', 0.0)),

        # Pipe counts
        "n_h2_pipes_built": int(h2.shape[0]) if not h2.empty else 0,
        "n_ch4_pipes_built": int(ch4.shape[0]) if not ch4.empty else 0,

        # Site activation
        "n_sites_activated": int(econ.get('num_sites_activated', 0)),
        "n_h2_prod_sites": int(econ.get('num_h2_prod_sites', 0))
    }

    return metrics
