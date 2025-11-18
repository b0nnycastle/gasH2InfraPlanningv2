import numpy as np
import json, os
import pandas as pd
import pyomo.environ as pe
import geopandas as gpd
from shapely.geometry import LineString



def _safe_del(m, name: str):
    if hasattr(m, name):
        try:
            m.del_component(getattr(m, name))
        except Exception:
            pass


def dollars_per_tonne_from_per_mmbtu(price_mmbtu, heat_mj_per_kg, mj_per_mmbtu):
    return price_mmbtu * ((heat_mj_per_kg * 1000.0) / mj_per_mmbtu)


def add_economics(m, data, cand_h2, cand_ch4, ctx, cfg):
    
        
    prices = cfg['prices']; costs = cfg['costs']; phys = cfg['physics']; opt = cfg['options']
    
    tonnes_ch4_per_tonne_h2 = phys.get('smr_gas_requirement_tonnes_per_tonne_h2', 3.0) + phys.get('ccs_gas_requirement_tonnes_per_tonne_h2', 0.68) + phys.get('h2_inlet_compression_var_gas_requirement_tonnes_per_tonne_h2', 0.144) + phys.get('other_utility_gas_tonnes_per_tonne_h2', 0.362)
    ch4_feedstock_for_h2 = tonnes_ch4_per_tonne_h2 * sum(m.Mprod[i] for i in m.SITES)
    
    ch4_feedstock_for_ch4_comp = phys.get('ch4_inlet_compression_var_gas_requirement_tonnes_per_tonne_ch4', 0.0028) * sum(m.ShipCH4[p] for i in m.SITES for p in ctx.ch4_pipes_out.get(int(i), []) )
    
    ch4_feedstock_consumed = ch4_feedstock_for_h2 + ch4_feedstock_for_ch4_comp
    
    ch4_comp_electricity_use = phys.get('ch4_inlet_compression_var_electricity_use_kwh_per_tonne_ch4', 7.2) * sum(m.ShipCH4[p] for i in m.SITES for p in ctx.ch4_pipes_out.get(int(i), []) )
    
    h2_comp_electricity_use = phys.get('h2_inlet_compression_var_electricity_use_kwh_per_tonne_h2', 700.0) * sum(m.ShipH2[p] for j in m.SITES for p in ctx.h2_pipes_out.get(int(j), []) )

    price_dom_t = dollars_per_tonne_from_per_mmbtu(prices['ch4_dom_price_per_mmbtu'],
                                                   phys['ch4_heat_mj_per_kg'], phys['mj_per_mmbtu'])
    price_bonny_t = dollars_per_tonne_from_per_mmbtu(prices['ch4_bonny_price_per_mmbtu'],
                                                     phys['ch4_heat_mj_per_kg'], phys['mj_per_mmbtu'])
    feed_ch4_t = dollars_per_tonne_from_per_mmbtu(prices.get('ch4_price_per_mmbtu', 2.42),
                                                  phys['ch4_heat_mj_per_kg'], phys['mj_per_mmbtu'])

    bonny_candidates = data.ports_df.loc[data.ports_df['Catalog ID'].astype(str).str.contains('bonny', case=False, na=False), 'NodeID'].tolist()
    bonny_id = int(bonny_candidates[0]) if bonny_candidates else int(data.ports_df.iloc[0]['NodeID'])

    inbound_H2_to_ports = sum(m.ShipH2[p] for j in m.PORTS for p in ctx.h2_pipes_in.get(int(j), []))
    REV_H2 = (prices['h2_price_per_tonne'] * inbound_H2_to_ports) if prices.get('h2_price_per_tonne') is not None else 0.0
    REV_CH4_DOM = price_dom_t * sum(m.SellCH4Local[i] for i in m.SITES)
    inbound_ch4_bonny = sum(m.ShipCH4[p] for p in ctx.ch4_pipes_in.get(bonny_id, []))
    REV_CH4_BONNY = price_bonny_t * inbound_ch4_bonny

    COST_SITE_ACT   = costs['site_activation_cost_per_year'] * sum(m.y[i] for i in m.SITES)
    num_sites_activated = sum(m.y[i] for i in m.SITES)
    
    COST_SMR_FIXED  = costs['smr_fixed_cost_per_year'] * sum(m.ySMR[i] for i in m.SITES)
    num_h2_prod_sites = sum(m.ySMR[i] for i in m.SITES)
    COST_SMR_VAR    = costs['smr_variable_cost_per_tonne_per_year'] * sum(m.Mprod[i] for i in m.SITES)
    COST_CO2_CAPTURE_FACTOR = costs['co2_capture_cost_factor_per_smr'] * (COST_SMR_FIXED + COST_SMR_VAR) 
    captured_tCO2_per_tH2 = phys['co2_per_h2_prod_kg_per_kg'] * phys['capture_rate']
    COST_SEQUESTRATION = costs['co2_sequestration_cost_per_tonne_co2'] * captured_tCO2_per_tH2 * sum(m.Mprod[i] for i in m.SITES)
    COST_FEED_CH4 = feed_ch4_t * ch4_feedstock_consumed +  price_dom_t * sum(m.ShipCH4[p] for i in m.SITES for p in ctx.ch4_pipes_in.get(int(i), [])) 
    COST_ELEC = prices.get('electricity_price_excl_fuel_gas_per_kwh', 0.04) * (ch4_comp_electricity_use + h2_comp_electricity_use)

    H2_PROD_COST = (COST_SMR_FIXED + COST_SMR_VAR + COST_CO2_CAPTURE_FACTOR + COST_SEQUESTRATION + COST_ELEC) 
    
    H2_PRODUCED_TOTAL = sum(m.Mprod[i] for i in m.SITES)
    H2_CAPACITY_TOTAL = sum(m.Cprod[i] for i in m.SITES)
    
    H2_CAPEX_PIPE = sum(m.yPipeH2[p]*costs['h2_pipe_capex_cost_per_km_per_year']*cand_h2.loc[p,'Length_km'] for p in m.PIPES_H2)
    H2_OPEX_FIXED = costs['h2_pipe_fixed_opex_cost_per_year'] * sum(m.yPipeH2[p] for p in m.PIPES_H2)
    H2_INTERCON   = costs['h2_pipe_interconnection_cost_annualized'] * sum(m.yPipeH2[p] for p in m.PIPES_H2)
    H2_COMP_CAPEX = costs['h2_inlet_compression_capex_cost_per_year'] * sum(m.yPipeH2[p] for p in m.PIPES_H2)
    H2_COMP_FIXED = costs['h2_inlet_compression_fixed_opex_per_year'] * sum(m.yPipeH2[p] for p in m.PIPES_H2)
    H2_COMP_VAR   = costs['h2_inlet_compression_var_opex_per_tonne'] * sum(m.ShipH2[p] for p in m.PIPES_H2)

    H2_TRANS_COST = H2_CAPEX_PIPE + H2_OPEX_FIXED + H2_INTERCON + H2_COMP_CAPEX + H2_COMP_FIXED + H2_COMP_VAR
    
    H2_SHIPPED_TOTAL = sum(m.ShipH2[p] for p in m.PIPES_H2)
    H2_PIPE_LEN_TOTAL = sum(m.yPipeH2[p] * cand_h2.loc[p,'Length_km'] for p in m.PIPES_H2)
    
    CH4_CAPEX_PIPE = sum(m.yPipeCH4[p]*costs['ch4_pipe_capex_cost_per_km_per_year']*cand_ch4.loc[p,'Length_km'] for p in m.PIPES_CH4)
    CH4_OPEX_VAR_TKM = costs['ch4_pipe_opex_cost_per_tonne_per_km_per_year'] * sum(m.ShipCH4[p]*cand_ch4.loc[p,'Length_km'] for p in m.PIPES_CH4)
    CH4_INTERCON = costs['ch4_pipe_interconnection_cost_annualized'] * sum(m.yPipeCH4[p] for p in m.PIPES_CH4)
    CH4_COMP_CAPEX = costs['ch4_inlet_compression_capex_per_year'] * sum(m.yPipeCH4[p] for p in m.PIPES_CH4)
    CH4_COMP_OPEX_VAR = costs['ch4_inlet_compression_var_opex_per_tonne_ch4'] * sum(m.ShipCH4[p] for i in m.SITES for p in ctx.ch4_pipes_out.get(int(i), []) )

    CH4_PROD_COST = COST_SITE_ACT
    
    CH4_TRANS_COST = CH4_CAPEX_PIPE + CH4_OPEX_VAR_TKM + CH4_INTERCON + CH4_COMP_CAPEX + CH4_COMP_OPEX_VAR
    CH4_SHIPPED_TOTAL = sum(m.ShipCH4[p] for p in m.PIPES_CH4)
    CH4_PIPE_LEN_TOTAL = sum(m.yPipeCH4[p] * cand_ch4.loc[p,'Length_km'] for p in m.PIPES_CH4)
    
    
    uncaptured_tCO2_per_tH2 = phys['co2_per_h2_prod_kg_per_kg'] * (1.0 - phys['capture_rate'])
    CARBON_PENALTY = prices['carbon_price_per_tonne'] * uncaptured_tCO2_per_tH2 * sum(m.Mprod[i] for i in m.SITES)

    #TIE_BREAK = cfg['options'].get('eps_tie_break', 0.0) * (sum(m.y[i] for i in m.SITES) + sum(m.yPipeH2[p] for p in m.PIPES_H2))

    TIE_BREAK = cfg['options'].get('eps_tie_break', 0.0) * (sum(m.y[i] for i in m.SITES) + sum(m.ySMR[i] for i in m.SITES) + sum(m.yPipeH2[p] for p in m.PIPES_H2) + sum(m.zPortH2[j] for j in m.PORTS))
        
    REV_TOTAL  = REV_H2 + REV_CH4_DOM + REV_CH4_BONNY
    
    CO2_CAPTURED = captured_tCO2_per_tH2 * sum(m.Mprod[i] for i in m.SITES)
    
    ABATEMENT_COST = (COST_CO2_CAPTURE_FACTOR + COST_SEQUESTRATION)
    
    
    # removing COST_FEED_CH4 + from total costs as current assumption is that feed CH4 cost is accounted for in SMR variable cost
    COST_TOTAL = (COST_SITE_ACT + COST_SMR_FIXED + COST_SMR_VAR + COST_CO2_CAPTURE_FACTOR + COST_SEQUESTRATION +
                   COST_FEED_CH4 + COST_ELEC + H2_CAPEX_PIPE + H2_OPEX_FIXED + H2_INTERCON + H2_COMP_CAPEX + H2_COMP_FIXED + H2_COMP_VAR +
                  CH4_CAPEX_PIPE + CH4_OPEX_VAR_TKM + CH4_INTERCON + CH4_COMP_CAPEX + CH4_COMP_OPEX_VAR + CARBON_PENALTY)
    
    RETURN_REQUIREMENT = cfg['costs'].get('return_requirement', 0.0) * COST_TOTAL
    
    for _name in [
        'REV_H2','REV_CH4_DOM','REV_CH4_BONNY','REV_TOTAL',
        'COST_SITE_ACT','COST_SMR_FIXED','COST_SMR_VAR',
        'COST_CO2_CAPTURE_FACTOR','COST_SEQUESTRATION','COST_FEED_CH4',
        'COST_ELEC','RETURN_REQUIREMENT',
        'H2_CAPEX_PIPE','H2_OPEX_FIXED','H2_INTERCON','H2_COMP_CAPEX',
        'H2_COMP_FIXED','H2_COMP_VAR',
        'CH4_CAPEX_PIPE','CH4_OPEX_VAR_TKM','CH4_INTERCON','CH4_COMP_CAPEX',
        'CH4_COMP_OPEX_VAR','CARBON_PENALTY','COST_TOTAL','TIE_BREAK',
        'CH4_EXPORTED_TO_BONNY','OBJ'
    ]:
        if hasattr(m, _name):
            m.del_component(getattr(m, _name))

    # Expose components
    m.REV_H2 = pe.Expression(expr=REV_H2)
    m.REV_CH4_DOM = pe.Expression(expr=REV_CH4_DOM)
    m.REV_CH4_BONNY = pe.Expression(expr=REV_CH4_BONNY)
    m.REV_TOTAL = pe.Expression(expr=REV_TOTAL)
    
    m.NUM_SITES_ACTIVATED = pe.Expression(expr=num_sites_activated)
    m.NUM_H2_PROD_SITES = pe.Expression(expr=num_h2_prod_sites)
    
    m.H2_EXPORTED = pe.Expression(expr=inbound_H2_to_ports)
    
    m.CO2_ABATEMENT_COST = pe.Expression(expr=ABATEMENT_COST)
    m.CO2_CAPTURED = pe.Expression(expr=CO2_CAPTURED)
    m.COST_SITE_ACT = pe.Expression(expr=COST_SITE_ACT)
    m.COST_SMR_FIXED = pe.Expression(expr=COST_SMR_FIXED)
    m.COST_SMR_VAR = pe.Expression(expr=COST_SMR_VAR)
    m.COST_CO2_CAPTURE_FACTOR = pe.Expression(expr=COST_CO2_CAPTURE_FACTOR)
    m.COST_SEQUESTRATION = pe.Expression(expr=COST_SEQUESTRATION)
    m.COST_FEED_CH4 = pe.Expression(expr=COST_FEED_CH4)
    m.COST_ELEC = pe.Expression(expr=COST_ELEC)
    m.RETURN_REQUIREMENT = pe.Expression(expr=RETURN_REQUIREMENT)
    
    m.H2_PROD_COST = pe.Expression(expr=H2_PROD_COST)
    m.H2_TRANS_COST = pe.Expression(expr=H2_TRANS_COST)
    m.H2_PRODUCED_TOTAL = pe.Expression(expr=H2_PRODUCED_TOTAL)
    m.H2_CAPACITY_TOTAL = pe.Expression(expr=H2_CAPACITY_TOTAL)
    m.H2_SHIPPED_TOTAL = pe.Expression(expr=H2_SHIPPED_TOTAL)
    m.H2_PIPE_LEN_TOTAL = pe.Expression(expr=H2_PIPE_LEN_TOTAL)

    
    m.CH4_EXPORTED_TO_BONNY = pe.Expression(expr=inbound_ch4_bonny)
    m.CH4_PROD_COST = pe.Expression(expr=CH4_PROD_COST)
    m.CH4_TRANS_COST = pe.Expression(expr=CH4_TRANS_COST)
    m.CH4_SHIPPED_TOTAL = pe.Expression(expr=CH4_SHIPPED_TOTAL)
    m.CH4_PIPE_LEN_TOTAL = pe.Expression(expr=CH4_PIPE_LEN_TOTAL)
    

    m.H2_CAPEX_PIPE = pe.Expression(expr=H2_CAPEX_PIPE)
    m.H2_OPEX_FIXED = pe.Expression(expr=H2_OPEX_FIXED)
    m.H2_INTERCON = pe.Expression(expr=H2_INTERCON)
    m.H2_COMP_CAPEX = pe.Expression(expr=H2_COMP_CAPEX)
    m.H2_COMP_FIXED = pe.Expression(expr=H2_COMP_FIXED)
    m.H2_COMP_VAR = pe.Expression(expr=H2_COMP_VAR)

    m.CH4_CAPEX_PIPE = pe.Expression(expr=CH4_CAPEX_PIPE)
    m.CH4_OPEX_VAR_TKM = pe.Expression(expr=CH4_OPEX_VAR_TKM)
    m.CH4_INTERCON = pe.Expression(expr=CH4_INTERCON)
    m.CH4_COMP_CAPEX = pe.Expression(expr=CH4_COMP_CAPEX)
    m.CH4_COMP_OPEX_VAR = pe.Expression(expr=CH4_COMP_OPEX_VAR)

    m.CARBON_PENALTY = pe.Expression(expr=CARBON_PENALTY)
    m.COST_TOTAL = pe.Expression(expr=COST_TOTAL)
    m.TIE_BREAK = pe.Expression(expr=TIE_BREAK)

    net_rev = REV_TOTAL - COST_TOTAL - RETURN_REQUIREMENT- TIE_BREAK
    m.OBJ = pe.Objective(expr=net_rev, sense=pe.maximize)
    

    

    
    
    

    
    
    
    
        
    
        





"""""
def add_economics(model, data, cand_h2, cand_ch4, ctx, cfg, run_dir):
    prices = cfg.get('prices', {})
    costs  = cfg.get('costs', {})
    rev_h2 = float(prices.get('h2_price_per_tonne', 0.0)) * 0.0  # zero in mock
    rev_ch4_local = float(prices.get('ch4_price_local_per_mmbtu', 0.0)) * 1000.0
    rev_ch4_export= float(prices.get('ch4_price_export_per_mmbtu', 0.0)) * 1000.0
    revenue = rev_h2 + rev_ch4_local + rev_ch4_export

    cost_h2_build = float(costs.get('h2_pipe_capex_per_km_per_yr', 0.0)) * max(1, len(cand_h2)) * 0.01
    cost_ch4_build= float(costs.get('ch4_pipe_capex_per_km_per_yr', 0.0)) * max(1, len(cand_ch4)) * 0.01
    ch4_comp_var  = float(costs.get('ch4_inlet_compression_var_opex_per_tonne_ch4', 0.0)) * 10.0
    prod_cost     = float(costs.get('smr_fixed_cost_per_year', 0.0)) * 0.01
    total_cost = cost_h2_build + cost_ch4_build + ch4_comp_var + prod_cost
    profit = revenue - total_cost

    econ = {
        "revenue": revenue,
        "profit": profit,
        "cost_h2_build": cost_h2_build,
        "cost_ch4_build": cost_ch4_build,
        "ch4_comp_opex_var": ch4_comp_var,
        "production_cost": prod_cost,
        "total_cost": total_cost,
        "total_h2_exported": 0.0,
        "total_ch4_to_bonny": 0.0,
        "total_h2_pipeline_length_km": float(cand_h2['Length_km'].sum()) if len(cand_h2)>0 else 0.0,
        "total_ch4_pipeline_length_km": float(cand_ch4['Length_km'].sum()) if len(cand_ch4)>0 else 0.0,
        "total_h2_produced": 0.0,
        "total_sites_activated": 0
    }
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir,'economic_summary.json'),'w') as f:
        json.dump(econ, f, indent=2)
    return econ

"""