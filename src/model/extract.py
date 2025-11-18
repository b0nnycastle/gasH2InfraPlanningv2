import numpy as np
import pandas as pd
import pyomo.environ as pe
import geopandas as gpd
from shapely.geometry import LineString

def _val(x):
    try:
        return float(pe.value(x))
    except Exception:
        try:
            return float(x)
        except Exception:
            return float('nan')

def extract_results(m, data, cand_h2, cand_ch4, cfg, ctx):
    h2_built = [p for p in m.PIPES_H2 if _val(m.yPipeH2[p]) > 0.5]
    ch4_built = [p for p in m.PIPES_CH4 if _val(m.yPipeCH4[p]) > 0.5]

    prod_records = []
    for i in m.SITES:
        mp = _val(m.Mprod[i])
        if mp > 1e-6:
            name = data.nodes_df.set_index('NodeID').loc[int(i), 'Catalog ID']
            prod_records.append({'Site_ID': int(i), 'Site_Name': name, 'H2_Produced_tonnes_yr': mp})
    prod_df = pd.DataFrame(prod_records)

    if len(h2_built):
        h2_rows = []
        for p in m.PIPES_H2:
            if _val(m.yPipeH2[p]) > 0.5:
                fr = int(cand_h2.loc[p, 'From']); to = int(cand_h2.loc[p,'To'])
                flow = _val(m.ShipH2[p]); L = float(cand_h2.loc[p,'Length_km'])
                h2_rows.append({'pipe_index': int(p), 'From_Node_ID': fr, 'To_Node_ID': to,
                                'Flow_tonnes_yr': flow, 'Length_km': L})
        h2_pipes_df = pd.DataFrame(h2_rows)
    else:
        h2_pipes_df = pd.DataFrame(columns=['pipe_index','From_Node_ID','To_Node_ID','Flow_tonnes_yr','Length_km'])

    if len(ch4_built):
        ch4_rows = []
        for p in m.PIPES_CH4:
            if _val(m.yPipeCH4[p]) > 0.5:
                fr = int(cand_ch4.loc[p, 'From']); to = int(cand_ch4.loc[p,'To'])
                flow = _val(m.ShipCH4[p]); L = float(cand_ch4.loc[p,'Length_km'])
                ch4_rows.append({'pipe_index': int(p), 'From_Node_ID': fr, 'To_Node_ID': to,
                                 'Flow_tonnes_yr': flow, 'Length_km': L})
        ch4_pipes_df = pd.DataFrame(ch4_rows)
    else:
        ch4_pipes_df = pd.DataFrame(columns=['pipe_index','From_Node_ID','To_Node_ID','Flow_tonnes_yr','Length_km'])

    zvals = {int(j): _val(m.zPortH2[j]) for j in m.PORTS}
    inbound = {int(j): sum(_val(m.ShipH2[p]) for p in ctx.h2_pipes_in.get(int(j), [])) for j in zvals}
    active = [j for j,z in zvals.items() if z > 0.5]
    if len(active) == 0 and len(zvals):
        j_sel = max(zvals.items(), key=lambda kv: kv[1])[0]
    else:
        j_sel = active[0] if active else None
    if j_sel is not None and len(active) > 1:
        active.sort(key=lambda j: inbound[int(j)], reverse=True)
        j_sel = active[0]
    if j_sel is not None:
        name_col = 'Catalog ID' if 'Catalog ID' in data.ports_df.columns else 'Name'
        port_name_sel = data.ports_df.set_index('NodeID').loc[int(j_sel), name_col]
    else:
        port_name_sel = None

    def gv(name):
        return _val(getattr(m, name)) if hasattr(m, name) else 0.0

    total_h2_shipped = sum(_val(m.ShipH2[p]) for p in m.PIPES_H2)
    total_ch4_shipped = sum(_val(m.ShipCH4[p]) for p in m.PIPES_CH4)
    total_ch4_exported_bonny = gv('CH4_EXPORTED_TO_BONNY')
    total_h2_len = sum(_val(m.yPipeH2[p]) * float(cand_h2.loc[p,'Length_km']) for p in m.PIPES_H2)
    total_ch4_len = sum(_val(m.yPipeCH4[p]) * float(cand_ch4.loc[p,'Length_km']) for p in m.PIPES_CH4)

    h2_build = gv('H2_CAPEX_PIPE') + gv('H2_OPEX_FIXED') + gv('H2_INTERCON')
    h2_ship =  gv('H2_COMP_CAPEX') + gv('H2_COMP_FIXED') + gv('H2_COMP_VAR')
    h2_ship_total_levelized = (h2_build + h2_ship) / max(total_h2_shipped * max(total_h2_len, 1e-9), 1e-9) if total_h2_shipped>0 else float('inf')
    ch4_build = gv('CH4_CAPEX_PIPE') + gv('CH4_OPEX_VAR_TKM') + gv('CH4_INTERCON')
    ch4_ship =   gv('CH4_COMP_CAPEX') + gv('CH4_COMP_OPEX_VAR')
    ch4_ship_total_levelized = (ch4_build + ch4_ship) / max(total_ch4_shipped * max(total_ch4_len, 1e-9), 1e-9) if total_ch4_shipped>0 else float('inf')
    samt_h2 = h2_build / max(total_h2_shipped * max(total_h2_len, 1e-9), 1e-9) if total_h2_shipped>0 else float('inf')
    samt_ch4 = ch4_build / max(total_ch4_shipped * max(total_ch4_len, 1e-9), 1e-9) if total_ch4_shipped>0 else float('inf')
    
    h2_prod_cost = gv('H2_PROD_COST')
    h2_trans_cost = gv('H2_TRANS_COST')
    h2_system_cost = h2_prod_cost + h2_trans_cost
    
    
    h2_prod_total = gv('H2_PRODUCED_TOTAL')
    h2_shipped_total = gv('H2_SHIPPED_TOTAL')
    h2_pipe_len_total = gv('H2_PIPE_LEN_TOTAL')
    
    ch4_prod_cost = gv('CH4_PROD_COST')
    ch4_trans_cost = gv('CH4_TRANS_COST')
    ch4_system_cost = ch4_prod_cost + ch4_trans_cost
    
    ch4_shipped_total = gv('CH4_SHIPPED_TOTAL')
    ch4_pipe_len_total = gv('CH4_PIPE_LEN_TOTAL')
    
    

    summary = {
        'profit': _val(m.OBJ),
        'revenue_h2': gv('REV_H2'),
        'revenue_ch4_domestic': gv('REV_CH4_DOM'),
        'revenue_ch4_bonny': gv('REV_CH4_BONNY'),
        'revenue_total': gv('REV_TOTAL'),
        'cost_site_activation': gv('COST_SITE_ACT'),
        'num_sites_activated': gv('NUM_SITES_ACTIVATED'),
        'num_h2_prod_sites': gv('NUM_H2_PROD_SITES'),
        'cost_smr_fixed': gv('COST_SMR_FIXED'),
        'cost_smr_var': gv('COST_SMR_VAR'),
        'cost_co2_capture_factor': gv('COST_CO2_CAPTURE_FACTOR'),
        'cost_sequestration': gv('COST_SEQUESTRATION'),
        'cost_feedstock_ch4': gv('COST_FEED_CH4'),
        'cost_electricity': gv('COST_ELEC'),
        'return_requirement': gv('RETURN_REQUIREMENT'),
        'cost_h2_pipe_capex': gv('H2_CAPEX_PIPE'),
        'cost_h2_pipe_fixed_opex': gv('H2_OPEX_FIXED'),
        'cost_h2_interconnection': gv('H2_INTERCON'),
        'cost_h2_inlet_capex': gv('H2_COMP_CAPEX'),
        'cost_h2_inlet_fixed_opex': gv('H2_COMP_FIXED'),
        'cost_h2_inlet_var_opex': gv('H2_COMP_VAR'),
        'cost_ch4_pipe_capex': gv('CH4_CAPEX_PIPE'),
        'cost_ch4_opex_var_tkm': gv('CH4_OPEX_VAR_TKM'),
        'cost_ch4_interconnection': gv('CH4_INTERCON'),
        'cost_ch4_inlet_capex': gv('CH4_COMP_CAPEX'),
        'cost_ch4_inlet_var_opex': gv('CH4_COMP_OPEX_VAR'),
        'carbon_penalty_uncaptured': gv('CARBON_PENALTY'),
        'tie_break_penalty': gv('TIE_BREAK'),
        'cost_total': gv('COST_TOTAL'),
        'h2_production_cost': h2_prod_cost,
        'h2_transport_cost': h2_trans_cost,
        'h2_system_cost': h2_system_cost,
        'ch4_production_cost': ch4_prod_cost,
        'ch4_transport_cost': ch4_trans_cost,
        'ch4_system_cost': ch4_system_cost,
        'total_h2_produced': h2_prod_total, #prod_df['H2_Produced_tonnes_yr'].sum() if not prod_df.empty else 0.0,
        'total_h2_capacity': gv('H2_CAPACITY_TOTAL'),
        'total_ch4_exported_bonny': total_ch4_exported_bonny,
        'total_h2_shipped': total_h2_shipped,
        'total_h2_exported': gv('H2_EXPORTED'),
        'total_ch4_shipped': total_ch4_shipped,
        'total_h2_pipeline_length_km': total_h2_len,
        'total_ch4_pipeline_length_km': total_ch4_len,
        'co2_abatement_cost_total': gv('CO2_ABATEMENT_COST'),
        'co2_captured_tonnes': gv('CO2_CAPTURED'),
        'samt_h2_per_tonne_km': samt_h2,
        'samt_ch4_per_tonne_km': samt_ch4,
        'lcot_h2_per_tonne_km_avg': h2_ship_total_levelized,
        'lcot_ch4_per_tonne_km_avg': ch4_ship_total_levelized,
        'lcoh_prod': h2_prod_cost / h2_prod_total if h2_prod_total > 0 else float('inf'),
        'lcoh_trans': h2_trans_cost / h2_prod_total if h2_prod_total > 0 else float('inf'),
        'lcoh_system': h2_system_cost / h2_prod_total if h2_prod_total > 0 else float('inf'),
        'h2_port_node_id': int(j_sel) if j_sel is not None else None,
        'h2_port_name': port_name_sel,
        'h2_port_inbound_t': inbound.get(int(j_sel), 0.0) if j_sel is not None else 0.0,
        'h2_port_z': zvals.get(int(j_sel), 0.0) if j_sel is not None else 0.0
    }

    def _geo_pipes(df_pipes):
        if df_pipes.empty:
            return gpd.GeoDataFrame(df_pipes, geometry=[])
        coords = data.nodes_df.set_index('NodeID')[['Longitude','Latitude']].to_dict('index')
        geoms = []
        for _, r in df_pipes.iterrows():
            p1 = coords[int(r['From_Node_ID'])]; p2 = coords[int(r['To_Node_ID'])]
            geoms.append(LineString([(p1['Longitude'], p1['Latitude']), (p2['Longitude'], p2['Latitude'])]))
        gdf = gpd.GeoDataFrame(df_pipes, geometry=geoms, crs='EPSG:4326')
        return gdf

    h2_gdf = _geo_pipes(h2_pipes_df)
    ch4_gdf = _geo_pipes(ch4_pipes_df)
    #existing_pipelines_gdf = data.existing_pipelines_gdf if data.existing_pipelines_gdf is not None else gpd.GeoDataFrame(columns=['geometry'], geometry=[])
    existing_pipelines_gdf = data.existing_pipelines_gdf if getattr(data, 'existing_pipelines_gdf', None) is not None \
                             else gpd.GeoDataFrame(columns=['geometry'], geometry=[])
                             
    #out = {'prod_df': prod_df, 'h2_pipes_df': h2_pipes_df, 'ch4_pipes_df': ch4_pipes_df,
           #'summary': summary, 'h2_gdf': h2_gdf, 'ch4_gdf': ch4_gdf, 'existing_pipelines_gdf': existing_pipelines_gdf}
           
    out = {'prod_df': prod_df, 'h2_pipes_df': h2_pipes_df, 'ch4_pipes_df': ch4_pipes_df,
           'summary': summary} #, 'h2_gdf': h2_gdf, 'ch4_gdf': ch4_gdf, 'existing_pipelines_gdf': existing_pipelines_gdf}
    
    return out