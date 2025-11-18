import numpy as np
import pyomo.environ as pe
from .network_sets import build_network_maps, build_context
from .economics import add_economics
from .constraints import (
    add_capacity_chain,
    add_onshore_rules,
    add_connectivity_rules,
    add_h2_port_gating,
    add_balances_and_caps,
)

def build_model(data, cand_h2, cand_ch4, cfg):
    
    #if cfg['scenarios'].get('freeze_infrastructure_from'):
        
    m = pe.ConcreteModel()
    m.SITES = pe.Set(initialize=list(map(int, data.sites_df['NodeID'])))
    m.PORTS = pe.Set(initialize=list(map(int, data.ports_df['NodeID'])))
    m.PIPES_H2 = pe.RangeSet(0, len(cand_h2)-1)
    m.PIPES_CH4 = pe.RangeSet(0, len(cand_ch4)-1)

    ports_df = data.ports_df.copy()
    name_col = 'Catalog ID' if 'Catalog ID' in ports_df.columns else 'Name' if 'Name' in ports_df.columns else None
    if name_col is not None:
        msk = ports_df[name_col].astype(str).str.contains('bonny', case=False, na=False)
        bonny_id_series = ports_df.loc[msk, 'NodeID'] if msk.any() else ports_df['NodeID']
    else:
        bonny_id_series = ports_df['NodeID']
   
    m.BONNY_PORT = pe.Set(initialize=[int(bonny_id_series.iloc[0])])
    

    m.y = pe.Var(m.SITES, domain=pe.Binary)
    m.ySMR = pe.Var(m.SITES, domain=pe.Binary)
    m.Cprod = pe.Var(m.SITES, domain=pe.NonNegativeReals)
    m.Mprod = pe.Var(m.SITES, domain=pe.NonNegativeReals)
    m.yPipeH2 = pe.Var(m.PIPES_H2, domain=pe.Binary)
    m.ShipH2  = pe.Var(m.PIPES_H2, domain=pe.NonNegativeReals)
    m.yPipeCH4 = pe.Var(m.PIPES_CH4, domain=pe.Binary)
    m.ShipCH4  = pe.Var(m.PIPES_CH4, domain=pe.NonNegativeReals)
    m.SellCH4Local = pe.Var(m.SITES, domain=pe.NonNegativeReals)
   

    ctx = build_network_maps(data, cand_h2, cand_ch4)
    
    
    
    m._data_sites_df = data.sites_df[['NodeID', 'Catalog ID', 'VolProdBCM']]
    

    add_capacity_chain(m, cfg)
    add_onshore_rules(m, data)
    add_connectivity_rules(m, ctx, cfg)
    add_h2_port_gating(m, data, ctx, cfg)
    add_balances_and_caps(m, ctx, cfg, cand_h2, cand_ch4)

    add_economics(m, data, cand_h2, cand_ch4, ctx, cfg)
    
    
    assert ctx.h2_pipes_in == ctx.h2_in
    assert ctx.h2_pipes_out == ctx.h2_out
    assert ctx.ch4_pipes_in == ctx.ch4_in
    assert ctx.ch4_pipes_out == ctx.ch4_out


    return m, ctx



"""""
from .context import Ctx

def build_context(cand_h2: pd.DataFrame, cand_ch4: pd.DataFrame, bonny_id: int) -> Ctx:
    h2_out = cand_h2.groupby('From').groups
    h2_in  = cand_h2.groupby('To').groups
    ch4_out= cand_ch4.groupby('From').groups
    ch4_in = cand_ch4.groupby('To').groups
    def dictify(g):
        return {int(k): list(v) for k,v in g.items()}
    return Ctx(dictify(h2_out), dictify(h2_in), dictify(ch4_out), dictify(ch4_in), int(bonny_id))

def build_model(data, cand_h2, cand_ch4, cfg):
    class M: pass
    m = M()
    m.SITES = set(data.sites_df['NodeID'].tolist())
    m.PORTS = set(data.ports_df['NodeID'].tolist())
    m.PIPES_H2 = list(range(len(cand_h2)))
    m.PIPES_CH4 = list(range(len(cand_ch4)))
    m.cfg = cfg
    ctx = build_context(cand_h2, cand_ch4, data.bonny_id)
    return m, ctx
"""