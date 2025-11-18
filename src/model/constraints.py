import numpy as np
import pyomo.environ as pe


def add_capacity_chain(m, cfg):
    min_cap = cfg['costs'].get('min_smr_production_tonnes_per_year', 54750.0)
    max_cap = cfg['costs'].get('max_smr_production_tonnes_per_year', 237250.0)
    cf = cfg['physics']['smr_capacity_factor']

    @m.Constraint(m.SITES)
    def min_nameplate(mdl, i): return mdl.Cprod[i] >= min_cap * mdl.ySMR[i]
    @m.Constraint(m.SITES)
    def max_nameplate(mdl, i): return mdl.Cprod[i] <= max_cap * mdl.ySMR[i]
    @m.Constraint(m.SITES)
    def capacity_factor_link(mdl, i): return mdl.Mprod[i] <= mdl.Cprod[i] * cf

def add_onshore_rules(m, data):
    if 'LocationType' not in data.sites_df.columns:
        onshore = set(data.sites_df['NodeID'].astype(int))
    onshore = set(data.sites_df.loc[data.sites_df['LocationType'].astype(str).str.lower().str.strip()=='onshore','NodeID'].astype(int))
    offshore = set(data.sites_df['NodeID'].astype(int)) - onshore
    m.OFFSHORE_SITES = pe.Set(initialize=sorted(offshore))
    @m.Constraint(m.OFFSHORE_SITES)
    def no_offshore_prod(mdl, i): return mdl.Mprod[i] == 0
    @m.Constraint(m.OFFSHORE_SITES)
    def no_offshore_cap(mdl, i):  return mdl.Cprod[i] == 0
    @m.Constraint(m.OFFSHORE_SITES)
    def no_offshore_act(mdl, i):  return mdl.y[i] == 0

def add_connectivity_rules(m, ctx, cfg):
    SITE_MAX_ACTUAL = cfg['costs'].get('max_smr_production_tonnes_per_year', 237250.0) * cfg['physics']['smr_capacity_factor']
    m.SITE_MAX_ACTUAL = pe.Param(initialize=SITE_MAX_ACTUAL, mutable=False)
    m.CONNECTED_SITES = pe.Set(initialize=[i for i,lst in ctx.incident_h2.items() if len(lst)>0])
    m.ISOLATED_SITES  = pe.Set(initialize=[i for i,lst in ctx.incident_h2.items() if len(lst)==0])

    #@m.Constraint(m.ISOLATED_SITES)
    #def no_activation_on_isolated(mdl, i): return mdl.y[i] == 0
    
    # SMR cannot be active on an H2-isolated site
    @m.Constraint(m.ISOLATED_SITES)
    def no_smr_on_isolated(mdl, i): return mdl.ySMR[i] == 0
    
    

    @m.Constraint(m.CONNECTED_SITES)
    def activation_needs_adjacent_pipe(mdl, i):
        return mdl.ySMR[i] <= sum(mdl.yPipeH2[p] for p in ctx.incident_h2[int(i)])

    @m.Constraint(m.SITES)
    def production_requires_connection(mdl, i):
        return mdl.Mprod[i] <= m.SITE_MAX_ACTUAL * sum(mdl.yPipeH2[p] for p in ctx.incident_h2.get(int(i), []))
    
    # If an H2 pipe is built, enforce min throughput ε so idle builds are not allowed
    eps_flow = cfg['options'].get('min_h2_pipe_throughput_tpy', 0.0)  # set >0 to strictly forbid idle builds (e.g., 1.0)
    if eps_flow > 0.0:
        @m.Constraint(m.PIPES_H2)
        def min_flow_if_built(mdl, p):
            return mdl.ShipH2[p] >= eps_flow * mdl.yPipeH2[p]

def add_h2_port_gating(m, data, ctx, cfg):
    port_ids = [int(x) for x in data.ports_df['NodeID'].tolist()]
    h2_in_pairs = [(j, int(p)) for j in port_ids for p in ctx.h2_pipes_in.get(j, [])]
    max_in = {j: len(ctx.h2_pipes_in.get(j, [])) for j in port_ids}

    m.zPortH2 = pe.Var(m.PORTS, domain=pe.Binary)
    m.only_one_h2_port = pe.Constraint(expr=sum(m.zPortH2[j] for j in m.PORTS) <= 1)

    m.H2_PORT_ARCS = pe.Set(initialize=h2_in_pairs, dimen=2)
    m.MAX_IN_ARCS  = pe.Param(m.PORTS, initialize=max_in, within=pe.NonNegativeIntegers, mutable=False)

    @m.Constraint(m.H2_PORT_ARCS)
    def gate_h2_into_port(mdl, j, p): return mdl.yPipeH2[p] <= mdl.zPortH2[j]

    @m.Constraint(m.PORTS)
    #def h2_in_arcs_imply_activation(mdl, j):
    def port_active_requires_inbound_arc(mdl, j):
        return sum(mdl.yPipeH2[p] for (_j, p) in mdl.H2_PORT_ARCS if _j == j) >= mdl.zPortH2[j]       # <= mdl.MAX_IN_ARCS[j] * mdl.zPortH2[j]
    
    # If a port is active, it must receive positive flow (ε)
    eps_port = cfg['options'].get('min_h2_port_inbound_tpy', 0.0)  # e.g., 1.0
    if eps_port > 0.0:
        @m.Constraint(m.PORTS)
        def port_active_requires_inbound_flow(mdl, j):
            return sum(mdl.ShipH2[p] for (_j,p) in mdl.H2_PORT_ARCS if _j == j) >= eps_port * mdl.zPortH2[j]
    
    # Cannot select an H2 port unless at least one SMR is active
    if cfg['options'].get('port_requires_smr_active', True):
        @m.Constraint()
        def port_selection_requires_smr(mdl):
            return sum(mdl.zPortH2[j] for j in mdl.PORTS) <= sum(mdl.ySMR[i] for i in mdl.SITES)

def add_balances_and_caps(m, ctx, cfg, cand_h2=None, cand_ch4=None):
    phys = cfg['physics']; ship_max = cfg.get('ship_max_tonnes', 2.0e6)
    @m.Constraint(m.PIPES_H2)
    def h2_pipe_capacity(mdl, p): return mdl.ShipH2[p] <= mdl.yPipeH2[p]*ship_max
    @m.Constraint(m.PIPES_CH4)
    def ch4_pipe_capacity(mdl, p): return mdl.ShipCH4[p] <= mdl.yPipeCH4[p]*ship_max

    @m.Constraint(m.SITES)
    def h2_mass_balance(mdl, i):
        h2_in  = sum(mdl.ShipH2[p] for p in ctx.h2_pipes_in.get(int(i), []))
        h2_out = sum(mdl.ShipH2[p] for p in ctx.h2_pipes_out.get(int(i), []))
        return h2_in + mdl.Mprod[i] == h2_out

    # CH4 availability per site
    vols = {int(r.NodeID): float(r.VolProdBCM) for _, r in (m._data_sites_df).iterrows()} if hasattr(m, '_data_sites_df') else {}
    m.vol_prod_bcm = pe.Param(m.SITES, initialize=vols, mutable=False)
    def ch4_available(i):
        return m.y[i] * m.vol_prod_bcm[i] * 1e9 * phys['ch4_density_kg_per_m3'] * phys.get('methane_gas_composition_fraction', 0.95) / 1000.0

    @m.Constraint(m.SITES)
    def ch4_mass_balance(mdl, i):
        ch4_in  = sum(mdl.ShipCH4[p] for p in ctx.ch4_pipes_in.get(int(i), []))
        ch4_out = sum(mdl.ShipCH4[p] for p in ctx.ch4_pipes_out.get(int(i), []))
        tonne_ch4_per_tonne_h2 = phys.get('smr_gas_requirement_tonnes_per_tonne_h2', 3.0) + phys.get('ccs_gas_requirement_tonnes_per_tonne_h2', 0.68) + phys.get('h2_inlet_compression_var_gas_requirement_tonnes_per_tonne_h2', 0.144) + phys.get('other_utility_gas_tonnes_per_tonne_h2', 0.362)
        tonne_ch4_per_tonne_ch4_shipped = phys.get('ch4_inlet_compression_var_gas_requirement_tonnes_per_tonne_ch4', 0.0028)
        ch4_consumed = mdl.Mprod[i] * tonne_ch4_per_tonne_h2 + sum(mdl.ShipCH4[p] * tonne_ch4_per_tonne_ch4_shipped for p in ctx.ch4_pipes_out.get(int(i), []))
        return ch4_in + ch4_available(i) >= ch4_out + ch4_consumed 
    
    @m.Constraint(m.SITES)
    def ch4_local_sales_gas_out_tie(mdl, i):
        return mdl.SellCH4Local[i] <= sum(mdl.ShipCH4[p] for p in ctx.ch4_pipes_out.get(int(i), []))
    
    @m.Constraint(m.BONNY_PORT)
    def cap_ch4_port_export(mdl, p):
        max_export = cfg['options'].get('max_ch4_export_tonnes_per_year_bonny', 5.0e7)
        ch4_into_bonny = sum(mdl.ShipCH4[pipe] for pipe in ctx.ch4_pipes_in.get(int(p), []))
        return ch4_into_bonny <= max_export
        
