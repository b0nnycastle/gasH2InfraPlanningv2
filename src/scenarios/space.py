import numpy as np

def _mk_range(obj):
    if obj is None: return []
    if 'values' in obj: return list(obj['values'])
    return list(np.arange(float(obj['start']), float(obj['stop'])+1e-12, float(obj['step'])))

def build_grid(base_cfg, sweep_spec):
    mapping = {
      'h2_price_per_tonne':        ('prices','h2_price_per_tonne'),
      'carbon_price_per_tonne':    ('prices','carbon_price_per_tonne'),
      'ch4_price_local_per_mmbtu': ('prices','ch4_price_local_per_mmbtu'),
      'ch4_price_export_per_mmbtu':('prices','ch4_price_export_per_mmbtu'),
      'smr_capacity_factor':       ('technology','smr_capacity_factor'),
      'co2_capture_rate':          ('technology','co2_capture_rate'),
      'h2_pipe_capex_cost_per_km_per_year_mult': ('costs','h2_pipe_capex_cost_per_km_per_year'),
      'ch4_pipe_capex_cost_per_km_per_year_mult':('costs','ch4_pipe_capex_cost_per_km_per_year'),
      'smr_fixed_cost_per_year_mult':    ('costs','smr_fixed_cost_per_year'),
    }
    
    S = sweep_spec.get('sweep', {})
    rngs = {}
    for k, spec in S.items():
        vals = _mk_range(spec)
        if vals: rngs[k] = vals
    keys = list(rngs.keys())
    grids = []
    def apply_delta(vals):
        delta = {'name':'sweep'}
        for kk, vv in zip(keys, vals):
            if kk.endswith('_mult'):
                sect, par = mapping[kk]
                base_val = base_cfg[sect][par]
                delta.setdefault(sect, {})[par] = float(vv) * float(base_val)
                delta.setdefault('scenarios', {})[kk] = float(vv)
            else:
                sect, par = mapping[kk]
                delta.setdefault(sect, {})[par] = float(vv)
        return delta
    def rec(idx, acc):
        if idx==len(keys):
            grids.append(apply_delta(acc)); return
        for v in rngs[keys[idx]]:
            rec(idx+1, acc+[v])
    if keys: rec(0, [])
    return grids

def build_mc(base_cfg, spec, n_samples=1000, seed=123):
    rng = np.random.default_rng(seed)
    deltas = []
    mapping = {
      'h2_price_per_tonne':        ('prices','h2_price_per_tonne'),
      'carbon_price_per_tonne':    ('prices','carbon_price_per_tonne'),
      'ch4_price_local_per_mmbtu': ('prices','ch4_price_local_per_mmbtu'),
      'ch4_price_export_per_mmbtu':('prices','ch4_price_export_per_mmbtu'),
      'smr_capacity_factor':       ('technology','smr_capacity_factor'),
      'co2_capture_rate':          ('technology','co2_capture_rate'),
      'h2_pipe_capex_cost_per_km_per_year': ('costs','h2_pipe_capex_cost_per_km_per_year'),
      'ch4_pipe_capex_cost_per_km_per_year':('costs','ch4_pipe_capex_cost_per_km_per_year'),
      'smr_fixed_cost_per_year':    ('costs','smr_fixed_cost_per_year'),
    }
    dists = spec.get('mc', {}).get('dists', {})
    for i in range(n_samples):
        delta = {'name': f'mc_{i}'}
        for k, ps in dists.items():
            kind = ps['dist']
            if kind=='uniform':
                x = float(ps['low']) + (float(ps['high'])-float(ps['low']))*rng.random()
            elif kind=='triangular':
                x = rng.triangular(float(ps['low']), float(ps['mode']), float(ps['high']))
            elif kind=='lognormal':
                mu, sigma = float(ps['mean']), float(ps['sigma'])
                x = rng.lognormal(np.log(mu)-0.5*sigma**2, sigma)
            elif kind=='uniform_scale':
                lo, hi = float(ps['low_mult']), float(ps['high_mult'])
                mult = lo + (hi-lo)*rng.random()
                base_val = float(ps['baseline'])
                x = mult * base_val
                delta.setdefault('scenarios', {})[k] = mult
            else:
                raise ValueError(f"Unknown dist: {kind}")
            sect, par = mapping[k]
            delta.setdefault(sect,{})[par] = x
        deltas.append(delta)
    return deltas


def build_lhs(base_cfg, spec, n_samples=200, seed=123):
    """Simple Latin hypercube for known keys; returns list of delta dicts."""
    rng = np.random.default_rng(seed)
    keys = []
    bounds = []
    mapping = {
        'h2_price_per_tonne':        ('prices','h2_price_per_tonne'),
        'carbon_price_per_tonne':    ('prices','carbon_price_per_tonne'),
        'ch4_price_local_per_mmbtu': ('prices','ch4_price_local_per_mmbtu'),
        'ch4_price_export_per_mmbtu':('prices','ch4_price_export_per_mmbtu'),
        'smr_capacity_factor':       ('technology','smr_capacity_factor'),
        'co2_capture_rate':          ('technology','co2_capture_rate'),
        'h2_pipe_capex_per_km_per_yr_mult': ('costs','h2_pipe_capex_per_km_per_yr'),
        'ch4_pipe_capex_per_km_per_yr_mult':('costs','ch4_pipe_capex_per_km_per_yr'),
        'smr_fixed_cost_per_year_mult':    ('costs','smr_fixed_cost_per_year'),
    }
    for k, v in spec.get('lhs', {}).items():
        lo, hi = float(v['low']), float(v['high'])
        keys.append(k); bounds.append((lo, hi))
    if not keys: return []
    # LHS stratification
    u = (rng.permutation(n_samples) + rng.random(n_samples)) / n_samples
    deltas = []
    for i in range(n_samples):
        delta = {'name': f'lhs_{i}'}
        for (k,(lo,hi)) in zip(keys, bounds):
            x = lo + (hi-lo)*rng.random()
            if k.endswith('_mult'):
                sect, par = mapping[k]
                base_val = base_cfg[sect][par]
                delta.setdefault(sect,{})[par] = float(x)*float(base_val)
                delta.setdefault('scenarios',{})[k] = float(x)
            else:
                sect, par = mapping[k]
                delta.setdefault(sect,{})[par] = float(x)
        deltas.append(delta)
    return deltas

def build_risk(base_cfg, spec):
    deltas = None
    return deltas 
    