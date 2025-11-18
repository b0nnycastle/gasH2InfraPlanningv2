import matplotlib.pyplot as plt
from .style import apply_publication_style

def _waterfall(ax, labels, values, title, ylabel):
    cum = [0]
    for v in values[:-1]:
        cum.append(cum[-1] + v)
    for i, (lab, val) in enumerate(zip(labels, values)):
        color = 'tab:green' if val >= 0 else 'tab:red'
        y0 = cum[i] if val >= 0 else cum[i] + val
        ax.bar(lab, abs(val), bottom=min(cum[i], cum[i]+val), color=color, edgecolor='black', linewidth=0.5)
        ax.text(i, y0 + (0.02*max(1.0, abs(val))), f"{val:,.0f}", ha='center',
                va='bottom' if val>=0 else 'top', fontsize=9)
    ax.plot([-0.5, len(labels)-0.5], [0,0], color='black', linewidth=0.8)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.tick_params(axis='x', rotation=20)

def make_economic_waterfall(run_dir, out):
    apply_publication_style()
    s = out['summary']
    labels = [
        'H2 revenue','CH4 domestic','CH4 export',
        'Site activation','SMR fixed','SMR variable','CO2 capture factor','Sequestration','CH4 feedstock', 'Cost electricity', 'Minimum return requirement',
        'H2 pipe CAPEX','H2 pipe fixed OPEX','H2 intercon','H2 comp CAPEX','H2 comp fixed','H2 comp var',
        'CH4 pipe CAPEX','CH4 OPEX (t·km)','CH4 intercon','CH4 comp CAPEX', 'CH4 comp var OPEX',
        'Carbon penalty',
        'Profit'
    ]
    values = [
        s['revenue_h2'], s['revenue_ch4_domestic'], s['revenue_ch4_bonny'],
        -s['cost_site_activation'], -s['cost_smr_fixed'], -s['cost_smr_var'], -s['cost_co2_capture_factor'], -s['cost_sequestration'], -s['cost_feedstock_ch4'], -s['cost_electricity'], -s['return_requirement'],
        -s['cost_h2_pipe_capex'], -s['cost_h2_pipe_fixed_opex'], -s['cost_h2_interconnection'], -s['cost_h2_inlet_capex'], -s['cost_h2_inlet_fixed_opex'], -s['cost_h2_inlet_var_opex'],
        -s['cost_ch4_pipe_capex'], -s['cost_ch4_opex_var_tkm'], -s['cost_ch4_interconnection'], -s['cost_ch4_inlet_capex'], -s['cost_ch4_inlet_var_opex'],
        -s['carbon_penalty_uncaptured'],
        s['profit']
    ]
    fig, ax = plt.subplots(figsize=(11,6))
    _waterfall(ax, labels, values, 'Economic Waterfall (annual USD)', 'USD/year')
    fig.tight_layout(); fig.savefig(f"{run_dir}/figures/economic_breakdown.png"); plt.close(fig)

def make_pipeline_bars(run_dir, out):
    apply_publication_style()
    fig, ax = plt.subplots()
    cats = ['H2 length (km)','CH4 length (km)','H2 shipped (t/yr)','CH4 shipped (t/yr)']
    vals = [out['summary']['total_h2_pipeline_length_km'],
            out['summary']['total_ch4_pipeline_length_km'],
            out['summary']['total_h2_shipped'],
            out['summary']['total_ch4_shipped']]
    ax.bar(cats, vals); ax.set_title('Network Summary'); ax.set_ylabel('Value'); ax.tick_params(axis='x', rotation=15)
    for i, v in enumerate(vals): ax.text(i, v, f"{v:,.0f}", ha='center', va='bottom')
    fig.tight_layout(); fig.savefig(f"{run_dir}/figures/network_bars.png"); plt.close(fig)
