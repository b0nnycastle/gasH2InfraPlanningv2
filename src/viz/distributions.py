import numpy as np, pandas as pd, matplotlib.pyplot as plt

def _hist1(series, title, save_path):
    fig, ax = plt.subplots(figsize=(6,4))
    s = series.dropna()
    ax.hist(s.values, bins=30, density=True)
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(save_path, dpi=200); plt.close(fig)

def plot_mc_distributions(summary_df, save_prefix):
    keys = ['samt_h2_per_tonne_km','samt_ch4_per_tonne_km','lcoh_fully_loaded_per_tonne','h2_breakeven_per_tonne',
            'profit','total_h2_exported_tonnes_yr','total_ch4_pipeline_length_km','payback_years']
    for k in keys:
        if k in summary_df.columns:
            _hist1(summary_df[k], f'Distribution of {k}', f'{save_prefix}{k}.png')
