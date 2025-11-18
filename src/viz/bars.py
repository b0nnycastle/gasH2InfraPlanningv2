import numpy as np, pandas as pd, matplotlib.pyplot as plt

def plot_suite_bars(summary_df, save_path):
    """Bar charts for selected metrics with mean and quartiles, grouped by scenario type."""
    metrics = [
        'samt_h2_per_tonne_km','samt_ch4_per_tonne_km','lcoh_export',
        'h2_breakeven_per_tonne','profit','total_h2_exported_tonnes_yr',
        'total_ch4_pipeline_length_km','payback_years'
    ]
    data = summary_df.copy()
    data = data[[m for m in metrics if m in data.columns]]
    desc = data.describe(percentiles=[0.25,0.5,0.75]).T  # mean, 25/50/75%
    labels = desc.index.tolist()
    means = desc['mean'].values
    q25 = desc['25%'].values
    q75 = desc['75%'].values

    fig, ax = plt.subplots(figsize=(10,6))
    x = np.arange(len(labels))
    ax.bar(x, means)
    ax.vlines(x, q25, q75, linewidth=4)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_title('Scenario metrics: mean (bars) and interquartile range (lines)')
    ax.set_ylabel('Value')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
