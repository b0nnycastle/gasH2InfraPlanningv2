import numpy as np, matplotlib.pyplot as plt, pandas as pd

def plot_spider(summary_df, baseline_row, save_path):
    axes = [
        'samt_h2_per_tonne_km','samt_ch4_per_tonne_km','lcoh_fully_loaded_per_tonne',
        'h2_breakeven_per_tonne','profit','total_h2_exported_tonnes_yr',
        'total_ch4_pipeline_length_km','payback_years', 'total_ch4_to_bonny_tonnes_yr'
    ]
    axes = [a for a in axes if a in summary_df.columns]
    if not axes: return
    base = np.array([baseline_row[a] if pd.notna(baseline_row[a]) else np.nan for a in axes], dtype=float)
    # Compute ratios vs baseline for each row
    ratios = []
    for _, r in summary_df.iterrows():
        vals = []
        for i,a in enumerate(axes):
            b = base[i]
            v = r[a]
            if pd.isna(b) or abs(b)<1e-12 or pd.isna(v): vals.append(np.nan)
            else: vals.append(float(v)/float(b))
        ratios.append(vals)
    ratios = np.array(ratios, dtype=float)
    # polar
    N = len(axes)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += [angles[0]]
    fig, ax = plt.subplots(figsize=(8,8), subplot_kw=dict(polar=True))
    for row in ratios[1:]:
        y = np.append(row, row[0])
        ax.plot(angles, y)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(axes)
    ax.set_title('Sensitivity (ratio vs baseline)')
    fig.tight_layout(); fig.savefig(save_path, dpi=200); plt.close(fig)
