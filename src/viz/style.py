import matplotlib as mpl
def apply_publication_style():
    mpl.rcParams.update({
        'figure.figsize': (8, 5),
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'savefig.dpi': 200,
        'font.family': 'DejaVu Sans',
    })
