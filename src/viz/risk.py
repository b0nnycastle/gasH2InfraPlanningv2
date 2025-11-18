"""
Risk assessment visualization for investment analysis.

Creates visualizations showing how profit and other metrics vary with
post-investment price changes (when infrastructure is fixed).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, List, Dict


def plot_risk_curves(
    risk_df: pd.DataFrame,
    base_case_profit: float,
    price_col: str = 'price_value',
    metric_col: str = 'profit',
    price_key: str = 'h2_price_per_tonne',
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6),
    title: Optional[str] = None,
    show_breakeven: bool = True,
    show_percentiles: bool = True
):
    """
    Plot investment risk curve showing how profit varies with post-investment price changes.

    Args:
        risk_df: DataFrame with investment risk results
                 Must have columns: price_col, metric_col
        base_case_profit: Base case profit for reference
        price_col: Column name with price values
        metric_col: Column name with metric values (typically 'profit')
        price_key: Name of price parameter being varied
        save_path: Optional path to save figure
        figsize: Figure size (width, height)
        title: Optional custom title
        show_breakeven: Whether to mark breakeven point (profit = 0)
        show_percentiles: Whether to shade profit regions

    Returns:
        matplotlib Figure object
    """
    if risk_df.empty or price_col not in risk_df.columns or metric_col not in risk_df.columns:
        print(f"Warning: Insufficient data for risk curve")
        return None

    df = risk_df.sort_values(price_col).copy()

    fig, ax = plt.subplots(figsize=figsize)

    # Plot main curve
    ax.plot(df[price_col], df[metric_col], 'o-', linewidth=2.5,
            markersize=8, color='#2E86AB', label='Profit vs Price')

    # Add base case reference
    ax.axhline(y=base_case_profit, color='green', linestyle='--',
               linewidth=1.5, alpha=0.7, label=f'Base case profit: ${base_case_profit/1e9:.2f}B')

    # Add breakeven line if requested
    if show_breakeven:
        ax.axhline(y=0, color='red', linestyle='--',
                   linewidth=1.5, alpha=0.7, label='Breakeven (profit = 0)')

        # Find and mark breakeven point by interpolation
        df_sorted = df.sort_values(price_col)
        if (df_sorted[metric_col].min() < 0) and (df_sorted[metric_col].max() > 0):
            # Interpolate to find breakeven price
            positive_rows = df_sorted[df_sorted[metric_col] >= 0]
            negative_rows = df_sorted[df_sorted[metric_col] < 0]

            if not positive_rows.empty and not negative_rows.empty:
                # Find closest points on either side of zero
                last_negative = negative_rows.iloc[-1]
                first_positive = positive_rows.iloc[0]

                # Linear interpolation
                p1, v1 = last_negative[price_col], last_negative[metric_col]
                p2, v2 = first_positive[price_col], first_positive[metric_col]
                breakeven_price = p1 + (0 - v1) * (p2 - p1) / (v2 - v1)

                ax.plot(breakeven_price, 0, 'r*', markersize=15, label=f'Breakeven: ${breakeven_price:.0f}/t')

    # Shade profitable and loss regions if requested
    if show_percentiles:
        # Shade positive profit region
        positive_mask = df[metric_col] >= 0
        if positive_mask.any():
            ax.fill_between(df.loc[positive_mask, price_col],
                           0, df.loc[positive_mask, metric_col],
                           alpha=0.2, color='green', label='Profitable region')

        # Shade loss region
        negative_mask = df[metric_col] < 0
        if negative_mask.any():
            ax.fill_between(df.loc[negative_mask, price_col],
                           0, df.loc[negative_mask, metric_col],
                           alpha=0.2, color='red', label='Loss region')

    # Formatting
    ax.set_xlabel(f'{price_key.replace("_", " ").title()}', fontsize=11, fontweight='bold')
    ax.set_ylabel('Profit ($)', fontsize=11, fontweight='bold')

    if title is None:
        title = f'Investment Risk Analysis: Profit Sensitivity to {price_key.replace("_", " ").title()}'
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)

    # Format y-axis as currency
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e9:.1f}B' if abs(x) >= 1e9 else f'${x/1e6:.0f}M'))

    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3, linestyle='--')

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Risk curve saved to: {save_path}")

    return fig


def plot_multi_price_risk(
    risk_results: Dict[str, pd.DataFrame],
    base_case_profit: float,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 8),
    title: Optional[str] = None
):
    """
    Plot multiple risk curves on the same axes (e.g., H2 price risk vs CH4 price risk).

    Args:
        risk_results: Dict mapping price_key -> DataFrame with risk results
                     Each DataFrame must have columns: 'price_value', 'profit'
        base_case_profit: Base case profit for reference
        save_path: Optional path to save figure
        figsize: Figure size
        title: Optional custom title

    Returns:
        matplotlib Figure object
    """
    if not risk_results:
        print("Warning: No risk results provided")
        return None

    fig, ax = plt.subplots(figsize=figsize)

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    color_idx = 0

    for price_key, df in risk_results.items():
        if df.empty or 'price_value' not in df.columns or 'profit' not in df.columns:
            continue

        df_sorted = df.sort_values('price_value').copy()

        # Normalize price to percentage of base case for comparison
        base_price = df_sorted['price_value'].median()
        df_sorted['price_pct'] = (df_sorted['price_value'] / base_price - 1) * 100

        color = colors[color_idx % len(colors)]
        ax.plot(df_sorted['price_pct'], df_sorted['profit']/1e9, 'o-',
                linewidth=2, markersize=6, color=color,
                label=price_key.replace('_', ' ').title())

        color_idx += 1

    # Add base case and breakeven references
    ax.axhline(y=base_case_profit/1e9, color='green', linestyle='--',
               linewidth=1.5, alpha=0.7, label=f'Base case: ${base_case_profit/1e9:.2f}B')
    ax.axhline(y=0, color='red', linestyle='--',
               linewidth=1.5, alpha=0.7, label='Breakeven')
    ax.axvline(x=0, color='gray', linestyle=':', linewidth=1, alpha=0.5)

    # Formatting
    ax.set_xlabel('Price Change from Base Case (%)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Profit ($B)', fontsize=11, fontweight='bold')

    if title is None:
        title = 'Multi-Price Investment Risk Analysis'
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)

    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3, linestyle='--')

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multi-price risk curve saved to: {save_path}")

    return fig


def calculate_risk_metrics(
    risk_df: pd.DataFrame,
    base_case_profit: float,
    price_col: str = 'price_value',
    metric_col: str = 'profit',
    confidence_level: float = 0.05
):
    """
    Calculate risk metrics from investment risk analysis results.

    Args:
        risk_df: DataFrame with risk results
        base_case_profit: Base case profit
        price_col: Column name with price values
        metric_col: Column name with metric values
        confidence_level: Confidence level for VaR (default 0.05 = 5%)

    Returns:
        dict: Risk metrics including VaR, breakeven price, downside risk
    """
    if risk_df.empty:
        return {}

    df = risk_df.sort_values(price_col).copy()

    # Breakeven price (profit = 0)
    breakeven_price = np.nan
    if (df[metric_col].min() < 0) and (df[metric_col].max() > 0):
        # Interpolate
        df_sorted = df.sort_values(price_col)
        for i in range(len(df_sorted) - 1):
            v1, v2 = df_sorted.iloc[i][metric_col], df_sorted.iloc[i+1][metric_col]
            p1, p2 = df_sorted.iloc[i][price_col], df_sorted.iloc[i+1][price_col]
            if v1 <= 0 <= v2 or v2 <= 0 <= v1:
                breakeven_price = p1 + (0 - v1) * (p2 - p1) / (v2 - v1)
                break

    # Value at Risk (VaR) - worst case at confidence level
    var_idx = int(len(df) * confidence_level)
    if var_idx < len(df):
        var_profit = df.iloc[var_idx][metric_col]
    else:
        var_profit = df[metric_col].min()

    # Downside risk: percentage of scenarios with negative profit
    downside_scenarios = (df[metric_col] < 0).sum()
    downside_pct = (downside_scenarios / len(df)) * 100 if len(df) > 0 else 0

    # Profit range
    profit_range = df[metric_col].max() - df[metric_col].min()
    profit_volatility = df[metric_col].std()

    # Best and worst cases
    best_case_price = df.loc[df[metric_col].idxmax(), price_col]
    best_case_profit = df[metric_col].max()
    worst_case_price = df.loc[df[metric_col].idxmin(), price_col]
    worst_case_profit = df[metric_col].min()

    metrics = {
        'breakeven_price': breakeven_price,
        'var_profit_5pct': var_profit,
        'downside_risk_pct': downside_pct,
        'profit_range': profit_range,
        'profit_volatility': profit_volatility,
        'best_case_price': best_case_price,
        'best_case_profit': best_case_profit,
        'worst_case_price': worst_case_price,
        'worst_case_profit': worst_case_profit,
        'upside_potential_pct': ((best_case_profit - base_case_profit) / abs(base_case_profit) * 100) if base_case_profit != 0 else np.inf,
        'downside_risk_amt': base_case_profit - worst_case_profit,
    }

    return metrics
