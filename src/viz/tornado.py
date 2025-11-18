"""
Tornado diagram visualization for sensitivity analysis.

A tornado diagram shows the impact of varying each parameter from low to high
on a target metric (e.g., profit), sorted by impact magnitude.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, List


def plot_tornado(
    sensitivity_df: pd.DataFrame,
    base_case_value: float,
    target_metric: str = 'profit',
    param_col: str = 'varied_param',
    param_value_col: str = 'param_value',
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    figsize: tuple = (10, 8),
    top_n: Optional[int] = None,
    show_values: bool = True
):
    """
    Create a tornado diagram showing sensitivity of target metric to parameter variations.

    Args:
        sensitivity_df: DataFrame with sensitivity analysis results
                        Must have columns: param_col, param_value_col, target_metric, 'success'
        base_case_value: Base case value of target metric for reference
        target_metric: Name of metric column to analyze (e.g., 'profit')
        param_col: Column name containing parameter names
        param_value_col: Column name containing parameter values
        save_path: Optional path to save figure
        title: Optional custom title
        figsize: Figure size (width, height)
        top_n: If specified, show only top N parameters by impact
        show_values: Whether to show numerical values on bars

    Returns:
        matplotlib Figure object
    """
    # Filter to successful scenarios
    df = sensitivity_df[sensitivity_df.get('success', True) == True].copy()

    if df.empty or target_metric not in df.columns:
        print(f"Warning: No data available for tornado diagram (metric: {target_metric})")
        return None

    # Group by parameter and find min/max values
    impacts = []
    for param in df[param_col].unique():
        param_df = df[df[param_col] == param].copy()

        if len(param_df) < 2:
            continue  # Need at least 2 points (low and high)

        # Get low and high values for this parameter
        low_row = param_df.loc[param_df[param_value_col].idxmin()]
        high_row = param_df.loc[param_df[param_value_col].idxmax()]

        low_value = float(low_row[target_metric])
        high_value = float(high_row[target_metric])

        # Calculate impact range
        impact_range = abs(high_value - low_value)

        impacts.append({
            'parameter': param,
            'low_metric': low_value,
            'high_metric': high_value,
            'impact_range': impact_range,
            'low_param': float(low_row[param_value_col]),
            'high_param': float(high_row[param_value_col]),
        })

    if not impacts:
        print(f"Warning: Insufficient data for tornado diagram")
        return None

    impacts_df = pd.DataFrame(impacts)

    # Sort by impact range (descending) - creates "tornado" shape
    impacts_df = impacts_df.sort_values('impact_range', ascending=True)  # ascending so largest is at top

    # Limit to top N if specified
    if top_n is not None and len(impacts_df) > top_n:
        impacts_df = impacts_df.tail(top_n)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Calculate bar positions
    y_pos = np.arange(len(impacts_df))
    param_labels = impacts_df['parameter'].tolist()

    # For each parameter, draw a bar from low to high
    for idx, (i, row) in enumerate(impacts_df.iterrows()):
        low_val = row['low_metric']
        high_val = row['high_metric']

        # Determine which side of base case each value falls
        left_val = min(low_val, high_val)
        right_val = max(low_val, high_val)

        # Calculate bar extents relative to base case
        left_extent = left_val - base_case_value
        right_extent = right_val - base_case_value

        # Draw bar from base case
        bar_width = right_extent - left_extent
        bar_start = left_extent

        # Color based on whether parameter increase causes metric increase
        if high_val > low_val:
            color = '#2E86AB'  # Blue for positive correlation
        else:
            color = '#A23B72'  # Red/purple for negative correlation

        ax.barh(y_pos[idx], bar_width, left=bar_start, height=0.8,
                color=color, alpha=0.7, edgecolor='black', linewidth=0.5)

        # Add value labels if requested
        if show_values:
            # Format parameter range
            param_range_str = f"[{row['low_param']:.2g} - {row['high_param']:.2g}]"

            # Add small text showing parameter range
            ax.text(right_extent + 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0]),
                   y_pos[idx], param_range_str,
                   va='center', ha='left', fontsize=7, style='italic')

    # Add vertical line at base case
    ax.axvline(x=0, color='black', linewidth=2, linestyle='--', label=f'Base case: {base_case_value:,.0f}')

    # Formatting
    ax.set_yticks(y_pos)
    ax.set_yticklabels(param_labels)
    ax.set_xlabel(f'Change in {target_metric.replace("_", " ").title()}', fontsize=11, fontweight='bold')
    ax.set_ylabel('Parameter', fontsize=11, fontweight='bold')

    if title is None:
        title = f'Tornado Diagram: Sensitivity of {target_metric.replace("_", " ").title()}'
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)

    ax.legend(loc='best')
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Tornado diagram saved to: {save_path}")

    return fig


def plot_tornado_multi_metric(
    sensitivity_df: pd.DataFrame,
    base_case_metrics: dict,
    target_metrics: List[str],
    param_col: str = 'varied_param',
    param_value_col: str = 'param_value',
    save_dir: Optional[str] = None,
    figsize: tuple = (10, 8),
    top_n: Optional[int] = 8
):
    """
    Create tornado diagrams for multiple target metrics.

    Args:
        sensitivity_df: DataFrame with sensitivity analysis results
        base_case_metrics: Dict with base case values for each metric
        target_metrics: List of metric names to create tornados for
        param_col: Column name containing parameter names
        param_value_col: Column name containing parameter values
        save_dir: Optional directory to save figures
        figsize: Figure size for each plot
        top_n: Number of top parameters to show per metric

    Returns:
        dict: {metric_name: matplotlib Figure object}
    """
    import os

    figures = {}

    for metric in target_metrics:
        if metric not in base_case_metrics:
            print(f"Warning: Base case value for '{metric}' not found, skipping")
            continue

        if metric not in sensitivity_df.columns:
            print(f"Warning: Metric '{metric}' not in sensitivity results, skipping")
            continue

        base_val = base_case_metrics[metric]

        save_path = None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'tornado_{metric}.png')

        fig = plot_tornado(
            sensitivity_df=sensitivity_df,
            base_case_value=base_val,
            target_metric=metric,
            param_col=param_col,
            param_value_col=param_value_col,
            save_path=save_path,
            figsize=figsize,
            top_n=top_n
        )

        if fig is not None:
            figures[metric] = fig

    return figures
