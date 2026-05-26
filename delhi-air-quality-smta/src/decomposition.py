"""
Time series decomposition module.
Implements classical decomposition and STL decomposition.
"""

import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Dict
from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.tsa.stattools import acf

from config import (
    TARGET_COLUMN, SEASONAL_PERIOD_WEEKLY, SEASONAL_PERIOD_MONTHLY,
    SEASONAL_PERIOD_YEARLY, FIGURES_DIR, STYLE
)

logger = logging.getLogger(__name__)
plt.style.use(STYLE)


def classical_decomposition(series: pd.Series,
                            period: int = SEASONAL_PERIOD_WEEKLY,
                            model: str = 'additive') -> Dict:
    """
    Perform classical time series decomposition.
    
    Args:
        series: Time series data
        period: Seasonal period
        model: 'additive' or 'multiplicative'
        
    Returns:
        Dictionary with decomposition results
    """
    logger.info(f"Performing classical decomposition (period={period}, model={model})...")
    
    try:
        result = seasonal_decompose(series, model=model, period=period, extrapolate_trend='freq')
        
        logger.info("Classical decomposition completed successfully.")
        
        return {
            'method': 'classical',
            'model': model,
            'period': period,
            'observed': result.observed,
            'trend': result.trend,
            'seasonal': result.seasonal,
            'residual': result.resid,
            'result_object': result
        }
    
    except Exception as e:
        logger.warning(f"Classical decomposition failed: {str(e)}")
        return {
            'method': 'classical',
            'error': str(e),
            'observed': None
        }


def stl_decomposition(series: pd.Series,
                      period: int = SEASONAL_PERIOD_WEEKLY,
                      robust: bool = True) -> Dict:
    """
    Perform STL (Seasonal-Trend decomposition using LOESS) decomposition.
    More robust than classical decomposition.
    
    Args:
        series: Time series data
        period: Seasonal period
        robust: Whether to use robust decomposition
        
    Returns:
        Dictionary with decomposition results
    """
    logger.info(f"Performing STL decomposition (period={period}, robust={robust})...")
    
    try:
        stl = STL(series, period=period, robust=robust)
        result = stl.fit()
        
        logger.info("STL decomposition completed successfully.")
        
        return {
            'method': 'STL',
            'period': period,
            'robust': robust,
            'observed': result.observed,
            'trend': result.trend,
            'seasonal': result.seasonal,
            'residual': result.resid,
            'result_object': result
        }
    
    except Exception as e:
        logger.warning(f"STL decomposition failed: {str(e)}")
        return {
            'method': 'STL',
            'error': str(e),
            'observed': None
        }


def plot_decomposition(decomp_result: Dict,
                       title: str = '',
                       save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot time series decomposition components.
    
    Args:
        decomp_result: Dictionary with decomposition results
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting decomposition...")
    
    if decomp_result.get('observed') is None:
        logger.warning("No decomposition data to plot.")
        return None
    
    fig, axes = plt.subplots(4, 1, figsize=(16, 12))
    
    # Observed
    axes[0].plot(decomp_result['observed'].index, decomp_result['observed'].values, linewidth=0.8)
    axes[0].set_ylabel('Observed')
    axes[0].set_title(f'Observed - {title}')
    axes[0].grid(True, alpha=0.3)
    
    # Trend
    axes[1].plot(decomp_result['trend'].index, decomp_result['trend'].values, 
                 linewidth=2, color='red')
    axes[1].set_ylabel('Trend')
    axes[1].set_title('Trend Component')
    axes[1].grid(True, alpha=0.3)
    
    # Seasonal
    axes[2].plot(decomp_result['seasonal'].index, decomp_result['seasonal'].values,
                 linewidth=0.8, color='green')
    axes[2].set_ylabel('Seasonal')
    axes[2].set_title('Seasonal Component')
    axes[2].grid(True, alpha=0.3)
    
    # Residual
    axes[3].plot(decomp_result['residual'].index, decomp_result['residual'].values,
                 linewidth=0.5, color='orange')
    axes[3].set_ylabel('Residual')
    axes[3].set_title('Residual Component')
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved decomposition plot to {save_path}")
    
    return fig


def compare_decompositions(series: pd.Series,
                           periods: list = None,
                           save_dir: Path = FIGURES_DIR) -> Dict:
    """
    Compare decompositions with different seasonal periods.
    
    Args:
        series: Time series data
        periods: List of periods to try
        save_dir: Directory to save plots
        
    Returns:
        Dictionary with all decomposition results
    """
    logger.info("=" * 60)
    logger.info("Comparing decompositions with different periods")
    logger.info("=" * 60)
    
    if periods is None:
        periods = [
            SEASONAL_PERIOD_WEEKLY,
            SEASONAL_PERIOD_MONTHLY,
            SEASONAL_PERIOD_YEARLY
        ]
    
    save_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    
    for period in periods:
        logger.info(f"\n--- Testing period: {period} ---")
        
        # Try STL decomposition
        stl_result = stl_decomposition(series, period=period)
        
        if stl_result.get('observed') is not None:
            results[f'stl_period_{period}'] = stl_result
            
            # Save plot
            path = save_dir / f'stl_decomposition_period_{period}.png'
            plot_decomposition(stl_result, title=f'STL (Period={period})', save_path=path)
            results[f'stl_period_{period}_plot'] = path
    
    # Also do classical decomposition with best period
    best_period = periods[0]  # Default to weekly
    classical_result = classical_decomposition(series, period=best_period)
    
    if classical_result.get('observed') is not None:
        results[f'classical_period_{best_period}'] = classical_result
        
        # Save plot
        path = save_dir / f'classical_decomposition_period_{best_period}.png'
        plot_decomposition(classical_result, title=f'Classical (Period={best_period})', save_path=path)
        results[f'classical_period_{best_period}_plot'] = path
    
    logger.info("=" * 60)
    logger.info(f"Decomposition comparison complete. Tested periods: {periods}")
    logger.info("=" * 60)
    
    return results


def analyze_seasonality(series: pd.Series,
                        max_period: int = 30,
                        target_col: str = TARGET_COLUMN) -> Dict:
    """
    Analyze seasonality by examining ACF at different lags.
    
    Args:
        series: Time series data
        max_period: Maximum period to check
        target_col: Target column name
        
    Returns:
        Dictionary with seasonality analysis
    """
    logger.info("Analyzing seasonality patterns...")
    
    # Compute ACF
    acf_values = acf(series, nlags=max_period, fft=True)
    
    # Find peaks in ACF (potential seasonal periods)
    # Look for local maxima after lag 0
    peaks = []
    for i in range(2, max_period - 1):
        if acf_values[i] > acf_values[i-1] and acf_values[i] > acf_values[i+1]:
            if acf_values[i] > 0.3:  # Only consider significant peaks
                peaks.append((i, acf_values[i]))
    
    # Sort by ACF value
    peaks.sort(key=lambda x: x[1], reverse=True)
    
    logger.info(f"Detected potential seasonal periods: {[p[0] for p in peaks[:5]]}")
    
    return {
        'acf_values': acf_values,
        'peaks': peaks,
        'suggested_periods': [p[0] for p in peaks[:5]]
    }


def run_full_decomposition(series: pd.Series,
                           target_col: str = TARGET_COLUMN,
                           save_dir: Path = FIGURES_DIR) -> Dict:
    """
    Run complete decomposition analysis pipeline.
    
    Args:
        series: Time series data
        target_col: Target column name
        save_dir: Directory to save outputs
        
    Returns:
        Dictionary with all results
    """
    logger.info("=" * 60)
    logger.info("Running full decomposition analysis")
    logger.info("=" * 60)
    
    output_paths = {}
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Analyze seasonality patterns
    seasonality_analysis = analyze_seasonality(series, target_col=target_col)
    
    # 2. Compare decompositions with different periods
    periods_to_test = [7, 14, 30]  # Weekly, bi-weekly, monthly
    decomp_results = compare_decompositions(series, periods=periods_to_test, save_dir=save_dir)
    
    # Store paths
    for key, value in decomp_results.items():
        if key.endswith('_plot'):
            output_paths[key] = value
    
    # 3. Create combined seasonal subseries plot
    path = plot_seasonal_subseries(series, target_col=target_col, save_dir=save_dir)
    if path:
        output_paths['seasonal_subseries'] = path
    
    # 4. Save best decomposition result summary
    best_stl_key = f'stl_period_{SEASONAL_PERIOD_WEEKLY}'
    if best_stl_key in decomp_results:
        best_result = decomp_results[best_stl_key]
        
        # Calculate residual statistics
        residual = best_result['residual'].dropna()
        residual_stats = {
            'mean': residual.mean(),
            'std': residual.std(),
            'skewness': residual.skew(),
            'kurtosis': residual.kurtosis()
        }
        
        logger.info(f"Residual statistics from STL decomposition:")
        for stat, value in residual_stats.items():
            logger.info(f"  {stat}: {value:.4f}")
    
    logger.info("=" * 60)
    logger.info("Decomposition analysis completed")
    logger.info("=" * 60)
    
    return {
        'seasonality_analysis': seasonality_analysis,
        'decomposition_results': decomp_results,
        'output_paths': output_paths
    }


def plot_seasonal_subseries(series: pd.Series,
                            period: int = SEASONAL_PERIOD_MONTHLY,
                            target_col: str = TARGET_COLUMN,
                            save_dir: Path = FIGURES_DIR) -> Optional[Path]:
    """
    Create seasonal subseries plot (box plots for each period).
    
    Args:
        series: Time series data
        period: Seasonal period
        target_col: Target column name
        save_dir: Directory to save plot
        
    Returns:
        Path to saved figure
    """
    logger.info(f"Creating seasonal subseries plot (period={period})...")
    
    df = pd.DataFrame({'value': series})
    df['period_idx'] = (np.arange(len(series)) % period) + 1
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Create box plot for each period index
    unique_periods = sorted(df['period_idx'].unique())
    
    positions = range(1, len(unique_periods) + 1)
    data_by_period = [df[df['period_idx'] == p]['value'].values for p in unique_periods]
    
    bp = ax.boxplot(data_by_period, positions=positions, patch_artist=True)
    
    # Color the boxes
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(unique_periods)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_xlabel(f'Period Index (1-{period})')
    ax.set_ylabel(target_col.upper())
    ax.set_title(f'Seasonal Subseries Plot (Period={period})', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add mean line
    means = [df[df['period_idx'] == p]['value'].mean() for p in unique_periods]
    ax.plot(positions, means, 'r-o', linewidth=2, markersize=8, label='Mean')
    ax.legend()
    
    plt.tight_layout()
    
    save_path = save_dir / f'seasonal_subseries_period_{period}.png'
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved seasonal subseries plot to {save_path}")
    
    return save_path
