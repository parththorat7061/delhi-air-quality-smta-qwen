"""
Visualization module for time series forecasting results.
Creates publication-quality figures for model comparison and diagnostics.
"""

import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional, List
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from config import FIGURES_DIR, DPI, STYLE, COLOR_PALETTE

logger = logging.getLogger(__name__)
plt.style.use(STYLE)


def plot_actual_vs_forecast(y_actual: pd.Series, y_forecast: pd.Series,
                            model_name: str, save_path: Optional[Path] = None) -> plt.Figure:
    """Plot actual vs forecasted values."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(y_actual.index, y_actual.values, 'b-', linewidth=1, label='Actual', alpha=0.7)
    ax.plot(y_forecast.index, y_forecast.values, 'r--', linewidth=2, label='Forecast')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('AQI')
    ax.set_title(f'{model_name}: Actual vs Forecasted AQI', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved actual vs forecast plot to {save_path}")
    
    return fig


def plot_residuals(residuals: pd.Series, model_name: str,
                   save_dir: Path = FIGURES_DIR) -> Dict[str, Path]:
    """Create residual diagnostic plots."""
    paths = {}
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Residuals over time
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(residuals.index, residuals.values, linewidth=0.5, color=COLOR_PALETTE['secondary'])
    ax.axhline(y=0, color='r', linestyle='-', linewidth=1)
    ax.set_xlabel('Date')
    ax.set_ylabel('Residual')
    ax.set_title(f'{model_name}: Residuals Over Time')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = save_dir / f'{model_name.replace(" ", "_")}_residuals_time.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    paths['residuals_time'] = path
    plt.close()
    
    # 2. Residual histogram with KDE
    fig, ax = plt.subplots(figsize=(10, 6))
    residuals.hist(bins=30, density=True, alpha=0.7, color=COLOR_PALETTE['primary'], ax=ax)
    residuals.plot.kde(ax=ax, linewidth=2, color=COLOR_PALETTE['secondary'])
    ax.set_xlabel('Residual')
    ax.set_ylabel('Density')
    ax.set_title(f'{model_name}: Residual Distribution')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = save_dir / f'{model_name.replace(" ", "_")}_residuals_histogram.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    paths['residuals_histogram'] = path
    plt.close()
    
    # 3. Residual ACF
    fig, ax = plt.subplots(figsize=(12, 4))
    plot_acf(residuals.dropna(), lags=30, ax=ax, alpha=0.05)
    ax.set_title(f'{model_name}: Residual ACF')
    plt.tight_layout()
    path = save_dir / f'{model_name.replace(" ", "_")}_residuals_acf.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    paths['residuals_acf'] = path
    plt.close()
    
    return paths


def plot_model_comparison_bar(comparison_df: pd.DataFrame, metric: str = 'RMSE',
                              top_n: int = 15, save_path: Optional[Path] = None) -> plt.Figure:
    """Create bar chart comparing models by metric."""
    df_sorted = comparison_df.sort_values(metric).head(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(df_sorted)))
    bars = ax.barh(range(len(df_sorted)), df_sorted[metric], color=colors)
    
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['model_name'], fontsize=9)
    ax.set_xlabel(metric)
    ax.set_title(f'Model Comparison by {metric} (Lower is Better)', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        ax.text(row[metric] + 0.01 * row[metric], i, f'{row[metric]:.2f}', 
                va='center', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved model comparison chart to {save_path}")
    
    return fig


def plot_best_model_forecast(y_test: pd.Series, best_forecast: pd.Series,
                             best_model_name: str, save_path: Optional[Path] = None) -> plt.Figure:
    """Plot the best model's forecast with confidence emphasis."""
    fig, ax = plt.subplots(figsize=(16, 7))
    
    ax.plot(y_test.index, y_test.values, 'b-', linewidth=1.5, label='Actual AQI', alpha=0.8)
    ax.plot(best_forecast.index, best_forecast.values, 'r-', linewidth=2, 
            label=f'Forecast ({best_model_name})', alpha=0.9)
    
    # Fill between for visual emphasis
    ax.fill_between(best_forecast.index, y_test.values, best_forecast.values, 
                    alpha=0.2, color='gray', label='Forecast Error')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('AQI', fontsize=12)
    ax.set_title(f'Best Model Forecast: {best_model_name}', fontsize=16, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved best model forecast to {save_path}")
    
    return fig


def create_all_visualizations(all_results: Dict, y_test: pd.Series, y_train: pd.Series,
                             comparison_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Dict:
    """Create all visualization outputs."""
    logger.info("=" * 60)
    logger.info("Creating visualizations")
    logger.info("=" * 60)
    
    output_paths = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Actual vs forecast for each model
    logger.info("Creating actual vs forecast plots...")
    for model_name, result in all_results.items():
        if result.get('forecast') is not None:
            try:
                forecast = result['forecast']
                # Align indices
                common_idx = y_test.index.intersection(forecast.index)
                if len(common_idx) > 0:
                    path = output_dir / f'actual_vs_forecast_{model_name.replace(" ", "_")}.png'
                    plot_actual_vs_forecast(
                        y_test.loc[common_idx], 
                        forecast.loc[common_idx],
                        model_name, 
                        save_path=path
                    )
                    output_paths[f'forecast_{model_name}'] = path
                    
                    # Create residual plots
                    residuals = y_test.loc[common_idx] - forecast.loc[common_idx]
                    residual_paths = plot_residuals(residuals, model_name, output_dir / 'residuals')
                    output_paths.update({f'{model_name}_{k}': v for k, v in residual_paths.items()})
            except Exception as e:
                logger.warning(f"Could not create plots for {model_name}: {str(e)}")
    
    # 2. Model comparison bar chart
    logger.info("Creating model comparison chart...")
    for metric in ['RMSE', 'MAE', 'MAPE']:
        if metric in comparison_df.columns:
            path = output_dir / f'model_comparison_{metric.lower()}.png'
            plot_model_comparison_bar(comparison_df, metric=metric, save_path=path)
            output_paths[f'comparison_{metric}'] = path
    
    # 3. Best model forecast
    if not comparison_df.empty and 'RMSE' in comparison_df.columns:
        best_model = comparison_df.loc[comparison_df['RMSE'].idxmin(), 'model_name']
        
        if best_model in all_results and all_results[best_model].get('forecast') is not None:
            best_forecast = all_results[best_model]['forecast']
            common_idx = y_test.index.intersection(best_forecast.index)
            
            if len(common_idx) > 0:
                path = output_dir / 'best_model_forecast.png'
                plot_best_model_forecast(
                    y_test.loc[common_idx],
                    best_forecast.loc[common_idx],
                    best_model,
                    save_path=path
                )
                output_paths['best_forecast'] = path
    
    logger.info("=" * 60)
    logger.info(f"Created {len(output_paths)} visualization outputs")
    logger.info("=" * 60)
    
    return output_paths
