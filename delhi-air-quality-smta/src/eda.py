"""
Exploratory Data Analysis module for Delhi Air Quality dataset.
Generates comprehensive visualizations and statistical summaries.
"""

import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List

from config import (
    TARGET_COLUMN, POLLUTANT_COLUMNS, FIGURES_DIR, TABLES_DIR,
    FIG_SIZE, DPI, STYLE, COLOR_PALETTE
)

logger = logging.getLogger(__name__)

# Set plot style
plt.style.use(STYLE)


def plot_target_over_time(df: pd.DataFrame,
                          target_col: str = TARGET_COLUMN,
                          save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot the target variable (AQI) over time.
    
    Args:
        df: DataFrame with datetime index
        target_col: Target column name
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting target variable over time...")
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    ax.plot(df.index, df[target_col], linewidth=0.8, color=COLOR_PALETTE['primary'])
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('AQI', fontsize=12)
    ax.set_title('Delhi Air Quality Index (AQI) Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add rolling mean
    rolling_mean = df[target_col].rolling(window=30).mean()
    ax.plot(df.index, rolling_mean, 'r--', linewidth=2, label='30-day Rolling Mean')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def plot_pollutants_over_time(df: pd.DataFrame,
                              pollutant_cols: List[str] = None,
                              save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot all pollutant concentrations over time.
    
    Args:
        df: DataFrame with datetime index
        pollutant_cols: List of pollutant columns
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting pollutants over time...")
    
    if pollutant_cols is None:
        pollutant_cols = POLLUTANT_COLUMNS
    
    # Filter available columns
    available_cols = [col for col in pollutant_cols if col in df.columns]
    
    if not available_cols:
        logger.warning("No pollutant columns found.")
        return None
    
    n_plots = len(available_cols)
    n_cols = 2
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten() if n_plots > 1 else [axes]
    
    for idx, col in enumerate(available_cols):
        ax = axes[idx]
        ax.plot(df.index, df[col], linewidth=0.8, color=COLOR_PALETTE['secondary'])
        ax.set_xlabel('Date')
        ax.set_ylabel(col.upper())
        ax.set_title(f'{col.upper()} Concentration Over Time', fontsize=11)
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for idx in range(len(available_cols), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def plot_monthly_seasonality(df: pd.DataFrame,
                             target_col: str = TARGET_COLUMN,
                             save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot monthly seasonality pattern of AQI.
    
    Args:
        df: DataFrame with datetime index
        target_col: Target column name
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting monthly seasonality...")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Box plot by month
    df_copy = df.copy()
    df_copy['month'] = df_copy.index.month
    
    month_order = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    sns.boxplot(data=df_copy, x='month', y=target_col, 
                order=month_order, ax=axes[0], palette='viridis')
    axes[0].set_xlabel('Month')
    axes[0].set_ylabel('AQI')
    axes[0].set_title('Monthly AQI Distribution', fontsize=12, fontweight='bold')
    axes[0].set_xticklabels(month_names, rotation=45)
    axes[0].grid(True, alpha=0.3)
    
    # Line plot with mean and std
    monthly_stats = df_copy.groupby('month')[target_col].agg(['mean', 'std']).reset_index()
    axes[1].plot(monthly_stats['month'], monthly_stats['mean'], 
                 'o-', linewidth=2, color=COLOR_PALETTE['primary'], markersize=8)
    axes[1].fill_between(
        monthly_stats['month'],
        monthly_stats['mean'] - monthly_stats['std'],
        monthly_stats['mean'] + monthly_stats['std'],
        alpha=0.3, color=COLOR_PALETTE['primary']
    )
    axes[1].set_xlabel('Month')
    axes[1].set_ylabel('AQI')
    axes[1].set_title('Monthly AQI Mean ± Std Dev', fontsize=12, fontweight='bold')
    axes[1].set_xticks(month_order)
    axes[1].set_xticklabels(month_names, rotation=45)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def plot_weekday_pattern(df: pd.DataFrame,
                         target_col: str = TARGET_COLUMN,
                         save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot weekday vs weekend AQI patterns.
    
    Args:
        df: DataFrame with datetime index
        target_col: Target column name
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting weekday pattern...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    df_copy = df.copy()
    df_copy['dayofweek'] = df_copy.index.dayofweek
    
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    
    # Box plot by day of week
    sns.boxplot(data=df_copy, x='dayofweek', y=target_col, 
                order=range(7), ax=axes[0], palette='coolwarm')
    axes[0].set_xlabel('Day of Week')
    axes[0].set_ylabel('AQI')
    axes[0].set_title('AQI Distribution by Day of Week', fontsize=12, fontweight='bold')
    axes[0].set_xticklabels(day_names)
    axes[0].grid(True, alpha=0.3)
    
    # Weekday vs Weekend comparison
    df_copy['is_weekend'] = df_copy['dayofweek'].apply(lambda x: 'Weekend' if x >= 5 else 'Weekday')
    sns.boxplot(data=df_copy, x='is_weekend', y=target_col, 
                order=['Weekday', 'Weekend'], ax=axes[1], palette='Set2')
    axes[1].set_xlabel('')
    axes[1].set_ylabel('AQI')
    axes[1].set_title('Weekday vs Weekend AQI', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def plot_holiday_comparison(df: pd.DataFrame,
                            target_col: str = TARGET_COLUMN,
                            holiday_col: str = 'holidays_count',
                            save_path: Optional[Path] = None) -> plt.Figure:
    """
    Compare AQI on holidays vs non-holidays.
    
    Args:
        df: DataFrame with datetime index
        target_col: Target column name
        holiday_col: Holiday count column name
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting holiday vs non-holiday comparison...")
    
    if holiday_col not in df.columns:
        logger.warning(f"Holiday column '{holiday_col}' not found.")
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    df_copy = df.copy()
    df_copy['is_holiday'] = df_copy[holiday_col].apply(lambda x: 'Holiday' if x > 0 else 'Non-Holiday')
    
    # Box plot
    sns.boxplot(data=df_copy, x='is_holiday', y=target_col, 
                order=['Non-Holiday', 'Holiday'], ax=axes[0], palette='Set3')
    axes[0].set_xlabel('')
    axes[0].set_ylabel('AQI')
    axes[0].set_title('AQI: Holiday vs Non-Holiday', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Violin plot
    sns.violinplot(data=df_copy, x='is_holiday', y=target_col, 
                   order=['Non-Holiday', 'Holiday'], ax=axes[1], palette='Pastel1')
    axes[1].set_xlabel('')
    axes[1].set_ylabel('AQI')
    axes[1].set_title('AQI Distribution: Holiday vs Non-Holiday', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def plot_correlation_heatmap(df: pd.DataFrame,
                             columns: List[str] = None,
                             save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot correlation heatmap for numeric variables.
    
    Args:
        df: DataFrame with all columns
        columns: Specific columns to include
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting correlation heatmap...")
    
    if columns is None:
        # Default: target + pollutants
        columns = [TARGET_COLUMN] + POLLUTANT_COLUMNS
    
    # Filter available columns
    available_cols = [col for col in columns if col in df.columns]
    
    if len(available_cols) < 2:
        logger.warning("Not enough columns for correlation analysis.")
        return None
    
    # Calculate correlation
    corr_matrix = df[available_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8})
    
    ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def plot_pollutant_distributions(df: pd.DataFrame,
                                 pollutant_cols: List[str] = None,
                                 save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot distribution histograms for all pollutants.
    
    Args:
        df: DataFrame with all columns
        pollutant_cols: List of pollutant columns
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting pollutant distributions...")
    
    if pollutant_cols is None:
        pollutant_cols = POLLUTANT_COLUMNS
    
    available_cols = [col for col in pollutant_cols if col in df.columns]
    
    if not available_cols:
        logger.warning("No pollutant columns found.")
        return None
    
    n_plots = len(available_cols)
    n_cols = 2
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    axes = axes.flatten() if n_plots > 1 else [axes]
    
    for idx, col in enumerate(available_cols):
        ax = axes[idx]
        sns.histplot(data=df, x=col, kde=True, ax=ax, color=COLOR_PALETTE['tertiary'])
        ax.set_xlabel(col.upper())
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution of {col.upper()}', fontsize=11)
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for idx in range(len(available_cols), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def plot_rolling_statistics(df: pd.DataFrame,
                            target_col: str = TARGET_COLUMN,
                            windows: List[int] = [7, 30],
                            save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot rolling mean and rolling standard deviation.
    
    Args:
        df: DataFrame with datetime index
        target_col: Target column name
        windows: List of window sizes
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info("Plotting rolling statistics...")
    
    n_windows = len(windows)
    fig, axes = plt.subplots(n_windows, 2, figsize=(16, 5 * n_windows))
    
    if n_windows == 1:
        axes = [axes]
    
    for idx, window in enumerate(windows):
        # Rolling mean
        rolling_mean = df[target_col].rolling(window=window).mean()
        
        # Rolling std
        rolling_std = df[target_col].rolling(window=window).std()
        
        # Plot rolling mean
        axes[idx][0].plot(df.index, df[target_col], alpha=0.5, label='Original', linewidth=0.5)
        axes[idx][0].plot(df.index, rolling_mean, 'r-', linewidth=2, label=f'{window}-day Rolling Mean')
        axes[idx][0].set_xlabel('Date')
        axes[idx][0].set_ylabel('AQI')
        axes[idx][0].set_title(f'{window}-day Rolling Mean', fontsize=12, fontweight='bold')
        axes[idx][0].legend()
        axes[idx][0].grid(True, alpha=0.3)
        
        # Plot rolling std
        axes[idx][1].plot(df.index, rolling_std, 'g-', linewidth=2)
        axes[idx][1].set_xlabel('Date')
        axes[idx][1].set_ylabel('Std Dev')
        axes[idx][1].set_title(f'{window}-day Rolling Standard Deviation', fontsize=12, fontweight='bold')
        axes[idx][1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    
    return fig


def generate_summary_statistics(df: pd.DataFrame,
                                save_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Generate summary statistics table.
    
    Args:
        df: DataFrame with all columns
        save_path: Path to save CSV
        
    Returns:
        DataFrame with summary statistics
    """
    logger.info("Generating summary statistics...")
    
    # Numeric columns only
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Calculate statistics
    stats = numeric_df.describe().transpose()
    
    # Add additional statistics
    stats['skewness'] = numeric_df.skew()
    stats['kurtosis'] = numeric_df.kurtosis()
    stats['missing_count'] = numeric_df.isnull().sum()
    stats['missing_pct'] = (numeric_df.isnull().sum() / len(df) * 100).round(2)
    
    if save_path:
        stats.to_csv(save_path)
        logger.info(f"Saved summary statistics to {save_path}")
    
    return stats


def run_full_eda(df: pd.DataFrame,
                 output_dir: Path = FIGURES_DIR,
                 tables_dir: Path = TABLES_DIR) -> dict:
    """
    Run complete EDA pipeline and save all outputs.
    
    Args:
        df: DataFrame with datetime index
        output_dir: Directory for saving figures
        tables_dir: Directory for saving tables
        
    Returns:
        Dictionary with paths to all generated outputs
    """
    logger.info("=" * 60)
    logger.info("Running full Exploratory Data Analysis")
    logger.info("=" * 60)
    
    output_paths = {}
    
    # Ensure directories exist
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Target over time
    path = output_dir / 'aqi_over_time.png'
    plot_target_over_time(df, save_path=path)
    output_paths['aqi_over_time'] = path
    
    # 2. Pollutants over time
    path = output_dir / 'pollutants_over_time.png'
    plot_pollutants_over_time(df, save_path=path)
    output_paths['pollutants_over_time'] = path
    
    # 3. Monthly seasonality
    path = output_dir / 'monthly_seasonality.png'
    plot_monthly_seasonality(df, save_path=path)
    output_paths['monthly_seasonality'] = path
    
    # 4. Weekday pattern
    path = output_dir / 'weekday_pattern.png'
    plot_weekday_pattern(df, save_path=path)
    output_paths['weekday_pattern'] = path
    
    # 5. Holiday comparison
    path = output_dir / 'holiday_comparison.png'
    plot_holiday_comparison(df, save_path=path)
    output_paths['holiday_comparison'] = path
    
    # 6. Correlation heatmap
    path = output_dir / 'correlation_heatmap.png'
    plot_correlation_heatmap(df, save_path=path)
    output_paths['correlation_heatmap'] = path
    
    # 7. Pollutant distributions
    path = output_dir / 'pollutant_distributions.png'
    plot_pollutant_distributions(df, save_path=path)
    output_paths['pollutant_distributions'] = path
    
    # 8. Rolling statistics
    path = output_dir / 'rolling_statistics.png'
    plot_rolling_statistics(df, save_path=path)
    output_paths['rolling_statistics'] = path
    
    # 9. Summary statistics table
    path = tables_dir / 'summary_statistics.csv'
    stats_df = generate_summary_statistics(df, save_path=path)
    output_paths['summary_statistics'] = path
    
    # 10. Missing values summary
    missing_df = df.isnull().sum()
    missing_df = missing_df[missing_df > 0].to_frame(name='missing_count')
    missing_df['missing_pct'] = (missing_df['missing_count'] / len(df) * 100).round(2)
    path = tables_dir / 'missing_values_summary.csv'
    missing_df.to_csv(path)
    output_paths['missing_values'] = path
    
    logger.info("=" * 60)
    logger.info("EDA completed successfully")
    logger.info(f"Generated {len(output_paths)} outputs")
    logger.info("=" * 60)
    
    return output_paths
