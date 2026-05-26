"""
Stationarity testing module for time series analysis.
Implements ADF, KPSS tests and interprets results.
"""

import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Optional, Dict
from statsmodels.tsa.stattools import adfuller as adf, kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from config import ALPHA, MAX_LAG, FIGURES_DIR, TABLES_DIR, TARGET_COLUMN, STYLE

logger = logging.getLogger(__name__)
plt.style.use(STYLE)


def augmented_dickey_fuller_test(series: pd.Series,
                                  significance_level: float = ALPHA) -> Dict:
    """
    Perform Augmented Dickey-Fuller test for stationarity.
    
    Null Hypothesis (H0): Series has a unit root (non-stationary)
    Alternative Hypothesis (H1): Series is stationary
    
    Args:
        series: Time series data
        significance_level: Significance level for the test
        
    Returns:
        Dictionary with test results
    """
    logger.info("Performing Augmented Dickey-Fuller test...")
    
    # Perform ADF test
    result = adf(series, regression='c', nlags='auto', autolag='AIC')
    
    adf_statistic = result[0]
    p_value = result[1]
    critical_values = result[4]
    
    # Interpret result
    is_stationary = p_value < significance_level
    
    interpretation = (
        f"ADF Statistic: {adf_statistic:.4f}\n"
        f"P-value: {p_value:.4f}\n"
        f"Significance Level: {significance_level}\n"
        f"Critical Values:\n"
    )
    for key, value in critical_values.items():
        interpretation += f"  {key}: {value:.4f}\n"
    
    if is_stationary:
        interpretation += (
            f"\nConclusion: REJECT null hypothesis (p-value < {significance_level})\n"
            "The time series is STATIONARY."
        )
    else:
        interpretation += (
            f"\nConclusion: FAIL TO REJECT null hypothesis (p-value >= {significance_level})\n"
            "The time series is NON-STATIONARY.\n"
            "Consider differencing to achieve stationarity."
        )
    
    logger.info(f"ADF Test - Stationary: {is_stationary}, P-value: {p_value:.4f}")
    
    return {
        'test_name': 'Augmented Dickey-Fuller',
        'statistic': adf_statistic,
        'p_value': p_value,
        'critical_values': critical_values,
        'is_stationary': is_stationary,
        'interpretation': interpretation
    }


def kpss_test(series: pd.Series,
              significance_level: float = ALPHA) -> Dict:
    """
    Perform KPSS test for stationarity.
    
    Null Hypothesis (H0): Series is stationary
    Alternative Hypothesis (H1): Series has a unit root (non-stationary)
    
    Args:
        series: Time series data
        significance_level: Significance level for the test
        
    Returns:
        Dictionary with test results
    """
    logger.info("Performing KPSS test...")
    
    # Perform KPSS test
    try:
        result = kpss(series, regression='c', nlags='auto')
        
        kpss_statistic = result[0]
        p_value = result[1]
        critical_values = result[3]
        
        # Interpret result (opposite of ADF)
        is_stationary = p_value > significance_level
        
        interpretation = (
            f"KPSS Statistic: {kpss_statistic:.4f}\n"
            f"P-value: {p_value:.4f}\n"
            f"Significance Level: {significance_level}\n"
            f"Critical Values:\n"
        )
        for key, value in critical_values.items():
            interpretation += f"  {key}: {value:.4f}\n"
        
        if is_stationary:
            interpretation += (
                f"\nConclusion: FAIL TO REJECT null hypothesis (p-value > {significance_level})\n"
                "The time series is STATIONARY."
            )
        else:
            interpretation += (
                f"\nConclusion: REJECT null hypothesis (p-value <= {significance_level})\n"
                "The time series is NON-STATIONARY."
            )
        
        logger.info(f"KPSS Test - Stationary: {is_stationary}, P-value: {p_value:.4f}")
        
        return {
            'test_name': 'KPSS',
            'statistic': kpss_statistic,
            'p_value': p_value,
            'critical_values': critical_values,
            'is_stationary': is_stationary,
            'interpretation': interpretation
        }
    
    except Exception as e:
        logger.warning(f"KPSS test failed: {str(e)}")
        return {
            'test_name': 'KPSS',
            'error': str(e),
            'is_stationary': None,
            'interpretation': f"KPSS test failed: {str(e)}"
        }


def run_stationarity_tests(series: pd.Series,
                           significance_level: float = ALPHA) -> Dict:
    """
    Run both ADF and KPSS tests and provide combined interpretation.
    
    Args:
        series: Time series data
        significance_level: Significance level
        
    Returns:
        Dictionary with all test results and combined interpretation
    """
    logger.info("=" * 60)
    logger.info("Running comprehensive stationarity tests")
    logger.info("=" * 60)
    
    # Run both tests
    adf_result = augmented_dickey_fuller_test(series, significance_level)
    kpss_result = kpss_test(series, significance_level)
    
    # Combined interpretation
    adf_stationary = adf_result.get('is_stationary')
    kpss_stationary = kpss_result.get('is_stationary')
    
    if adf_stationary is True and kpss_stationary is True:
        combined_conclusion = "BOTH tests indicate the series is STATIONARY."
        recommendation = "No differencing required. Proceed with modeling."
    elif adf_stationary is False and kpss_stationary is False:
        combined_conclusion = "BOTH tests indicate the series is NON-STATIONARY."
        recommendation = "Differencing is required. Try first-order differencing."
    else:
        combined_conclusion = "Tests give CONFLICTING results."
        recommendation = (
            "When tests conflict, prefer the KPSS result.\n"
            "Consider visual inspection of the series and ACF plots.\n"
            "Try differencing if unsure."
        )
    
    combined_interpretation = (
        "=" * 60 + "\n"
        "COMBINED STATIONARITY ANALYSIS\n"
        "=" * 60 + "\n\n"
        f"{combined_conclusion}\n\n"
        f"Recommendation: {recommendation}\n"
        "=" * 60
    )
    
    logger.info(combined_conclusion)
    
    return {
        'adf_result': adf_result,
        'kpss_result': kpss_result,
        'combined_conclusion': combined_conclusion,
        'recommendation': recommendation
    }


def plot_acf_pacf(series: pd.Series,
                  max_lag: int = MAX_LAG,
                  title: str = '',
                  save_path: Optional[Path] = None) -> plt.Figure:
    """
    Plot ACF and PACF for a time series.
    
    Args:
        series: Time series data
        max_lag: Maximum lag to display
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        matplotlib Figure object
    """
    logger.info(f"Plotting ACF and PACF (max lag: {max_lag})...")
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # ACF plot
    plot_acf(series, lags=max_lag, ax=axes[0], alpha=0.05, 
             title=f'Autocorrelation Function (ACF) - {title}')
    axes[0].grid(True, alpha=0.3)
    
    # PACF plot
    plot_pacf(series, lags=max_lag, ax=axes[1], alpha=0.05,
              title=f'Partial Autocorrelation Function (PACF) - {title}')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved ACF/PACF plot to {save_path}")
    
    return fig


def compute_differenced_series(series: pd.Series,
                                order: int = 1) -> pd.Series:
    """
    Compute differenced series.
    
    Args:
        series: Original time series
        order: Order of differencing
        
    Returns:
        Differenced series
    """
    logger.info(f"Computing {order}-order differenced series...")
    
    differenced = series.diff(order).dropna()
    
    logger.info(f"Original length: {len(series)}, After differencing: {len(differenced)}")
    
    return differenced


def analyze_differencing(series: pd.Series,
                         target_col: str = TARGET_COLUMN,
                         save_dir: Path = FIGURES_DIR) -> Dict:
    """
    Analyze the effect of differencing on stationarity.
    
    Args:
        series: Original time series
        target_col: Name of target variable
        save_dir: Directory to save plots
        
    Returns:
        Dictionary with differencing analysis results
    """
    logger.info("=" * 60)
    logger.info("Analyzing differencing for stationarity")
    logger.info("=" * 60)
    
    results = {}
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Test original series
    logger.info("\n--- Testing ORIGINAL series ---")
    results['original'] = run_stationarity_tests(series)
    
    # Plot ACF/PACF for original
    path = save_dir / f'{target_col}_acf_pacf_original.png'
    plot_acf_pacf(series, title='Original', save_path=path)
    results['original_acf_pacf_path'] = path
    
    # Test first-order differenced series
    logger.info("\n--- Testing FIRST-ORDER DIFFERENCED series ---")
    diff_1 = compute_differenced_series(series, order=1)
    results['diff_1'] = run_stationarity_tests(diff_1)
    
    # Plot ACF/PACF for first-order differenced
    path = save_dir / f'{target_col}_acf_pacf_diff1.png'
    plot_acf_pacf(diff_1, title='First-Order Differenced', save_path=path)
    results['diff_1_acf_pacf_path'] = path
    
    # Test second-order differenced series (if needed)
    if not results['diff_1']['adf_result'].get('is_stationary', False):
        logger.info("\n--- Testing SECOND-ORDER DIFFERENCED series ---")
        diff_2 = compute_differenced_series(series, order=2)
        results['diff_2'] = run_stationarity_tests(diff_2)
        
        # Plot ACF/PACF for second-order differenced
        path = save_dir / f'{target_col}_acf_pacf_diff2.png'
        plot_acf_pacf(diff_2, title='Second-Order Differenced', save_path=path)
        results['diff_2_acf_pacf_path'] = path
    
    # Determine optimal differencing order
    if results['original']['adf_result'].get('is_stationary', False):
        optimal_d = 0
        logger.info("Optimal differencing order: d=0 (no differencing needed)")
    elif results['diff_1']['adf_result'].get('is_stationary', False):
        optimal_d = 1
        logger.info("Optimal differencing order: d=1")
    elif 'diff_2' in results and results['diff_2']['adf_result'].get('is_stationary', False):
        optimal_d = 2
        logger.info("Optimal differencing order: d=2")
    else:
        optimal_d = 1  # Default to 1 if uncertain
        logger.info("Could not achieve clear stationarity. Using d=1 by default.")
    
    results['optimal_d'] = optimal_d
    
    # Save stationarity test results to CSV
    stationarity_summary = pd.DataFrame([
        {
            'Series': 'Original',
            'ADF_Statistic': results['original']['adf_result'].get('statistic'),
            'ADF_PValue': results['original']['adf_result'].get('p_value'),
            'ADF_Stationary': results['original']['adf_result'].get('is_stationary'),
            'KPSS_Statistic': results['original']['kpss_result'].get('statistic'),
            'KPSS_PValue': results['original']['kpss_result'].get('p_value'),
            'KPSS_Stationary': results['original']['kpss_result'].get('is_stationary')
        },
        {
            'Series': 'First-Order Differenced',
            'ADF_Statistic': results['diff_1']['adf_result'].get('statistic'),
            'ADF_PValue': results['diff_1']['adf_result'].get('p_value'),
            'ADF_Stationary': results['diff_1']['adf_result'].get('is_stationary'),
            'KPSS_Statistic': results['diff_1']['kpss_result'].get('statistic'),
            'KPSS_PValue': results['diff_1']['kpss_result'].get('p_value'),
            'KPSS_Stationary': results['diff_1']['kpss_result'].get('is_stationary')
        }
    ])
    
    if 'diff_2' in results:
        stationarity_summary.loc[len(stationarity_summary)] = {
            'Series': 'Second-Order Differenced',
            'ADF_Statistic': results['diff_2']['adf_result'].get('statistic'),
            'ADF_PValue': results['diff_2']['adf_result'].get('p_value'),
            'ADF_Stationary': results['diff_2']['adf_result'].get('is_stationary'),
            'KPSS_Statistic': results['diff_2']['kpss_result'].get('statistic'),
            'KPSS_PValue': results['diff_2']['kpss_result'].get('p_value'),
            'KPSS_Stationary': results['diff_2']['kpss_result'].get('is_stationary')
        }
    
    csv_path = save_dir.parent.parent / 'tables' / 'stationarity_tests.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    stationarity_summary.to_csv(csv_path, index=False)
    results['stationarity_summary_path'] = csv_path
    
    logger.info("=" * 60)
    logger.info(f"Differencing analysis complete. Optimal d={optimal_d}")
    logger.info("=" * 60)
    
    return results
