"""
Main pipeline module for Delhi Air Quality Time Series Forecasting.
Orchestrates the complete analysis workflow.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import sys
import os

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    IS_KAGGLE, OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, 
    TARGET_COLUMN, TRAIN_RATIO, SEASONAL_PERIOD_WEEKLY
)
from data_loader import load_and_preprocess
from preprocessing import prepare_modeling_data, train_test_split_chronological
from eda import run_full_eda
from stationarity import run_stationarity_tests, analyze_differencing
from decomposition import run_full_decomposition
from models_baseline import run_baseline_models
from models_arima import run_arima_models
from models_sarima import run_sarima_models
from models_sarimax import run_sarimax_models
from models_var import run_var_models
from evaluation import compare_models, get_best_model
from visualization import create_all_visualizations

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUT_DIR / 'pipeline.log')
    ]
)
logger = logging.getLogger(__name__)


def run_complete_pipeline(input_dir: Path = None, filename: str = None) -> Dict:
    """
    Run the complete time series forecasting pipeline.
    
    Args:
        input_dir: Path to input data directory
        filename: Specific filename to load
        
    Returns:
        Dictionary with all results and output paths
    """
    logger.info("=" * 80)
    logger.info("DELHI AIR QUALITY TIME SERIES FORECASTING PIPELINE")
    logger.info("Statistical Methods & Time Series Analysis (SMTA)")
    logger.info("=" * 80)
    
    if IS_KAGGLE:
        logger.info("Running on Kaggle environment")
    else:
        logger.info("Running in local environment")
    
    results = {}
    output_paths = {}
    
    # =========================================================================
    # STEP 1: DATA LOADING
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: DATA LOADING")
    logger.info("=" * 80)
    
    df, metadata = load_and_preprocess(input_dir=input_dir, filename=filename)
    results['data'] = df
    results['metadata'] = metadata
    
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Date range: {df.index.min()} to {df.index.max()}")
    logger.info(f"Columns: {list(df.columns)}")
    
    # Save metadata
    metadata_df = pd.DataFrame([metadata])
    metadata_path = TABLES_DIR / 'dataset_metadata.csv'
    metadata_df.to_csv(metadata_path, index=False)
    output_paths['metadata'] = metadata_path
    
    # =========================================================================
    # STEP 2: EXPLORATORY DATA ANALYSIS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 80)
    
    eda_outputs = run_full_eda(df, output_dir=FIGURES_DIR, tables_dir=TABLES_DIR)
    output_paths.update({f'eda_{k}': v for k, v in eda_outputs.items()})
    
    # =========================================================================
    # STEP 3: STATIONARITY TESTING
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: STATIONARITY TESTING")
    logger.info("=" * 80)
    
    y = df[TARGET_COLUMN].copy()
    stationarity_results = run_stationarity_tests(y)
    results['stationarity'] = stationarity_results
    
    # Analyze differencing
    diff_results = analyze_differencing(y, target_col=TARGET_COLUMN, save_dir=FIGURES_DIR)
    optimal_d = diff_results.get('optimal_d', 1)
    results['optimal_d'] = optimal_d
    output_paths['stationarity_summary'] = diff_results.get('stationarity_summary_path')
    
    # =========================================================================
    # STEP 4: TIME SERIES DECOMPOSITION
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: TIME SERIES DECOMPOSITION")
    logger.info("=" * 80)
    
    decomp_results = run_full_decomposition(y, target_col=TARGET_COLUMN, save_dir=FIGURES_DIR)
    results['decomposition'] = decomp_results
    output_paths.update(decomp_results.get('output_paths', {}))
    
    # =========================================================================
    # STEP 5: PREPROCESSING FOR MODELING
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: PREPROCESSING FOR MODELING")
    logger.info("=" * 80)
    
    X, y = prepare_modeling_data(df, create_lags=True, create_rolling=True, create_exog=True)
    
    # Chronological train-test split
    X_train, X_test, y_train, y_test = train_test_split_chronological(X, y, train_ratio=TRAIN_RATIO)
    
    results['X_train'] = X_train
    results['X_test'] = X_test
    results['y_train'] = y_train
    results['y_test'] = y_test
    
    logger.info(f"Training set: {len(y_train)} samples")
    logger.info(f"Test set: {len(y_test)} samples")
    
    # =========================================================================
    # STEP 6: BASELINE MODELS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: BASELINE MODELS")
    logger.info("=" * 80)
    
    baseline_results = run_baseline_models(y_train, y_test, seasonal_period=SEASONAL_PERIOD_WEEKLY)
    results['baseline'] = baseline_results
    
    # =========================================================================
    # STEP 7: ARIMA MODELS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: ARIMA MODELS")
    logger.info("=" * 80)
    
    arima_results = run_arima_models(y_train, y_test, d=optimal_d, use_auto=True)
    results['arima'] = arima_results
    
    # =========================================================================
    # STEP 8: SARIMA MODELS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 8: SARIMA MODELS")
    logger.info("=" * 80)
    
    sarima_results = run_sarima_models(
        y_train, y_test, 
        seasonal_period=SEASONAL_PERIOD_WEEKLY,
        use_auto=True
    )
    results['sarima'] = sarima_results
    
    # =========================================================================
    # STEP 9: SARIMAX/ARIMAX MODELS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 9: SARIMAX/ARIMAX MODELS")
    logger.info("=" * 80)
    
    sarimax_results = run_sarimax_models(
        y_train, y_test,
        X_train=X_train, X_test=X_test,
        seasonal_period=SEASONAL_PERIOD_WEEKLY
    )
    results['sarimax'] = sarimax_results
    
    # =========================================================================
    # STEP 10: VAR/VARMAX MODELS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 10: VAR/VARMAX MODELS")
    logger.info("=" * 80)
    
    var_results = run_var_models(
        pd.concat([y_train, X_train], axis=1),
        pd.concat([y_test, X_test], axis=1),
        target_col=TARGET_COLUMN
    )
    results['var'] = var_results
    
    # =========================================================================
    # STEP 11: MODEL EVALUATION AND COMPARISON
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 11: MODEL EVALUATION AND COMPARISON")
    logger.info("=" * 80)
    
    # Combine all results
    all_results = {}
    all_results.update(baseline_results)
    all_results.update(arima_results)
    all_results.update(sarima_results)
    all_results.update(sarimax_results)
    all_results.update(var_results)
    
    results['all_models'] = all_results
    
    # Compare models
    comparison_df = compare_models(all_results, y_test, y_train, seasonal_period=SEASONAL_PERIOD_WEEKLY)
    results['comparison_df'] = comparison_df
    
    # Save comparison table
    comparison_path = TABLES_DIR / 'model_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)
    output_paths['model_comparison'] = comparison_path
    
    # Get best model
    best_model = get_best_model(comparison_df, metric='RMSE')
    results['best_model'] = best_model
    logger.info(f"\n*** BEST MODEL (by RMSE): {best_model} ***")
    
    # Print top 10 models
    logger.info("\nTop 10 Models by RMSE:")
    logger.info(comparison_df[['model_name', 'RMSE', 'MAE', 'MAPE', 'MASE']].head(10).to_string())
    
    # =========================================================================
    # STEP 12: VISUALIZATION
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 12: CREATING VISUALIZATIONS")
    logger.info("=" * 80)
    
    viz_outputs = create_all_visualizations(
        all_results, y_test, y_train, 
        comparison_df, output_dir=FIGURES_DIR
    )
    output_paths.update(viz_outputs)
    
    # =========================================================================
    # STEP 13: SAVE FINAL RESULTS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 13: SAVING FINAL RESULTS")
    logger.info("=" * 80)
    
    # Save best model forecast
    if best_model and best_model in all_results:
        best_forecast = all_results[best_model]['forecast']
        forecast_df = pd.DataFrame({
            'actual': y_test,
            'forecast': best_forecast,
            'error': y_test - best_forecast
        })
        forecast_path = TABLES_DIR / 'best_model_forecast.csv'
        forecast_df.to_csv(forecast_path)
        output_paths['best_forecast_table'] = forecast_path
    
    # Create summary report
    summary_report = create_summary_report(results, output_paths)
    report_path = OUTPUT_DIR / 'analysis_summary.txt'
    with open(report_path, 'w') as f:
        f.write(summary_report)
    output_paths['summary_report'] = report_path
    
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"\nTotal outputs generated: {len(output_paths)}")
    logger.info(f"Output directory: {OUTPUT_DIR}")
    logger.info(f"Best model: {best_model}")
    logger.info("\nKey outputs:")
    for name, path in list(output_paths.items())[:10]:
        logger.info(f"  - {name}: {path}")
    
    return results


def create_summary_report(results: Dict, output_paths: Dict) -> str:
    """Create a text summary report of the analysis."""
    report = []
    report.append("=" * 80)
    report.append("DELHI AIR QUALITY TIME SERIES FORECASTING - ANALYSIS SUMMARY")
    report.append("Statistical Methods & Time Series Analysis (SMTA)")
    report.append("=" * 80)
    report.append("")
    
    # Dataset info
    if 'metadata' in results:
        meta = results['metadata']
        report.append("DATASET INFORMATION")
        report.append("-" * 40)
        report.append(f"Original shape: {meta.get('original_shape', 'N/A')}")
        report.append(f"Final shape: {meta.get('final_shape', 'N/A')}")
        report.append(f"Date range: {meta.get('date_range', 'N/A')}")
        report.append(f"Rows removed: {meta.get('rows_removed', 'N/A')}")
        report.append("")
    
    # Stationarity
    if 'stationarity' in results:
        report.append("STATIONARITY ANALYSIS")
        report.append("-" * 40)
        report.append(results['stationarity'].get('combined_conclusion', 'N/A'))
        report.append("")
    
    # Best model
    if 'best_model' in results:
        report.append("BEST MODEL")
        report.append("-" * 40)
        report.append(f"Model: {results['best_model']}")
        report.append("")
    
    # Top models
    if 'comparison_df' in results:
        df = results['comparison_df']
        report.append("TOP 10 MODELS BY RMSE")
        report.append("-" * 40)
        report.append(df[['model_name', 'RMSE', 'MAE', 'MAPE', 'MASE']].head(10).to_string())
        report.append("")
    
    # Output files
    report.append("GENERATED OUTPUT FILES")
    report.append("-" * 40)
    for name, path in output_paths.items():
        report.append(f"{name}: {path}")
    
    return "\n".join(report)


if __name__ == "__main__":
    # Run the pipeline
    results = run_complete_pipeline()
