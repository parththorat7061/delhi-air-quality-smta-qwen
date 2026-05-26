"""
Evaluation metrics module for time series forecasting.
Implements MAE, RMSE, MAPE, sMAPE, MASE and other metrics.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)


def calculate_mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate Mean Absolute Error."""
    return mean_absolute_error(y_true, y_pred)


def calculate_rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_mape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate Mean Absolute Percentage Error."""
    # Avoid division by zero
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_smape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate Symmetric Mean Absolute Percentage Error."""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denominator != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100


def calculate_mase(y_true: pd.Series, y_pred: pd.Series, 
                   y_train: pd.Series, seasonal_period: int = 7) -> float:
    """
    Calculate Mean Absolute Scaled Error.
    
    MASE compares forecast error to naive forecast error on training data.
    """
    # Calculate naive forecast error on training data
    n = len(y_train)
    if n <= seasonal_period:
        # Not enough data for seasonal naive
        naive_errors = np.abs(np.diff(y_train))
    else:
        naive_errors = np.abs(y_train.values[seasonal_period:] - y_train.values[:-seasonal_period])
    
    mae_naive = np.mean(naive_errors)
    
    if mae_naive == 0:
        return np.nan
    
    mae_forecast = mean_absolute_error(y_true, y_pred)
    
    return mae_forecast / mae_naive


def calculate_all_metrics(y_true: pd.Series, y_pred: pd.Series,
                          y_train: pd.Series, seasonal_period: int = 7) -> Dict:
    """
    Calculate all evaluation metrics.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        y_train: Training data (for MASE calculation)
        seasonal_period: Seasonal period for MASE
        
    Returns:
        Dictionary with all metrics
    """
    # Ensure alignment
    y_true = y_true.copy()
    y_pred = y_pred.copy()
    
    # Handle index alignment
    if hasattr(y_pred, 'index') and hasattr(y_true, 'index'):
        common_idx = y_true.index.intersection(y_pred.index)
        y_true = y_true.loc[common_idx]
        y_pred = y_pred.loc[common_idx]
    
    # Remove any NaN values
    mask = ~(y_true.isna() | y_pred.isna())
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        logger.warning("No valid data points for evaluation.")
        return {
            'MAE': np.nan,
            'RMSE': np.nan,
            'MAPE': np.nan,
            'sMAPE': np.nan,
            'MASE': np.nan
        }
    
    metrics = {
        'MAE': calculate_mae(y_true, y_pred),
        'RMSE': calculate_rmse(y_true, y_pred),
        'MAPE': calculate_mape(y_true, y_pred),
        'sMAPE': calculate_smape(y_true, y_pred),
        'MASE': calculate_mase(y_true, y_pred, y_train, seasonal_period)
    }
    
    return metrics


def evaluate_model(model_name: str, y_true: pd.Series, y_pred: pd.Series,
                   y_train: pd.Series, seasonal_period: int = 7,
                   aic: float = None, bic: float = None) -> Dict:
    """
    Evaluate a single model and return comprehensive results.
    
    Args:
        model_name: Name of the model
        y_true: Actual values
        y_pred: Predicted values
        y_train: Training data
        seasonal_period: Seasonal period
        aic: AIC value (optional)
        bic: BIC value (optional)
        
    Returns:
        Dictionary with evaluation results
    """
    metrics = calculate_all_metrics(y_true, y_pred, y_train, seasonal_period)
    
    result = {
        'model_name': model_name,
        **metrics
    }
    
    if aic is not None:
        result['AIC'] = aic
    if bic is not None:
        result['BIC'] = bic
    
    return result


def compare_models(all_results: Dict, y_test: pd.Series, y_train: pd.Series,
                   seasonal_period: int = 7) -> pd.DataFrame:
    """
    Compare all models and create comparison table.
    
    Args:
        all_results: Dictionary with all model results
        y_test: Test actual values
        y_train: Training values
        seasonal_period: Seasonal period
        
    Returns:
        DataFrame with model comparison
    """
    logger.info("Comparing all models...")
    
    comparison_data = []
    
    for model_key, result in all_results.items():
        if result.get('forecast') is None:
            continue
        
        try:
            forecast = result['forecast']
            
            # Get AIC/BIC if available
            aic = result.get('aic', result.get('AIC'))
            bic = result.get('bic', result.get('BIC'))
            
            # Evaluate
            eval_result = evaluate_model(
                model_name=model_key,
                y_true=y_test,
                y_pred=forecast,
                y_train=y_train,
                seasonal_period=seasonal_period,
                aic=aic,
                bic=bic
            )
            
            comparison_data.append(eval_result)
            
        except Exception as e:
            logger.warning(f"Error evaluating {model_key}: {str(e)}")
            continue
    
    # Create DataFrame
    comparison_df = pd.DataFrame(comparison_data)
    
    if comparison_df.empty:
        logger.warning("No models could be evaluated.")
        return comparison_df
    
    # Sort by RMSE
    if 'RMSE' in comparison_df.columns:
        comparison_df = comparison_df.sort_values('RMSE').reset_index(drop=True)
    
    logger.info(f"Model comparison complete. Evaluated {len(comparison_df)} models.")
    
    return comparison_df


def get_best_model(comparison_df: pd.DataFrame, metric: str = 'RMSE') -> str:
    """Get the best model based on specified metric."""
    if comparison_df.empty or metric not in comparison_df.columns:
        return None
    
    best_idx = comparison_df[metric].idxmin()
    return comparison_df.loc[best_idx, 'model_name']
