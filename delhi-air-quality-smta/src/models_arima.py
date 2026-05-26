"""
ARIMA modeling module.
Implements ARIMA model fitting and forecasting with automatic order selection.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf

try:
    from pmdarima.arima import auto_arima
    PMARIMA_AVAILABLE = True
except ImportError:
    PMARIMA_AVAILABLE = False
    logging.warning("pmdarima not available. Using manual ARIMA order selection.")

from config import TARGET_COLUMN, RANDOM_SEED

logger = logging.getLogger(__name__)


def identify_arima_order(series: pd.Series,
                         max_p: int = 5,
                         max_q: int = 5,
                         show_plots: bool = False) -> Tuple[int, int]:
    """
    Identify optimal ARIMA (p, q) order using ACF/PACF analysis.
    
    Args:
        series: Time series data (should be stationary or differenced)
        max_p: Maximum AR order to consider
        max_q: Maximum MA order to consider
        show_plots: Whether to display plots
        
    Returns:
        Tuple of (p, q) orders
    """
    logger.info("Identifying ARIMA order using ACF/PACF...")
    
    # Compute ACF and PACF
    acf_values = acf(series, nlags=max_q + 2, fft=True)
    pacf_values = pacf(series, nlags=max_p + 2, method='yw')
    
    # Determine p from PACF (cut off after lag p)
    p = 0
    for i in range(1, min(max_p + 1, len(pacf_values))):
        if abs(pacf_values[i]) > 2 / np.sqrt(len(series)):
            p = i
        else:
            break
    
    # Determine q from ACF (cut off after lag q)
    q = 0
    for i in range(1, min(max_q + 1, len(acf_values))):
        if abs(acf_values[i]) > 2 / np.sqrt(len(series)):
            q = i
        else:
            break
    
    logger.info(f"Suggested ARIMA order: p={p}, q={q}")
    
    return p, q


class ARIMAModel:
    """ARIMA model wrapper."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1),
                 use_auto: bool = False,
                 seasonal: bool = False):
        self.order = order
        self.use_auto = use_auto
        self.seasonal = seasonal
        self.model = None
        self.fitted_model = None
        self.name = f"ARIMA{order}"
    
    def fit(self, y: pd.Series):
        """Fit ARIMA model."""
        logger.info(f"Fitting {self.name}...")
        
        if self.use_auto and PMARIMA_AVAILABLE:
            logger.info("Using auto_arima for automatic order selection...")
            self.model = auto_arima(
                y,
                seasonal=self.seasonal,
                stepwise=True,
                suppress_warnings=True,
                error_action='ignore',
                random_state=RANDOM_SEED
            )
            self.fitted_model = self.model
            self.order = self.fitted_model.order
            self.name = f"ARIMA{self.order}"
            logger.info(f"Auto-selected order: {self.order}")
        else:
            self.model = ARIMA(y, order=self.order)
            self.fitted_model = self.model.fit()
            logger.info(f"{self.name} fitted successfully")
        
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast using fitted ARIMA model."""
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if self.use_auto and PMARIMA_AVAILABLE:
            forecast_result = self.fitted_model.predict(n_periods=steps)
        else:
            forecast_result = self.fitted_model.forecast(steps)
        
        return pd.Series(forecast_result, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps)
    
    def get_summary(self) -> str:
        """Get model summary."""
        if self.fitted_model is None:
            return "Model not fitted."
        
        if hasattr(self.fitted_model, 'summary'):
            return str(self.fitted_model.summary())
        elif hasattr(self.fitted_model, 'arima_res_'):
            return str(self.fitted_model.arima_res_.summary())
        else:
            return "Summary not available."
    
    def get_aic(self) -> float:
        """Get AIC value."""
        if self.fitted_model is None:
            return np.inf
        
        if hasattr(self.fitted_model, 'aic'):
            return self.fitted_model.aic
        elif hasattr(self.fitted_model, 'arima_res_'):
            return self.fitted_model.arima_res_.aic
        else:
            return np.inf
    
    def get_bic(self) -> float:
        """Get BIC value."""
        if self.fitted_model is None:
            return np.inf
        
        if hasattr(self.fitted_model, 'bic'):
            return self.fitted_model.bic
        elif hasattr(self.fitted_model, 'arima_res_'):
            return self.fitted_model.arima_res_.bic
        else:
            return np.inf


def run_arima_models(y_train: pd.Series,
                     y_test: pd.Series,
                     d: int = 1,
                     use_auto: bool = True) -> Dict:
    """
    Run multiple ARIMA models with different orders.
    
    Args:
        y_train: Training series
        y_test: Test series
        d: Differencing order
        use_auto: Whether to use auto_arima
        
    Returns:
        Dictionary with model results
    """
    logger.info("=" * 60)
    logger.info("Running ARIMA models")
    logger.info("=" * 60)
    
    results = {}
    
    # 1. Auto ARIMA (if available)
    if use_auto:
        logger.info("\n--- Auto ARIMA ---")
        try:
            model = ARIMAModel(use_auto=True)
            model.fit(y_train)
            forecast = model.predict(y_train, y_test)
            results['auto_arima'] = {
                'model': model,
                'forecast': forecast,
                'order': model.order
            }
            logger.info(f"Auto ARIMA order: {model.order}")
        except Exception as e:
            logger.warning(f"Auto ARIMA failed: {str(e)}")
            results['auto_arima'] = {'error': str(e), 'forecast': None}
    
    # 2. Manual ARIMA with identified orders
    logger.info("\n--- Manual ARIMA Order Identification ---")
    # Work with differenced series for order identification
    if d > 0:
        diff_series = y_train.diff(d).dropna()
    else:
        diff_series = y_train
    
    p, q = identify_arima_order(diff_series)
    
    # Try a few variations around identified order
    orders_to_try = [
        (p, d, q),
        (max(0, p-1), d, q),
        (p+1, d, q),
        (p, d, max(0, q-1)),
        (p, d, q+1),
        (1, d, 1),  # Simple baseline
        (2, d, 2),
        (3, d, 3)
    ]
    
    # Remove duplicates
    orders_to_try = list(set(orders_to_try))
    
    for order in orders_to_try:
        logger.info(f"\n--- ARIMA{order} ---")
        try:
            model = ARIMAModel(order=order, use_auto=False)
            model.fit(y_train)
            forecast = model.predict(y_train, y_test)
            
            results[f'arima_{order[0]}_{order[1]}_{order[2]}'] = {
                'model': model,
                'forecast': forecast,
                'order': order,
                'aic': model.get_aic(),
                'bic': model.get_bic()
            }
        except Exception as e:
            logger.warning(f"ARIMA{order} failed: {str(e)}")
            results[f'arima_{order[0]}_{order[1]}_{order[2]}'] = {
                'error': str(e),
                'forecast': None
            }
    
    logger.info("=" * 60)
    logger.info(f"ARIMA modeling complete. Models run: {len(results)}")
    logger.info("=" * 60)
    
    return results
