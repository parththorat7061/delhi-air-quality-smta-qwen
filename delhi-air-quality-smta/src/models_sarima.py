"""
SARIMA modeling module.
Implements Seasonal ARIMA model fitting and forecasting.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from pmdarima.arima import auto_arima
    PMARIMA_AVAILABLE = True
except ImportError:
    PMARIMA_AVAILABLE = False

from config import TARGET_COLUMN, RANDOM_SEED, SEASONAL_PERIOD_WEEKLY

logger = logging.getLogger(__name__)


class SARIMAModel:
    """SARIMA model wrapper."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1),
                 seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7),
                 use_auto: bool = False):
        self.order = order
        self.seasonal_order = seasonal_order
        self.use_auto = use_auto
        self.model = None
        self.fitted_model = None
        self.name = f"SARIMA{order}x{seasonal_order}"
    
    def fit(self, y: pd.Series):
        """Fit SARIMA model."""
        logger.info(f"Fitting {self.name}...")
        
        if self.use_auto and PMARIMA_AVAILABLE:
            logger.info("Using auto_arima for automatic SARIMA order selection...")
            try:
                self.model = auto_arima(
                    y,
                    seasonal=True,
                    m=self.seasonal_order[3],  # seasonal period
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore',
                    random_state=RANDOM_SEED
                )
                self.fitted_model = self.model
                self.order = self.fitted_model.order
                self.seasonal_order = (*self.fitted_model.seasonal_order, self.seasonal_order[3])
                self.name = f"SARIMA{self.order}x{self.seasonal_order}"
                logger.info(f"Auto-selected order: {self.order}, seasonal: {self.seasonal_order}")
            except Exception as e:
                logger.warning(f"auto_arima failed, falling back to manual SARIMA: {str(e)}")
                self.use_auto = False
        
        if not self.use_auto or not PMARIMA_AVAILABLE:
            self.model = SARIMAX(
                y,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            self.fitted_model = self.model.fit(disp=False)
            logger.info(f"{self.name} fitted successfully")
        
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast using fitted SARIMA model."""
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if self.use_auto and PMARIMA_AVAILABLE and hasattr(self.fitted_model, 'predict'):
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


def run_sarima_models(y_train: pd.Series,
                      y_test: pd.Series,
                      seasonal_period: int = SEASONAL_PERIOD_WEEKLY,
                      use_auto: bool = True) -> Dict:
    """
    Run multiple SARIMA models with different orders.
    
    Args:
        y_train: Training series
        y_test: Test series
        seasonal_period: Seasonal period (e.g., 7 for weekly, 12 for monthly)
        use_auto: Whether to use auto_arima
        
    Returns:
        Dictionary with model results
    """
    logger.info("=" * 60)
    logger.info("Running SARIMA models")
    logger.info(f"Seasonal period: {seasonal_period}")
    logger.info("=" * 60)
    
    results = {}
    
    # 1. Auto SARIMA (if available)
    if use_auto:
        logger.info("\n--- Auto SARIMA ---")
        try:
            model = SARIMAModel(
                seasonal_order=(0, 0, 0, seasonal_period),
                use_auto=True
            )
            model.fit(y_train)
            forecast = model.predict(y_train, y_test)
            results['auto_sarima'] = {
                'model': model,
                'forecast': forecast,
                'order': model.order,
                'seasonal_order': model.seasonal_order
            }
            logger.info(f"Auto SARIMA order: {model.order}, seasonal: {model.seasonal_order}")
        except Exception as e:
            logger.warning(f"Auto SARIMA failed: {str(e)}")
            results['auto_sarima'] = {'error': str(e), 'forecast': None}
    
    # 2. Manual SARIMA with common orders
    logger.info("\n--- Manual SARIMA Orders ---")
    
    # Common seasonal orders to try
    seasonal_orders_to_try = [
        (0, 1, 1, seasonal_period),
        (1, 1, 1, seasonal_period),
        (1, 0, 1, seasonal_period),
        (0, 1, 0, seasonal_period),
    ]
    
    non_seasonal_orders_to_try = [
        (1, 1, 1),
        (2, 1, 2),
        (1, 1, 2),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 0),
    ]
    
    for s_order in seasonal_orders_to_try:
        for ns_order in non_seasonal_orders_to_try[:3]:  # Limit combinations
            order_key = f"sarima_{ns_order}_{s_order}"
            
            logger.info(f"\n--- SARIMA{ns_order}x{s_order} ---")
            try:
                model = SARIMAModel(
                    order=ns_order,
                    seasonal_order=s_order,
                    use_auto=False
                )
                model.fit(y_train)
                forecast = model.predict(y_train, y_test)
                
                results[order_key] = {
                    'model': model,
                    'forecast': forecast,
                    'order': ns_order,
                    'seasonal_order': s_order,
                    'aic': model.get_aic(),
                    'bic': model.get_bic()
                }
            except Exception as e:
                logger.warning(f"SARIMA{ns_order}x{s_order} failed: {str(e)}")
                results[order_key] = {'error': str(e), 'forecast': None}
    
    logger.info("=" * 60)
    logger.info(f"SARIMA modeling complete. Models run: {len(results)}")
    logger.info("=" * 60)
    
    return results
