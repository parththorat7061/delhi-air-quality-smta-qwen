"""
SARIMAX and ARIMAX modeling module.
Implements models with exogenous variables for Delhi AQI forecasting.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, List
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import TARGET_COLUMN, RANDOM_SEED, SEASONAL_PERIOD_WEEKLY, POLLUTANT_COLUMNS

logger = logging.getLogger(__name__)


class SARIMAXModel:
    """SARIMAX model wrapper with exogenous variables."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1),
                 seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7),
                 exog_vars: Optional[List[str]] = None):
        self.order = order
        self.seasonal_order = seasonal_order
        self.exog_vars = exog_vars or []
        self.model = None
        self.fitted_model = None
        self.name = f"SARIMAX{order}x{seasonal_order}"
    
    def fit(self, y: pd.Series, X: pd.DataFrame = None):
        """Fit SARIMAX model with exogenous variables."""
        logger.info(f"Fitting {self.name} with exog vars: {self.exog_vars}")
        
        # Select exogenous variables
        if X is not None and self.exog_vars:
            available_exog = [col for col in self.exog_vars if col in X.columns]
            exog_data = X[available_exog] if available_exog else None
        else:
            exog_data = None
        
        if exog_data is not None:
            # Align exog data with y
            exog_data = exog_data.loc[y.index]
        
        self.model = SARIMAX(
            y,
            exog=exog_data,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        try:
            self.fitted_model = self.model.fit(disp=False)
            logger.info(f"{self.name} fitted successfully")
        except Exception as e:
            logger.warning(f"SARIMAX fitting failed: {str(e)}")
            raise
        
        return self
    
    def forecast(self, steps: int, X_future: pd.DataFrame = None) -> pd.Series:
        """Forecast using fitted SARIMAX model."""
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get future exogenous variables
        if X_future is not None and self.exog_vars:
            available_exog = [col for col in self.exog_vars if col in X_future.columns]
            exog_future = X_future[available_exog].iloc[:steps] if available_exog else None
        else:
            exog_future = None
        
        forecast_result = self.fitted_model.forecast(steps, exog=exog_future)
        return pd.Series(forecast_result, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series,
                X_train: pd.DataFrame = None, X_test: pd.DataFrame = None) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps, X_future=X_test)
    
    def get_summary(self) -> str:
        """Get model summary."""
        if self.fitted_model is None:
            return "Model not fitted."
        return str(self.fitted_model.summary())
    
    def get_aic(self) -> float:
        """Get AIC value."""
        if self.fitted_model is None:
            return np.inf
        return self.fitted_model.aic
    
    def get_bic(self) -> float:
        """Get BIC value."""
        if self.fitted_model is None:
            return np.inf
        return self.fitted_model.bic


class ARIMAXModel:
    """ARIMAX model (non-seasonal) with exogenous variables."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1),
                 exog_vars: Optional[List[str]] = None):
        self.order = order
        self.exog_vars = exog_vars or []
        self.model = None
        self.fitted_model = None
        self.name = f"ARIMAX{order}"
    
    def fit(self, y: pd.Series, X: pd.DataFrame = None):
        """Fit ARIMAX model."""
        logger.info(f"Fitting {self.name} with exog vars: {self.exog_vars}")
        
        if X is not None and self.exog_vars:
            available_exog = [col for col in self.exog_vars if col in X.columns]
            exog_data = X[available_exog] if available_exog else None
        else:
            exog_data = None
        
        if exog_data is not None:
            exog_data = exog_data.loc[y.index]
        
        self.model = SARIMAX(
            y,
            exog=exog_data,
            order=self.order,
            seasonal_order=(0, 0, 0, 0),  # No seasonal component
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        self.fitted_model = self.model.fit(disp=False)
        logger.info(f"{self.name} fitted successfully")
        
        return self
    
    def forecast(self, steps: int, X_future: pd.DataFrame = None) -> pd.Series:
        """Forecast using fitted ARIMAX model."""
        if self.fitted_model is None:
            raise ValueError("Model not fitted.")
        
        if X_future is not None and self.exog_vars:
            available_exog = [col for col in self.exog_vars if col in X_future.columns]
            exog_future = X_future[available_exog].iloc[:steps] if available_exog else None
        else:
            exog_future = None
        
        forecast_result = self.fitted_model.forecast(steps, exog=exog_future)
        return pd.Series(forecast_result, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series,
                X_train: pd.DataFrame = None, X_test: pd.DataFrame = None) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps, X_future=X_test)
    
    def get_aic(self) -> float:
        if self.fitted_model is None:
            return np.inf
        return self.fitted_model.aic
    
    def get_bic(self) -> float:
        if self.fitted_model is None:
            return np.inf
        return self.fitted_model.bic


def run_sarimax_models(y_train: pd.Series,
                       y_test: pd.Series,
                       X_train: pd.DataFrame = None,
                       X_test: pd.DataFrame = None,
                       seasonal_period: int = SEASONAL_PERIOD_WEEKLY) -> Dict:
    """
    Run SARIMAX models with different exogenous variable combinations.
    
    Args:
        y_train: Training target series
        y_test: Test target series
        X_train: Training features DataFrame
        X_test: Test features DataFrame
        seasonal_period: Seasonal period
        
    Returns:
        Dictionary with model results
    """
    logger.info("=" * 60)
    logger.info("Running SARIMAX models with exogenous variables")
    logger.info("=" * 60)
    
    results = {}
    
    # Define exogenous variable sets to try
    exog_sets = {
        'pollutants': ['pm2_5', 'pm10', 'no2', 'so2', 'co', 'ozone'],
        'pollutants_lagged': ['pm2_5_lag_1', 'pm10_lag_1', 'no2_lag_1'],
        'time_features': ['month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos'],
        'holidays': ['holidays_count', 'is_weekend'],
        'all_available': None  # Will use all available columns
    }
    
    base_orders = [(1, 1, 1), (2, 1, 1), (1, 1, 2)]
    seasonal_orders = [(0, 1, 1, seasonal_period), (1, 1, 1, seasonal_period)]
    
    for exog_name, exog_vars in exog_sets.items():
        if X_train is None:
            logger.warning(f"X_train is None, skipping {exog_name} exog set")
            continue
        
        # Filter to available columns
        if exog_vars is not None:
            available_exog = [col for col in exog_vars if col in X_train.columns]
        else:
            available_exog = list(X_train.columns)
        
        if not available_exog:
            logger.warning(f"No available exogenous variables for {exog_name}")
            continue
        
        logger.info(f"\n--- SARIMAX with {exog_name}: {available_exog} ---")
        
        for order in base_orders[:2]:  # Limit combinations
            for s_order in seasonal_orders[:1]:
                key = f"sarimax_{exog_name}_{order}_{s_order}"
                
                try:
                    model = SARIMAXModel(
                        order=order,
                        seasonal_order=s_order,
                        exog_vars=available_exog
                    )
                    model.fit(y_train, X_train)
                    forecast = model.predict(y_train, y_test, X_train, X_test)
                    
                    results[key] = {
                        'model': model,
                        'forecast': forecast,
                        'order': order,
                        'seasonal_order': s_order,
                        'exog_vars': available_exog,
                        'aic': model.get_aic(),
                        'bic': model.get_bic()
                    }
                    logger.info(f"{key} - AIC: {model.get_aic():.2f}")
                    
                except Exception as e:
                    logger.warning(f"{key} failed: {str(e)}")
                    results[key] = {'error': str(e), 'forecast': None}
    
    # Also run a simple ARIMAX without seasonality
    logger.info("\n--- ARIMAX (non-seasonal) ---")
    for exog_name, exog_vars in [('pollutants', exog_sets['pollutants'])]:
        available_exog = [col for col in exog_vars if col in X_train.columns] if exog_vars else []
        
        if available_exog:
            try:
                model = ARIMAXModel(order=(1, 1, 1), exog_vars=available_exog)
                model.fit(y_train, X_train)
                forecast = model.predict(y_train, y_test, X_train, X_test)
                
                results[f'arimax_{exog_name}'] = {
                    'model': model,
                    'forecast': forecast,
                    'order': (1, 1, 1),
                    'exog_vars': available_exog,
                    'aic': model.get_aic(),
                    'bic': model.get_bic()
                }
            except Exception as e:
                logger.warning(f"ARIMAX failed: {str(e)}")
                results[f'arimax_{exog_name}'] = {'error': str(e), 'forecast': None}
    
    logger.info("=" * 60)
    logger.info(f"SARIMAX modeling complete. Models run: {len(results)}")
    logger.info("=" * 60)
    
    return results
