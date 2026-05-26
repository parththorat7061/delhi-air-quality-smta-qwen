"""
Baseline forecasting models module.
Implements naive, seasonal naive, moving average, and exponential smoothing methods.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing

from config import TARGET_COLUMN, SEASONAL_PERIOD_WEEKLY

logger = logging.getLogger(__name__)


class NaiveForecaster:
    """Naive forecast: last observed value."""
    
    def __init__(self):
        self.last_value = None
        self.name = "Naive Forecast"
    
    def fit(self, y: pd.Series):
        """Fit by storing the last observed value."""
        self.last_value = y.iloc[-1]
        logger.info(f"{self.name} - Last observed value: {self.last_value:.2f}")
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast constant last value."""
        forecast_values = np.full(steps, self.last_value)
        return pd.Series(forecast_values, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps)


class SeasonalNaiveForecaster:
    """Seasonal naive forecast: value from same season in previous cycle."""
    
    def __init__(self, seasonal_period: int = SEASONAL_PERIOD_WEEKLY):
        self.seasonal_period = seasonal_period
        self.seasonal_values = None
        self.name = f"Seasonal Naive (period={seasonal_period})"
    
    def fit(self, y: pd.Series):
        """Fit by storing seasonal values."""
        # Get the last seasonal_period values
        self.seasonal_values = y.iloc[-self.seasonal_period:].values
        logger.info(f"{self.name} - Stored {len(self.seasonal_values)} seasonal values")
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast using seasonal pattern."""
        forecast_values = []
        for i in range(steps):
            seasonal_idx = i % self.seasonal_period
            forecast_values.append(self.seasonal_values[seasonal_idx])
        
        return pd.Series(forecast_values, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps)


class MovingAverageForecaster:
    """Moving average forecast."""
    
    def __init__(self, window: int = 7):
        self.window = window
        self.ma_value = None
        self.name = f"Moving Average (window={window})"
    
    def fit(self, y: pd.Series):
        """Fit by computing moving average of last window observations."""
        self.ma_value = y.iloc[-self.window:].mean()
        logger.info(f"{self.name} - MA value: {self.ma_value:.2f}")
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast constant MA value."""
        forecast_values = np.full(steps, self.ma_value)
        return pd.Series(forecast_values, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps)


class SimpleExponentialSmoothingForecaster:
    """Simple Exponential Smoothing forecast."""
    
    def __init__(self, alpha: float = None):
        self.alpha = alpha
        self.model = None
        self.fitted_model = None
        self.name = "Simple Exponential Smoothing"
    
    def fit(self, y: pd.Series):
        """Fit SES model."""
        self.model = SimpleExpSmoothing(y, initialization_method='estimated')
        self.fitted_model = self.model.fit(smoothing_level=self.alpha, optimized=self.alpha is None)
        logger.info(f"{self.name} - Alpha: {self.fitted_model.params['smoothing_level']:.4f}")
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast using SES."""
        forecast_values = self.fitted_model.forecast(steps)
        return pd.Series(forecast_values, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps)


class HoltLinearForecaster:
    """Holt's Linear Trend method."""
    
    def __init__(self, exponential: bool = False):
        self.exponential = exponential
        self.model = None
        self.fitted_model = None
        self.name = "Holt's Linear Trend" + (" (Exponential)" if exponential else "")
    
    def fit(self, y: pd.Series):
        """Fit Holt's model."""
        self.model = Holt(y, initialization_method='estimated')
        self.fitted_model = self.model.fit(
            exponential=self.exponential,
            optimized=True
        )
        logger.info(f"{self.name} - Fitted successfully")
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast using Holt's method."""
        forecast_values = self.fitted_model.forecast(steps)
        return pd.Series(forecast_values, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps)


class HoltWintersForecaster:
    """Holt-Winters Exponential Smoothing (triple exponential smoothing)."""
    
    def __init__(self, seasonal_period: int = SEASONAL_PERIOD_WEEKLY,
                 seasonal: str = 'add', trend: str = 'add'):
        self.seasonal_period = seasonal_period
        self.seasonal = seasonal
        self.trend = trend
        self.model = None
        self.fitted_model = None
        self.name = f"Holt-Winters ({trend}, {seasonal}, period={seasonal_period})"
    
    def fit(self, y: pd.Series):
        """Fit Holt-Winters model."""
        self.model = ExponentialSmoothing(
            y,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_period,
            initialization_method='estimated'
        )
        self.fitted_model = self.model.fit(optimized=True)
        logger.info(f"{self.name} - Fitted successfully")
        return self
    
    def forecast(self, steps: int) -> pd.Series:
        """Forecast using Holt-Winters."""
        forecast_values = self.fitted_model.forecast(steps)
        return pd.Series(forecast_values, name=self.name)
    
    def predict(self, y_train: pd.Series, y_test: pd.Series) -> pd.Series:
        """Predict for test period."""
        steps = len(y_test)
        return self.forecast(steps)


def run_baseline_models(y_train: pd.Series,
                        y_test: pd.Series,
                        seasonal_period: int = SEASONAL_PERIOD_WEEKLY) -> Dict:
    """
    Run all baseline forecasting models.
    
    Args:
        y_train: Training series
        y_test: Test series
        seasonal_period: Period for seasonal methods
        
    Returns:
        Dictionary with forecasts from all models
    """
    logger.info("=" * 60)
    logger.info("Running baseline forecasting models")
    logger.info("=" * 60)
    
    results = {}
    
    # 1. Naive
    logger.info("\n--- Naive Forecast ---")
    model = NaiveForecaster()
    model.fit(y_train)
    forecast = model.predict(y_train, y_test)
    results['naive'] = {'model': model, 'forecast': forecast}
    
    # 2. Seasonal Naive
    logger.info("\n--- Seasonal Naive Forecast ---")
    model = SeasonalNaiveForecaster(seasonal_period=seasonal_period)
    model.fit(y_train)
    forecast = model.predict(y_train, y_test)
    results['seasonal_naive'] = {'model': model, 'forecast': forecast}
    
    # 3. Moving Average (multiple windows)
    for window in [7, 14, 30]:
        logger.info(f"\n--- Moving Average (window={window}) ---")
        model = MovingAverageForecaster(window=window)
        model.fit(y_train)
        forecast = model.predict(y_train, y_test)
        results[f'ma_{window}'] = {'model': model, 'forecast': forecast}
    
    # 4. Simple Exponential Smoothing
    logger.info("\n--- Simple Exponential Smoothing ---")
    model = SimpleExponentialSmoothingForecaster()
    model.fit(y_train)
    forecast = model.predict(y_train, y_test)
    results['ses'] = {'model': model, 'forecast': forecast}
    
    # 5. Holt's Linear Trend
    logger.info("\n--- Holt's Linear Trend ---")
    model = HoltLinearForecaster(exponential=False)
    model.fit(y_train)
    forecast = model.predict(y_train, y_test)
    results['holt_linear'] = {'model': model, 'forecast': forecast}
    
    # 6. Holt-Winters
    logger.info("\n--- Holt-Winters Exponential Smoothing ---")
    try:
        model = HoltWintersForecaster(seasonal_period=seasonal_period)
        model.fit(y_train)
        forecast = model.predict(y_train, y_test)
        results['holt_winters'] = {'model': model, 'forecast': forecast}
    except Exception as e:
        logger.warning(f"Holt-Winters failed: {str(e)}")
        results['holt_winters'] = {'error': str(e), 'forecast': None}
    
    logger.info("=" * 60)
    logger.info(f"Baseline modeling complete. Models run: {len(results)}")
    logger.info("=" * 60)
    
    return results
