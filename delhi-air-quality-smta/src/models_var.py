"""
VAR/VARMAX modeling module.
Implements Vector Autoregression for multivariate time series analysis.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, List
from statsmodels.tsa.api import VAR, VARMAX

from config import TARGET_COLUMN, POLLUTANT_COLUMNS

logger = logging.getLogger(__name__)


class VARModel:
    """Vector Autoregression model."""
    
    def __init__(self, max_lags: int = 5):
        self.max_lags = max_lags
        self.selected_lag = None
        self.model = None
        self.fitted_model = None
        self.name = f"VAR(max_lags={max_lags})"
        self.endog_names = []
    
    def fit(self, df: pd.DataFrame):
        """Fit VAR model and select optimal lag."""
        logger.info(f"Fitting {self.name}...")
        
        # Store endogenous variable names
        self.endog_names = list(df.columns)
        
        # Fit model to select optimal lag
        self.model = VAR(df)
        
        # Select optimal lag using AIC
        lag_order_results = self.model.select_order(maxlags=self.max_lags)
        
        if 'aic' in lag_order_results.aic:
            self.selected_lag = lag_order_results.aic['aic']
        else:
            self.selected_lag = min(2, self.max_lags)  # Default fallback
        
        logger.info(f"Selected lag order: {self.selected_lag}")
        
        # Fit final model
        self.fitted_model = self.model.fit(maxlags=self.max_lags)
        self.name = f"VAR({self.selected_lag})"
        
        logger.info(f"{self.name} fitted successfully")
        
        return self
    
    def forecast(self, steps: int) -> pd.DataFrame:
        """Forecast using fitted VAR model."""
        if self.fitted_model is None:
            raise ValueError("Model not fitted.")
        
        forecast_result = self.fitted_model.forecast(
            self.fitted_model.y[-self.selected_lag:],
            steps=steps
        )
        
        # Convert to DataFrame
        forecast_df = pd.DataFrame(
            forecast_result,
            columns=self.endog_names,
            index=range(steps)
        )
        
        return forecast_df
    
    def get_summary(self) -> str:
        """Get model summary."""
        if self.fitted_model is None:
            return "Model not fitted."
        return str(self.fitted_model.summary())


class VARMAXModel:
    """VARMAX model with exogenous variables."""
    
    def __init__(self, order: Tuple[int, int] = (1, 0),
                 seasonal_order: Tuple[int, int, int] = (0, 0, 0),
                 exog_vars: Optional[List[str]] = None):
        self.order = order
        self.seasonal_order = seasonal_order
        self.exog_vars = exog_vars or []
        self.model = None
        self.fitted_model = None
        self.name = f"VARMAX{order}"
        self.endog_names = []
    
    def fit(self, endog_df: pd.DataFrame, exog_df: pd.DataFrame = None):
        """Fit VARMAX model."""
        logger.info(f"Fitting {self.name}...")
        
        self.endog_names = list(endog_df.columns)
        
        # Prepare exogenous variables
        exog_data = None
        if exog_df is not None and self.exog_vars:
            available_exog = [col for col in self.exog_vars if col in exog_df.columns]
            if available_exog:
                exog_data = exog_df[available_exog].loc[endog_df.index]
                logger.info(f"Using exog variables: {available_exog}")
        
        self.model = VARMAX(
            endog_df,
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
            logger.warning(f"VARMAX fitting failed: {str(e)}")
            raise
        
        return self
    
    def forecast(self, steps: int, exog_future: pd.DataFrame = None) -> pd.DataFrame:
        """Forecast using fitted VARMAX model."""
        if self.fitted_model is None:
            raise ValueError("Model not fitted.")
        
        forecast_result = self.fitted_model.forecast(steps, exog=exog_future)
        
        forecast_df = pd.DataFrame(
            forecast_result,
            columns=self.endog_names,
            index=range(steps)
        )
        
        return forecast_df
    
    def get_aic(self) -> float:
        if self.fitted_model is None:
            return np.inf
        return self.fitted_model.aic
    
    def get_bic(self) -> float:
        if self.fitted_model is None:
            return np.inf
        return self.fitted_model.bic


def run_var_models(train_df: pd.DataFrame,
                   test_df: pd.DataFrame,
                   target_col: str = TARGET_COLUMN,
                   pollutant_cols: List[str] = None,
                   max_lags: int = 5) -> Dict:
    """
    Run VAR models for multivariate forecasting.
    
    Args:
        train_df: Training DataFrame with all endogenous variables
        test_df: Test DataFrame
        target_col: Target column name
        pollutant_cols: List of pollutant columns to include
        max_lags: Maximum lags to consider
        
    Returns:
        Dictionary with model results
    """
    logger.info("=" * 60)
    logger.info("Running VAR/VARMAX models")
    logger.info("=" * 60)
    
    results = {}
    
    if pollutant_cols is None:
        pollutant_cols = ['pm2_5', 'pm10', 'no2']
    
    # Filter to available columns
    available_pollutants = [col for col in pollutant_cols if col in train_df.columns]
    
    # Create endogenous variable set (target + pollutants)
    endog_cols = [target_col] + available_pollutants
    endog_cols = [col for col in endog_cols if col in train_df.columns]
    
    if len(endog_cols) < 2:
        logger.warning("Not enough variables for VAR modeling.")
        return results
    
    logger.info(f"Using endogenous variables: {endog_cols}")
    
    # 1. Basic VAR model
    logger.info("\n--- VAR Model ---")
    try:
        var_train = train_df[endog_cols].dropna()
        
        model = VARModel(max_lags=max_lags)
        model.fit(var_train)
        
        # Forecast
        var_forecast = model.forecast(len(test_df))
        
        # Extract target forecast
        target_forecast = pd.Series(
            var_forecast[target_col].values,
            name=model.name,
            index=test_df.index[:len(var_forecast)]
        )
        
        results['var'] = {
            'model': model,
            'forecast': target_forecast,
            'full_forecast': var_forecast,
            'lag': model.selected_lag
        }
        logger.info(f"VAR model completed with lag={model.selected_lag}")
        
    except Exception as e:
        logger.warning(f"VAR model failed: {str(e)}")
        results['var'] = {'error': str(e), 'forecast': None}
    
    # 2. VAR with different lag orders
    for lag in [1, 2, 3]:
        logger.info(f"\n--- VAR({lag}) ---")
        try:
            var_train = train_df[endog_cols].dropna()
            
            model = VARModel(max_lags=lag)
            model.fit(var_train)
            
            var_forecast = model.forecast(len(test_df))
            
            target_forecast = pd.Series(
                var_forecast[target_col].values,
                name=f"VAR({lag})",
                index=test_df.index[:len(var_forecast)]
            )
            
            results[f'var_{lag}'] = {
                'model': model,
                'forecast': target_forecast,
                'lag': lag
            }
            
        except Exception as e:
            logger.warning(f"VAR({lag}) failed: {str(e)}")
            results[f'var_{lag}'] = {'error': str(e), 'forecast': None}
    
    # 3. VARMAX with exogenous variables (if available)
    logger.info("\n--- VARMAX Model ---")
    # Use time features as exogenous
    exog_candidates = ['month_sin', 'month_cos', 'dayofweek_sin', 'holidays_count']
    available_exog = [col for col in exog_candidates if col in train_df.columns]
    
    if available_exog:
        try:
            varmax_train = train_df[endog_cols].dropna()
            exog_train = train_df[available_exog].loc[varmax_train.index]
            
            model = VARMAXModel(
                order=(1, 0),
                exog_vars=available_exog
            )
            model.fit(varmax_train, exog_train)
            
            # For forecasting, we need future exog values
            exog_test = test_df[available_exog].iloc[:len(varmax_train)]
            
            varmax_forecast = model.forecast(len(test_df), exog_future=None)
            
            target_forecast = pd.Series(
                varmax_forecast[target_col].values,
                name="VARMAX",
                index=test_df.index[:len(varmax_forecast)]
            )
            
            results['varmax'] = {
                'model': model,
                'forecast': target_forecast,
                'exog_vars': available_exog,
                'aic': model.get_aic(),
                'bic': model.get_bic()
            }
            logger.info(f"VARMAX completed. AIC: {model.get_aic():.2f}")
            
        except Exception as e:
            logger.warning(f"VARMAX failed: {str(e)}")
            results['varmax'] = {'error': str(e), 'forecast': None}
    else:
        logger.info("No exogenous variables available for VARMAX.")
    
    logger.info("=" * 60)
    logger.info(f"VAR/VARMAX modeling complete. Models run: {len(results)}")
    logger.info("=" * 60)
    
    return results
