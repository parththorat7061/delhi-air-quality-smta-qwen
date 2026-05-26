"""
Preprocessing module for Delhi Air Quality Time Series.
Creates features for statistical modeling while avoiding data leakage.
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple

from config import TARGET_COLUMN, POLLUTANT_COLUMNS

logger = logging.getLogger(__name__)


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-based features from datetime index.
    
    Args:
        df: DataFrame with datetime index
        
    Returns:
        DataFrame with additional time features
    """
    logger.info("Creating time-based features...")
    
    df = df.copy()
    
    # Basic time features
    df['year'] = df.index.year
    df['month'] = df.index.month
    df['day'] = df.index.day
    df['dayofweek'] = df.index.dayofweek  # 0=Monday, 6=Sunday
    df['dayofyear'] = df.index.dayofyear
    df['quarter'] = df.index.quarter
    df['weekofyear'] = df.index.isocalendar().week.astype(int)
    
    # Cyclical encoding for month (captures seasonality)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Cyclical encoding for day of week
    df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    
    # Cyclical encoding for day of year (annual seasonality)
    df['dayofyear_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
    df['dayofyear_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)
    
    # Weekend indicator
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    
    logger.info(f"Created time features: month, day, dayofweek, quarter, cyclical encodings")
    
    return df


def create_lag_features(df: pd.DataFrame, 
                        target_col: str = TARGET_COLUMN,
                        lags: Optional[List[int]] = None) -> pd.DataFrame:
    """
    Create lag features for the target variable.
    Important: Only use past values to avoid data leakage.
    
    Args:
        df: DataFrame with datetime index
        target_col: Name of target column
        lags: List of lag periods to create
        
    Returns:
        DataFrame with lag features
    """
    logger.info("Creating lag features...")
    
    df = df.copy()
    
    if lags is None:
        # Default lags: 1 day, 7 days (weekly), 30 days (monthly)
        lags = [1, 7, 14, 30]
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    logger.info(f"Created lag features for lags: {lags}")
    
    return df


def create_rolling_features(df: pd.DataFrame,
                            target_col: str = TARGET_COLUMN,
                            windows: Optional[List[int]] = None) -> pd.DataFrame:
    """
    Create rolling window statistics features.
    Uses only past data (center=False) to avoid lookahead bias.
    
    Args:
        df: DataFrame with datetime index
        target_col: Name of target column
        windows: List of window sizes
        
    Returns:
        DataFrame with rolling features
    """
    logger.info("Creating rolling window features...")
    
    df = df.copy()
    
    if windows is None:
        windows = [7, 14, 30]  # Weekly, bi-weekly, monthly
    
    for window in windows:
        # Rolling mean (only past data)
        df[f'{target_col}_rolling_mean_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).mean()
        )
        
        # Rolling standard deviation
        df[f'{target_col}_rolling_std_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).std()
        )
        
        # Rolling min/max
        df[f'{target_col}_rolling_min_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).min()
        )
        df[f'{target_col}_rolling_max_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).max()
        )
    
    logger.info(f"Created rolling features for windows: {windows}")
    
    return df


def create_exogenous_features(df: pd.DataFrame,
                              pollutant_cols: List[str] = None,
                              include_lags: bool = True) -> pd.DataFrame:
    """
    Create exogenous features from pollutant columns and other variables.
    
    Args:
        df: DataFrame with all columns
        pollutant_cols: List of pollutant column names
        include_lags: Whether to include lagged pollutant values
        
    Returns:
        DataFrame with exogenous features
    """
    logger.info("Creating exogenous features...")
    
    df = df.copy()
    
    if pollutant_cols is None:
        pollutant_cols = POLLUTANT_COLUMNS
    
    # Filter to available columns
    available_pollutants = [col for col in pollutant_cols if col in df.columns]
    
    if not available_pollutants:
        logger.warning("No pollutant columns found for exogenous features.")
        return df
    
    logger.info(f"Using pollutant columns: {available_pollutants}")
    
    # Create lag features for pollutants (if requested)
    if include_lags:
        for col in available_pollutants:
            # 1-day lag for each pollutant
            df[f'{col}_lag_1'] = df[col].shift(1)
            
            # 7-day lag for weekly pattern
            df[f'{col}_lag_7'] = df[col].shift(7)
    
    # Create rolling means for pollutants
    for col in available_pollutants:
        df[f'{col}_rolling_mean_7'] = (
            df[col].shift(1).rolling(window=7, min_periods=1).mean()
        )
    
    logger.info("Created exogenous features from pollutants.")
    
    return df


def prepare_modeling_data(df: pd.DataFrame,
                          target_col: str = TARGET_COLUMN,
                          create_lags: bool = True,
                          create_rolling: bool = True,
                          create_exog: bool = True,
                          drop_na: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare complete dataset for statistical modeling.
    
    Args:
        df: Input DataFrame with datetime index
        target_col: Target variable name
        create_lags: Whether to create lag features
        create_rolling: Whether to create rolling features
        create_exog: Whether to create exogenous features
        drop_na: Whether to drop rows with NaN values
        
    Returns:
        Tuple of (feature DataFrame, target Series)
    """
    logger.info("=" * 60)
    logger.info("Preparing data for statistical modeling")
    logger.info("=" * 60)
    
    # Store original shape
    original_rows = len(df)
    
    # Create time features
    df = create_time_features(df)
    
    # Create lag features
    if create_lags:
        df = create_lag_features(df, target_col=target_col)
    
    # Create rolling features
    if create_rolling:
        df = create_rolling_features(df, target_col=target_col)
    
    # Create exogenous features
    if create_exog:
        df = create_exogenous_features(df)
    
    # Separate features and target
    y = df[target_col].copy()
    
    # Remove target column from features
    X = df.drop(columns=[target_col])
    
    # Handle missing values
    if drop_na:
        # Find rows with any NaN
        mask = X.isna().any(axis=1) | y.isna()
        nan_count = mask.sum()
        
        if nan_count > 0:
            logger.info(f"Dropping {nan_count} rows with NaN values")
            X = X[~mask]
            y = y[~mask]
    
    final_rows = len(y)
    logger.info(f"Data preparation complete. Rows: {original_rows} -> {final_rows}")
    logger.info(f"Feature columns: {X.shape[1]}")
    logger.info("=" * 60)
    
    return X, y


def train_test_split_chronological(X: pd.DataFrame,
                                    y: pd.Series,
                                    train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform chronological train-test split (no shuffling).
    
    Args:
        X: Feature DataFrame
        y: Target Series
        train_ratio: Ratio of data for training
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    logger.info(f"Performing chronological train-test split (train ratio: {train_ratio})")
    
    n_samples = len(y)
    train_size = int(n_samples * train_ratio)
    
    X_train = X.iloc[:train_size]
    X_test = X.iloc[train_size:]
    y_train = y.iloc[:train_size]
    y_test = y.iloc[train_size:]
    
    logger.info(f"Train set: {len(y_train)} samples ({len(y_train)/n_samples*100:.1f}%)")
    logger.info(f"Test set: {len(y_test)} samples ({len(y_test)/n_samples*100:.1f}%)")
    logger.info(f"Train period: {y_train.index.min()} to {y_train.index.max()}")
    logger.info(f"Test period: {y_test.index.min()} to {y_test.index.max()}")
    
    return X_train, X_test, y_train, y_test
