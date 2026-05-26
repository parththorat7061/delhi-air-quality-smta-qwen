"""
Data loading module for Delhi Air Quality dataset.
Handles automatic CSV detection and loading from Kaggle paths.
"""

import os
import glob
import logging
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

from config import INPUT_DIR, TARGET_COLUMN, DATE_COLUMNS

logger = logging.getLogger(__name__)


def find_csv_file(input_dir: Path) -> Optional[Path]:
    """
    Automatically search for CSV files in the input directory.
    
    Args:
        input_dir: Path to the input directory
        
    Returns:
        Path to the first CSV file found, or None if not found
    """
    csv_files = list(input_dir.glob('*.csv'))
    
    if not csv_files:
        # Try subdirectories
        csv_files = list(input_dir.rglob('*.csv'))
    
    if csv_files:
        logger.info(f"Found CSV file(s): {[f.name for f in csv_files]}")
        return csv_files[0]  # Return the first one
    
    logger.warning(f"No CSV files found in {input_dir}")
    return None


def load_data(input_dir: Optional[Path] = None, 
              filename: Optional[str] = None) -> pd.DataFrame:
    """
    Load the Delhi Air Quality dataset.
    
    Args:
        input_dir: Path to input directory (uses config default if None)
        filename: Specific filename (auto-detects if None)
        
    Returns:
        DataFrame with loaded data
    """
    if input_dir is None:
        input_dir = INPUT_DIR
    
    logger.info(f"Loading data from: {input_dir}")
    
    # Find CSV file
    if filename:
        csv_path = input_dir / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"File not found: {csv_path}")
    else:
        csv_path = find_csv_file(input_dir)
        if csv_path is None:
            raise FileNotFoundError(
                f"No CSV file found in {input_dir}. "
                "Please check the dataset path."
            )
    
    logger.info(f"Reading CSV file: {csv_path}")
    
    # Load data
    df = pd.read_csv(csv_path)
    
    logger.info(f"Loaded dataset with shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    
    return df


def construct_datetime(df: pd.DataFrame, 
                       date_col: str = 'date',
                       month_col: str = 'month',
                       year_col: str = 'year') -> pd.DataFrame:
    """
    Construct datetime index from date, month, and year columns.
    
    Args:
        df: Input DataFrame
        date_col: Name of date/day column
        month_col: Name of month column
        year_col: Name of year column
        
    Returns:
        DataFrame with datetime index
    """
    logger.info("Constructing datetime index...")
    
    # Check which columns exist
    available_cols = set(df.columns.str.lower())
    
    # Try different combinations
    if year_col.lower() in available_cols and month_col.lower() in available_cols:
        # Use year, month, and date/day
        date_column = None
        for col in ['date', 'day', 'days']:
            if col.lower() in available_cols:
                date_column = col
                break
        
        if date_column:
            # Create datetime from components
            df['datetime'] = pd.to_datetime(
                df[[year_col, month_col, date_column]].rename(
                    columns={year_col: 'year', month_col: 'month', date_column: 'day'}
                ).assign(day=df[date_column].astype(int))
            )
        else:
            # Only year and month available
            logger.warning("Date/day column not found. Using year-month only.")
            df['datetime'] = pd.to_datetime(
                df[[year_col, month_col]].assign(day=1).rename(
                    columns={year_col: 'year', month_col: 'month'}
                )
            )
    elif date_col.lower() in available_cols:
        # Try to parse date column directly
        df['datetime'] = pd.to_datetime(df[date_col], errors='coerce')
        
        if df['datetime'].isna().all():
            logger.warning("Could not parse date column. Trying alternative formats...")
            # Try different formats
            for fmt in ['%d/%m/%Y', '%m/%d/%Y', '%Y-%m-%d', '%d-%m-%Y']:
                try:
                    df['datetime'] = pd.to_datetime(df[date_col], format=fmt)
                    if not df['datetime'].isna().all():
                        logger.info(f"Successfully parsed dates with format: {fmt}")
                        break
                except Exception:
                    continue
    else:
        logger.warning("No date columns found. Using row index as time indicator.")
        df['datetime'] = pd.date_range(
            start='2000-01-01', 
            periods=len(df), 
            freq='D'
        )
    
    # Handle parsing failures
    if df['datetime'].isna().sum() > 0:
        logger.warning(f"{df['datetime'].isna().sum()} rows have invalid dates. Dropping them.")
        df = df.dropna(subset=['datetime'])
    
    # Sort by datetime
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Set datetime as index
    df = df.set_index('datetime')
    
    logger.info(f"DateTime index created. Range: {df.index.min()} to {df.index.max()}")
    logger.info(f"Frequency inferred: {pd.infer_freq(df.index)}")
    
    return df


def handle_missing_values(df: pd.DataFrame, 
                          target_col: str = TARGET_COLUMN,
                          method: str = 'interpolate') -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Args:
        df: Input DataFrame
        target_col: Target variable column name
        method: Method for handling missing values ('drop', 'interpolate', 'forward_fill')
        
    Returns:
        DataFrame with missing values handled
    """
    logger.info(f"Handling missing values using method: {method}")
    
    # Report initial missing values
    missing_before = df.isnull().sum()
    logger.info(f"Missing values before cleaning:\n{missing_before[missing_before > 0]}")
    
    if method == 'drop':
        df = df.dropna()
    elif method == 'interpolate':
        # Interpolate numeric columns
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
        # Drop any remaining NaN at edges
        df = df.dropna()
    elif method == 'forward_fill':
        df = df.fillna(method='ffill').dropna()
    else:
        logger.warning(f"Unknown method '{method}'. Using interpolation.")
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
        df = df.dropna()
    
    # Report final missing values
    missing_after = df.isnull().sum()
    if missing_after.sum() > 0:
        logger.warning(f"Missing values after cleaning:\n{missing_after[missing_after > 0]}")
    else:
        logger.info("All missing values handled successfully.")
    
    return df


def load_and_preprocess(input_dir: Optional[Path] = None,
                        filename: Optional[str] = None,
                        handle_missing: bool = True,
                        missing_method: str = 'interpolate') -> Tuple[pd.DataFrame, dict]:
    """
    Complete data loading and preprocessing pipeline.
    
    Args:
        input_dir: Path to input directory
        filename: Specific filename
        handle_missing: Whether to handle missing values
        missing_method: Method for handling missing values
        
    Returns:
        Tuple of (DataFrame, metadata dict)
    """
    logger.info("=" * 60)
    logger.info("Starting data loading pipeline")
    logger.info("=" * 60)
    
    # Load raw data
    df = load_data(input_dir, filename)
    
    # Store original shape
    original_shape = df.shape
    
    # Construct datetime
    df = construct_datetime(df)
    
    # Handle missing values
    if handle_missing:
        df = handle_missing_values(df, method=missing_method)
    
    # Clean column names (lowercase, replace spaces with underscores)
    df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
    
    # Create metadata
    metadata = {
        'original_shape': original_shape,
        'final_shape': df.shape,
        'date_range': (df.index.min(), df.index.max()),
        'frequency': pd.infer_freq(df.index),
        'columns': list(df.columns),
        'target_column': TARGET_COLUMN,
        'missing_values_handled': handle_missing,
        'rows_removed': original_shape[0] - df.shape[0]
    }
    
    logger.info("=" * 60)
    logger.info("Data loading completed successfully")
    logger.info(f"Final dataset shape: {df.shape}")
    logger.info(f"Date range: {metadata['date_range']}")
    logger.info("=" * 60)
    
    return df, metadata
