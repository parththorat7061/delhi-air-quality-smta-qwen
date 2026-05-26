"""
Configuration file for Delhi Air Quality Time Series Forecasting Project.
Contains all global settings, paths, and parameters.
"""

import os
from pathlib import Path

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Detect if running on Kaggle
IS_KAGGLE = os.path.exists('/kaggle')

if IS_KAGGLE:
    # Kaggle paths
    INPUT_DIR = Path('/kaggle/input/delhi-air-quality-dataset/')
    OUTPUT_DIR = Path('/kaggle/working/')
else:
    # Local development paths (fallback)
    PROJECT_ROOT = Path(__file__).parent.parent
    INPUT_DIR = PROJECT_ROOT / 'data' / 'raw'
    OUTPUT_DIR = PROJECT_ROOT / 'reports'

# Output subdirectories
DATA_RAW_DIR = OUTPUT_DIR / 'data' / 'raw'
DATA_PROCESSED_DIR = OUTPUT_DIR / 'data' / 'processed'
FIGURES_DIR = OUTPUT_DIR / 'reports' / 'figures'
TABLES_DIR = OUTPUT_DIR / 'reports' / 'tables'

# Ensure directories exist
for directory in [DATA_RAW_DIR, DATA_PROCESSED_DIR, FIGURES_DIR, TABLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# Target variable
TARGET_COLUMN = 'aqi'

# Pollutant columns (exogenous variables)
POLLUTANT_COLUMNS = ['pm2_5', 'pm10', 'no2', 'so2', 'co', 'ozone']

# Date-related columns
DATE_COLUMNS = ['date', 'month', 'year']

# Categorical/time features
TIME_FEATURES = ['days', 'holidays_count']

# =============================================================================
# MODELING CONFIGURATION
# =============================================================================

# Train-test split ratio (chronological)
TRAIN_RATIO = 0.8

# Random seed for reproducibility
RANDOM_SEED = 42

# Forecast horizon (days)
FORECAST_HORIZON = None  # Will be set to test set size

# =============================================================================
# STATISTICAL TEST CONFIGURATION
# =============================================================================

# Significance level for stationarity tests
ALPHA = 0.05

# Maximum lag for ACF/PACF
MAX_LAG = 30

# =============================================================================
# MODEL PARAMETERS
# =============================================================================

# ARIMA/SARIMA parameter search ranges
ARIMA_P_RANGE = range(0, 4)
ARIMA_D_RANGE = range(0, 3)
ARIMA_Q_RANGE = range(0, 4)

# Seasonal period (daily data: weekly=7, monthly~=30, yearly=365)
SEASONAL_PERIOD_WEEKLY = 7
SEASONAL_PERIOD_MONTHLY = 30
SEASONAL_PERIOD_YEARLY = 365

# Default seasonal period for SARIMA (use weekly for daily data)
DEFAULT_SEASONAL_PERIOD = SEASONAL_PERIOD_WEEKLY

# =============================================================================
# VISUALIZATION CONFIGURATION
# =============================================================================

# Plot settings
FIG_SIZE = (14, 6)
DPI = 150
STYLE = 'seaborn-v0_8-whitegrid'

# Color palette
COLOR_PALETTE = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'tertiary': '#F18F01',
    'success': '#2ECC71',
    'danger': '#E74C3C',
    'warning': '#F39C12',
    'info': '#3498DB'
}

# =============================================================================
# EVALUATION METRICS
# =============================================================================

METRICS_LIST = ['MAE', 'RMSE', 'MAPE', 'sMAPE', 'MASE']

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'
