# Delhi Air Quality Time Series Forecasting

## Statistical Methods & Time Series Analysis (SMTA) Project

A comprehensive research-grade codebase for forecasting Delhi Air Quality Index (AQI) using statistical time series models.

---

## 📋 Project Overview

**Objective:** Build and compare multiple statistical time series models for forecasting Delhi's Air Quality Index (AQI) using historical air quality data.

**Dataset:** Delhi Air Quality Dataset from Kaggle  
**Target Variable:** AQI (Air Quality Index)  
**Environment:** Kaggle Notebook compatible

---

## 📁 Project Structure

```
delhi-air-quality-smta/
│
├── data/
│   ├── raw/              # Raw data (Kaggle input)
│   └── processed/        # Processed data outputs
│
├── notebooks/
│   └── exploratory_analysis.ipynb  # Optional Jupyter notebook
│
├── src/
│   ├── config.py         # Configuration and global settings
│   ├── data_loader.py    # Data loading and preprocessing
│   ├── preprocessing.py  # Feature engineering
│   ├── eda.py            # Exploratory Data Analysis
│   ├── stationarity.py   # ADF, KPSS tests
│   ├── decomposition.py  # STL and classical decomposition
│   ├── models_baseline.py    # Naive, MA, Exponential Smoothing
│   ├── models_arima.py       # ARIMA models
│   ├── models_sarima.py      # SARIMA models
│   ├── models_sarimax.py     # SARIMAX with exogenous variables
│   ├── models_var.py         # VAR/VARMAX multivariate models
│   ├── evaluation.py     # Metrics: MAE, RMSE, MAPE, sMAPE, MASE
│   ├── visualization.py  # Plot generation
│   └── main.py           # Main pipeline orchestration
│
├── reports/
│   ├── figures/          # Generated plots and visualizations
│   └── tables/           # CSV tables with results
│
├── requirements.txt      # Python dependencies
├── run_pipeline.py       # Main execution script
└── README.md            # This file
```

---

## 🚀 Kaggle Execution Instructions

### Step 1: Create a New Kaggle Notebook

1. Go to [kaggle.com](https://www.kaggle.com)
2. Click "Create" → "New Notebook"
3. Choose Python as the language

### Step 2: Add the Dataset

1. In the notebook sidebar, click "Add data"
2. Search for: `delhi-air-quality-dataset`
3. Click the "+" button to add it
4. The dataset will be available at: `/kaggle/input/delhi-air-quality-dataset/`

### Step 3: Install Required Packages

```python
!pip install pmdarima -q
```

> Note: Most packages (pandas, numpy, statsmodels, matplotlib, seaborn, scikit-learn) are pre-installed on Kaggle.

### Step 4: Upload the Codebase

Option A: Copy all source files directly into the notebook cells

Option B: Use the `%run` magic command after uploading files

### Step 5: Run the Pipeline

```python
# Install any missing packages
!pip install pmdarima -q

# Run the complete pipeline
!python run_pipeline.py
```

Or execute cell-by-cell:

```python
import sys
sys.path.insert(0, '/kaggle/working/delhi-air-quality-smta/src')

from main import run_complete_pipeline
results = run_complete_pipeline()
```

---

## 📊 Statistical Models Implemented

### Baseline Models
1. **Naive Forecast** - Last observed value
2. **Seasonal Naive** - Value from same season in previous cycle
3. **Moving Average** - Rolling window average
4. **Simple Exponential Smoothing (SES)** - Weighted average with exponential decay
5. **Holt's Linear Trend** - Double exponential smoothing with trend
6. **Holt-Winters** - Triple exponential smoothing with trend and seasonality

### ARIMA Family
7. **ARIMA** - AutoRegressive Integrated Moving Average
8. **SARIMA** - Seasonal ARIMA
9. **SARIMAX** - SARIMA with exogenous variables
10. **ARIMAX** - ARIMA with exogenous variables

### Multivariate Models
11. **VAR** - Vector Autoregression
12. **VARMAX** - VAR with exogenous variables

---

## 📈 Evaluation Metrics

All models are compared using:
- **MAE** - Mean Absolute Error
- **RMSE** - Root Mean Squared Error
- **MAPE** - Mean Absolute Percentage Error
- **sMAPE** - Symmetric Mean Absolute Percentage Error
- **MASE** - Mean Absolute Scaled Error
- **AIC/BIC** - Information criteria (where applicable)

---

## 📝 Generated Outputs

### Figures (`/kaggle/working/reports/figures/`)
- AQI over time plot
- Pollutant trends
- Monthly seasonality boxplots
- Weekday patterns
- Holiday vs non-holiday comparison
- Correlation heatmap
- Rolling statistics
- ACF/PACF plots
- Stationarity test results
- Decomposition components (STL)
- Actual vs forecast for each model
- Residual diagnostics
- Model comparison bar charts
- Best model forecast

### Tables (`/kaggle/working/reports/tables/`)
- Dataset metadata
- Summary statistics
- Missing values summary
- Stationarity test results
- Model comparison table
- Best model forecast values

### Reports (`/kaggle/working/`)
- `pipeline.log` - Detailed execution log
- `analysis_summary.txt` - Text summary of results

---

## 🔧 Configuration

Edit `src/config.py` to customize:
- Train/test split ratio (default: 80/20)
- Seasonal periods
- Visualization settings
- Output directories

---

## 📚 Dependencies

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scipy>=1.9.0
statsmodels>=0.14.0
pmdarima>=2.0.0 (optional, for auto ARIMA)
scikit-learn>=1.1.0
```

---

## 🎯 Key Features

✅ **Kaggle-Compatible**: Uses `/kaggle/input/` and `/kaggle/working/` paths  
✅ **Automatic CSV Detection**: Finds dataset file automatically  
✅ **Comprehensive EDA**: 10+ visualization types  
✅ **Stationarity Testing**: ADF and KPSS tests with interpretation  
✅ **Time Series Decomposition**: STL and classical methods  
✅ **Multiple Models**: 12+ statistical forecasting models  
✅ **No ML/DL**: Purely statistical methods as required  
✅ **Chronological Split**: Proper time-series train/test split  
✅ **Evaluation Metrics**: 5 error metrics + AIC/BIC  
✅ **Publication-Quality Plots**: Ready for research papers  
✅ **Detailed Logging**: Complete execution trace  

---

## 📄 Citation

If you use this codebase for your research, please cite:

```
Delhi Air Quality Time Series Forecasting using Statistical Models
Statistical Methods & Time Series Analysis (SMTA) Project
```

---

## 👨‍💻 Author

Created for SMTA course project on time series forecasting.

---

## 📞 Support

For issues or questions, check the generated `pipeline.log` file for detailed error messages.
