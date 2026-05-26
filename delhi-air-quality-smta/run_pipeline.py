#!/usr/bin/env python3
"""
Run script for Delhi Air Quality Time Series Forecasting Pipeline.
Execute this script to run the complete analysis.

For Kaggle Notebook:
    !python run_pipeline.py

For local execution:
    python run_pipeline.py
"""

import sys
from pathlib import Path

# Add src directory to path
src_dir = Path(__file__).parent / 'src'
sys.path.insert(0, str(src_dir))

from main import run_complete_pipeline
from config import IS_KAGGLE, INPUT_DIR

if __name__ == "__main__":
    print("=" * 80)
    print("DELHI AIR QUALITY TIME SERIES FORECASTING")
    print("Statistical Methods & Time Series Analysis (SMTA)")
    print("=" * 80)
    
    if IS_KAGGLE:
        print("\nRunning on Kaggle...")
        print(f"Input directory: {INPUT_DIR}")
    else:
        print("\nRunning locally...")
    
    # Run the complete pipeline
    results = run_complete_pipeline(input_dir=INPUT_DIR)
    
    print("\n" + "=" * 80)
    print("EXECUTION COMPLETE")
    print("=" * 80)
    print(f"\nBest Model: {results.get('best_model', 'N/A')}")
    print(f"\nCheck the output directory for all generated files.")
