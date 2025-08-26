# Sales Demand Forecasting (LSTM/RNN)

## Overview
A full example pipeline that:
- Extracts daily sales from SQL (or uses synthetic CSV)
- Engineers time-series features (lags, rolling means, holiday flags)
- Trains an LSTM (TensorFlow/Keras) with a simple grid search
- Produces predictions CSV consumable by Tableau dashboards

## Quickstart (local)
1. Install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
