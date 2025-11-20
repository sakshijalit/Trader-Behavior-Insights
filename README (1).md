# Trader_Behavior_Insights

## Overview
Analyze how Bitcoin market sentiment (Fear & Greed Index) relates to trader performance in Hyperliquid historical trade data. This repository includes a Jupyter notebook that performs cleaning, feature engineering, EDA, basic predictive modeling, and outputs aggregated summaries.

## Files
- `Trader_Behavior_Insights.ipynb` - main notebook
- `historical_data.csv` - Hyperliquid trade data (download separately)
- `fear_greed.csv` - Fear & Greed index (download separately)
- `daily_market_summary.csv`, `daily_account_summary.csv` - generated outputs
- `requirements.txt` - Python dependencies

## How to run
1. Create a new Python environment (recommended). Example using venv:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Place `historical_data.csv` and `fear_greed.csv` in the repository folder.
3. Open `Trader_Behavior_Insights.ipynb` in JupyterLab or Jupyter Notebook and run cells.

## Expected outputs
- `daily_market_summary.csv` — aggregated market-level daily metrics
- `daily_account_summary.csv` — aggregated per-account-per-day metrics
- Figures saved under `/figures` (if you choose to save plots)

## Short summary of findings (fill after running)
- Finding 1: ...
- Finding 2: ...

## Contact
[Your Name] — [email] — [phone]
