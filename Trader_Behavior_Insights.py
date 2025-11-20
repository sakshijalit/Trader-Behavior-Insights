# Trader_Behavior_Insights.ipynb (single-cell script form)
# This file is a Python script representation of the Jupyter notebook.
# You can paste into a .py or into a notebook cell. For convenience a .ipynb is also created.
# Requirements: pandas, numpy, matplotlib, seaborn, scikit-learn, statsmodels, shap
# pip install -r requirements.txt

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# modeling & stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from scipy.stats import spearmanr, kruskal

# --------------- 1. Load data -----------------
# Update the filenames below if you saved with different names
trades = pd.read_csv('historical_data.csv', parse_dates=['time'], low_memory=False)
sent = pd.read_csv('fear_greed.csv', low_memory=False)

print('trades rows,cols:', trades.shape)
print('sent rows,cols:', sent.shape)

# --------------- 2. Clean & normalize column names -----------------
trades.columns = trades.columns.str.strip().str.lower().str.replace(' ', '_')
sent.columns = sent.columns.str.strip().str.lower().str.replace(' ', '_')

# --------------- 3. Ensure numeric fields -----------------
for col in ['closedpnl','leverage','size','execution_price']:
    if col in trades.columns:
        trades[col] = pd.to_numeric(trades[col], errors='coerce')

# --------------- 4. Create trade-level features -----------------
if 'side' in trades.columns:
    trades['side'] = trades['side'].astype(str).str.lower()
    trades['side_sign'] = trades['side'].map({'buy':1,'long':1,'sell':-1,'short':-1}).fillna(0)

# Align timestamps to dates for daily aggregation
if 'time' in trades.columns:
    trades['time'] = pd.to_datetime(trades['time'], errors='coerce')
    trades['trade_date'] = trades['time'].dt.floor('D')
else:
    raise ValueError('Expected column `time` in trades dataset')

# --------------- 5. Aggregate per-account per-day -----------------
agg_funcs = {
    'closedpnl': ['sum','mean','median'],
    'size': ['sum','mean'],
    'leverage': ['mean'],
    'execution_price': ['count']
}

# handle potential different column names
count_col = None
for c in ['execution_price','price','price_executed','executionprice']:
    if c in trades.columns:
        count_col = c
        break

if count_col is None:
    trades['__count_col__'] = 1
    count_col = '__count_col__'

agg = {
    'closedpnl': ['sum','mean','median'],
    'size': ['sum','mean'],
    'leverage': ['mean'],
    count_col: ['count']
}

daily_account = trades.groupby(['account','trade_date']).agg(agg)
daily_account.columns = ['_'.join(col).strip() for col in daily_account.columns.values]
daily_account = daily_account.reset_index().rename(columns={f'{count_col}_count':'num_trades'})

# Win rate per account-day
trades['is_win'] = trades['closedpnl'] > 0
win_rate = trades.groupby(['account','trade_date'])['is_win'].mean().reset_index().rename(columns={'is_win':'win_rate'})
daily_account = daily_account.merge(win_rate, on=['account','trade_date'], how='left')

# --------------- 6. Prepare sentiment (fear & greed) dataset -----------------
# Find a date column in sent
date_col = None
for c in ['date','day','datetime','time']:
    if c in sent.columns:
        date_col = c
        break

if date_col is None:
    # assume first column is date-like
    date_col = sent.columns[0]

sent['date'] = pd.to_datetime(sent[date_col], errors='coerce').dt.floor('D')

# sentiment label column
label_col = None
for c in ['classification','classification_label','label','sentiment','category']:
    if c in sent.columns:
        label_col = c
        break

if label_col is None:
    # fallback: second column
    label_col = sent.columns[1] if len(sent.columns) > 1 else sent.columns[0]

sent['sentiment_category'] = sent[label_col].astype(str).str.lower()

# If numeric score exists (0-100), preserve it as well
score_col = None
for c in ['value','score','fear_greed_score','fear_greed_index','fg_score']:
    if c in sent.columns:
        score_col = c
        break

if score_col:
    sent['sentiment_score'] = pd.to_numeric(sent[score_col], errors='coerce')

# --------------- 7. Merge datasets -----------------
daily_account = daily_account.merge(sent[['date','sentiment_category','sentiment_score']].drop_duplicates('date'),
                                    left_on='trade_date', right_on='date', how='left')
if 'date' in daily_account.columns:
    daily_account.drop(columns=['date'], inplace=True)

# --------------- 8. Market-level aggregation -----------------
daily_market = daily_account.groupby('trade_date').agg({
    'closedpnl_sum':'sum',
    'closedpnl_mean':'mean',
    'num_trades':'sum',
    'win_rate':'mean'
}).reset_index()

# Join sentiment
sent_daily = sent.drop_duplicates(subset=['date'])[['date','sentiment_category','sentiment_score']]
daily_market = daily_market.merge(sent_daily, left_on='trade_date', right_on='date', how='left')

# --------------- 9. Exploratory visualizations -----------------
plt.figure(figsize=(12,5))
plt.plot(daily_market['trade_date'], daily_market['closedpnl_sum'], label='Total PnL')
plt.title('Daily total closed PnL over time')
plt.xlabel('Date')
plt.ylabel('Total closed PnL')
plt.legend()
plt.tight_layout()
plt.show()

# Boxplot: closedPnl by sentiment
plt.figure(figsize=(8,5))
sns.boxplot(x='sentiment_category', y='closedpnl_sum', data=daily_market.dropna())
plt.title('Distribution of daily total PnL by sentiment category')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# --------------- 10. Correlations & stats -----------------
# If sentiment_score exists use it, else map categorical to codes
if 'sentiment_score' in daily_market.columns:
    daily_market['sent_code'] = daily_market['sentiment_score']
else:
    sent_map = {'extreme fear':0,'fear':1,'neutral':2,'greed':3,'extreme greed':4}
    daily_market['sent_code'] = daily_market['sentiment_category'].map(sent_map)

# Spearman correlation
numeric_cols = ['closedpnl_sum','num_trades','win_rate']
valid = daily_market.dropna(subset=['sent_code'])
if not valid.empty:
    for col in numeric_cols:
        corr, p = spearmanr(valid[col].fillna(0).values, valid['sent_code'].values)
        print(f'Spearman corr between {col} and sentiment: {corr:.4f} (p={p:.4g})')

# Kruskal-Wallis across categories
groups = [g['closedpnl_sum'].dropna().values for k,g in daily_market.groupby('sentiment_category')]
if len(groups) >= 2:
    stat, p = kruskal(*groups)
    print('Kruskal-Wallis stat:', stat, 'p:', p)

# --------------- 11. Simple predictive model -----------------
# Predict whether an account-day is profitable
daily_account['profitable_day'] = (daily_account['closedpnl_sum'] > 0).astype(int)
# encode sentiment
if 'sentiment_score' in daily_account.columns:
    daily_account['sent_code'] = daily_account['sentiment_score'].fillna(-1)
else:
    daily_account['sent_code'] = daily_account['sentiment_category'].map({'extreme fear':0,'fear':1,'neutral':2,'greed':3,'extreme greed':4}).fillna(-1)

features = ['num_trades','closedpnl_mean','win_rate','leverage_mean','sent_code']
for f in features:
    if f not in daily_account.columns:
        daily_account[f] = 0

X = daily_account[features].fillna(0)
y = daily_account['profitable_day']

if len(y.unique()) > 1:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:,1]

    print('Accuracy:', accuracy_score(y_test, y_pred))
    print('ROC AUC:', roc_auc_score(y_test, y_proba))

    fi = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    print('Feature importances:\\n', fi)
else:
    print('Not enough variation in target to train classifier')

# --------------- 12. Save outputs -----------------
daily_market.to_csv('daily_market_summary.csv', index=False)
daily_account.to_csv('daily_account_summary.csv', index=False)

print('Saved daily_market_summary.csv and daily_account_summary.csv')
