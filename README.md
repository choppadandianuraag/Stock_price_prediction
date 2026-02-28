# Stock Price Predictor

A machine learning project that predicts Google's stock closing price using historical OHLCV data.

## Dataset

- **Source**: `Google.csv`
- **Target**: `close` (closing price)
- **Features**: Previous day's `open`, `high`, `low`, `volume` (lagged to avoid leakage) + `day`, `month`, `year` extracted from the date

## Methodology

- Date column parsed and decomposed into `day`, `month`, `year`
- **Lag features**: all price/volume columns shifted by 1 day so the model predicts today's close using yesterday's data (no data leakage)
- Train/test split: 80/20, `shuffle=False` to preserve time order

## Models & Results

| Model | RMSE | R² Score |
|---|---|---|
| **Linear Regression** | **2.4503** | **0.9888** |
| Random Forest | 6.8537 | 0.9127 |
| XGBoost | 7.1079 | 0.9061 |
| AdaBoost | 8.2828 | 0.8725 |
| Gradient Boosting | 53.5154 | -4.3208 |

## Best Model

**Linear Regression** achieved the best performance with:
- **RMSE: 2.4503** — average prediction error of ~$2.45
- **R² Score: 0.9888** — explains 98.88% of variance in closing price

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
```

## Usage

Open and run `stock_price_predictor.ipynb` sequentially from top to bottom.
