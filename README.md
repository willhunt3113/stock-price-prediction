# Stock Price Prediction with Linear Regression

A machine learning project that predicts next-day stock closing prices using historical data and linear regression.

## Features

- Fetch real-time stock data from Yahoo Finance
- Data preprocessing and normalization
- Feature engineering (moving averages, volatility, daily returns)
- Multiple regression models (Linear, Ridge, Lasso)
- Model evaluation with metrics (MSE, RMSE, MAE, R²)
- Visualization of predictions vs actual prices
- Next-day price prediction

## Installation

1. Navigate to the project directory:
```bash
cd /Users/willhunt/dev/stock-price-prediction
```

2. Install required libraries:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the script with default settings (predicts AAPL stock):
```bash
python stock_predictor.py
```

### Customize Stock and Parameters

Edit the `main()` function in `stock_predictor.py`:

```python
# Configuration
TICKER = 'GOOGL'  # Change to any stock ticker
START_DATE = '2020-01-01'
END_DATE = datetime.today().strftime('%Y-%m-%d')
MODEL_TYPE = 'linear'  # Options: 'linear', 'ridge', 'lasso'
```

### Popular Stock Tickers
- **AAPL** - Apple
- **GOOGL** - Google
- **MSFT** - Microsoft
- **TSLA** - Tesla
- **AMZN** - Amazon
- **META** - Meta (Facebook)
- **NVDA** - NVIDIA

## How It Works

1. **Data Collection**: Fetches historical stock data using Yahoo Finance API
2. **Feature Engineering**: Creates features like:
   - Moving averages (5, 10, 20 days)
   - Volatility (10-day standard deviation)
   - Daily returns
   - Price changes
3. **Model Training**: Trains regression model on 80% of data
4. **Evaluation**: Tests model on remaining 20% and calculates metrics
5. **Visualization**: Generates charts showing predictions vs actual prices
6. **Prediction**: Predicts next day's closing price

## Output

The script will:
- Print performance metrics (RMSE, MAE, R² score)
- Save a visualization as `{TICKER}_prediction.png`
- Display predicted next-day closing price

## Example Output

```
Fetching data for AAPL...
Data fetched: 1234 rows
Preprocessing data and creating features...
Features created. Dataset shape: (1200, 15)
Training linear regression model...
Model training complete!

Model Performance Metrics:
Mean Squared Error (MSE): $2.45
Root Mean Squared Error (RMSE): $1.57
Mean Absolute Error (MAE): $1.23
R² Score: 0.9845

==================================================
Next Day Price Prediction for AAPL
==================================================
Last Closing Price: $175.43
Predicted Next Day Price: $176.12
==================================================
```

## Skills Covered

- Data preprocessing and normalization
- Feature engineering
- Regression modeling (Linear, Ridge, Lasso)
- Model evaluation
- Data visualization
- Working with financial APIs

## Libraries Used

- **pandas**: Data manipulation
- **numpy**: Numerical computations
- **matplotlib**: Data visualization
- **yfinance**: Stock data retrieval
- **scikit-learn**: Machine learning models and metrics

## Notes

- This is for educational purposes only
- Past performance does not guarantee future results
- Do not use for actual trading decisions
- Stock prices are influenced by many factors beyond historical data

## License

MIT License - Feel free to use and modify for learning purposes.
