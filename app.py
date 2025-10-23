from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from datetime import datetime
import io
import base64
import os

app = Flask(__name__)

class StockPricePredictor:
    def __init__(self, ticker, start_date, end_date):
        self.ticker = ticker.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.model = None

    def fetch_data(self):
        """Fetch stock data from Yahoo Finance"""
        self.data = yf.download(self.ticker, start=self.start_date, end=self.end_date, progress=False)
        if len(self.data) == 0:
            raise ValueError(f"No data found for ticker {self.ticker}")
        return self.data

    def preprocess_data(self):
        """Preprocess and engineer features"""
        df = self.data.copy()

        # Calculate moving averages
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()

        # Calculate volatility
        df['Volatility'] = df['Close'].rolling(window=10).std()

        # Calculate daily returns
        df['Daily_Return'] = df['Close'].pct_change()

        # Calculate price change
        df['Price_Change'] = df['Close'] - df['Open']

        # Create target variable
        df['Target'] = df['Close'].shift(-1)

        # Drop NaN values
        df.dropna(inplace=True)

        self.data = df
        return df

    def prepare_train_test(self, test_size=0.2):
        """Split data into training and testing sets"""
        features = ['Open', 'High', 'Low', 'Volume', 'MA_5', 'MA_10',
                   'MA_20', 'Volatility', 'Daily_Return', 'Price_Change']

        X = self.data[features]
        y = self.data['Target']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )

        return X_train, X_test, y_train, y_test

    def train_model(self, X_train, y_train, model_type='linear'):
        """Train the regression model"""
        if model_type == 'linear':
            self.model = LinearRegression()
        elif model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=1.0)

        self.model.fit(X_train, y_train)
        return self.model

    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        return y_pred, {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}

    def create_plot(self, y_test, y_pred):
        """Create visualization and return as base64 string"""
        plt.figure(figsize=(14, 7))

        # Plot 1: Actual vs Predicted
        plt.subplot(2, 1, 1)
        plt.plot(y_test.index, y_test.values, label='Actual Price', color='blue', linewidth=2)
        plt.plot(y_test.index, y_pred, label='Predicted Price', color='red', linestyle='--', linewidth=2)
        plt.title(f'{self.ticker} Stock Price Prediction', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price ($)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot 2: Prediction Error
        plt.subplot(2, 1, 2)
        error = y_test.values - y_pred
        plt.plot(y_test.index, error, label='Prediction Error', color='green', linewidth=1.5)
        plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        plt.title('Prediction Error Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Error ($)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        # Convert to base64
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=150, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()

        return plot_url

    def predict_next_day(self):
        """Predict the next day's closing price"""
        features = ['Open', 'High', 'Low', 'Volume', 'MA_5', 'MA_10',
                   'MA_20', 'Volatility', 'Daily_Return', 'Price_Change']

        last_features = self.data[features].iloc[-1:].values
        prediction = self.model.predict(last_features)[0]
        last_close = float(self.data['Close'].iloc[-1])

        return last_close, prediction


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        ticker = request.form.get('ticker', 'AAPL').upper()
        model_type = request.form.get('model_type', 'linear')

        # Date range
        end_date = datetime.today().strftime('%Y-%m-%d')
        start_date = '2020-01-01'

        # Initialize and run predictor
        predictor = StockPricePredictor(ticker, start_date, end_date)

        # Fetch and process data
        predictor.fetch_data()
        predictor.preprocess_data()

        # Train model
        X_train, X_test, y_train, y_test = predictor.prepare_train_test(test_size=0.2)
        predictor.train_model(X_train, y_train, model_type=model_type)

        # Evaluate
        y_pred, metrics = predictor.evaluate_model(X_test, y_test)

        # Create plot
        plot_url = predictor.create_plot(y_test, y_pred)

        # Predict next day
        last_close, next_day_pred = predictor.predict_next_day()

        # Calculate change
        price_change = next_day_pred - last_close
        percent_change = (price_change / last_close) * 100

        return jsonify({
            'success': True,
            'ticker': ticker,
            'last_close': round(last_close, 2),
            'prediction': round(next_day_pred, 2),
            'price_change': round(price_change, 2),
            'percent_change': round(percent_change, 2),
            'metrics': {
                'rmse': round(metrics['rmse'], 2),
                'mae': round(metrics['mae'], 2),
                'r2': round(metrics['r2'], 4)
            },
            'plot': plot_url
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
