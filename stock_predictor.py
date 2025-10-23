import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from datetime import datetime, timedelta

class StockPricePredictor:
    def __init__(self, ticker, start_date, end_date):
        """
        Initialize the stock price predictor

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
            start_date: Start date for historical data (YYYY-MM-DD)
            end_date: End date for historical data (YYYY-MM-DD)
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.model = None

    def fetch_data(self):
        """Fetch stock data from Yahoo Finance"""
        print(f"Fetching data for {self.ticker}...")
        self.data = yf.download(self.ticker, start=self.start_date, end=self.end_date)
        print(f"Data fetched: {len(self.data)} rows")
        return self.data

    def preprocess_data(self):
        """Preprocess and engineer features"""
        print("Preprocessing data and creating features...")

        # Create a copy to avoid modifying original
        df = self.data.copy()

        # Calculate moving averages
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()

        # Calculate volatility (standard deviation)
        df['Volatility'] = df['Close'].rolling(window=10).std()

        # Calculate daily returns
        df['Daily_Return'] = df['Close'].pct_change()

        # Calculate price change
        df['Price_Change'] = df['Close'] - df['Open']

        # Create target variable (next day's closing price)
        df['Target'] = df['Close'].shift(-1)

        # Drop rows with NaN values
        df.dropna(inplace=True)

        self.data = df
        print(f"Features created. Dataset shape: {df.shape}")
        return df

    def prepare_train_test(self, test_size=0.2):
        """Split data into training and testing sets"""
        print("Splitting data into train and test sets...")

        # Select features
        features = ['Open', 'High', 'Low', 'Volume', 'MA_5', 'MA_10',
                   'MA_20', 'Volatility', 'Daily_Return', 'Price_Change']

        X = self.data[features]
        y = self.data['Target']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )

        print(f"Training set: {len(X_train)} samples")
        print(f"Testing set: {len(X_test)} samples")

        return X_train, X_test, y_train, y_test

    def train_model(self, X_train, y_train, model_type='linear'):
        """Train the regression model"""
        print(f"Training {model_type} regression model...")

        if model_type == 'linear':
            self.model = LinearRegression()
        elif model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=1.0)
        else:
            raise ValueError("Model type must be 'linear', 'ridge', or 'lasso'")

        self.model.fit(X_train, y_train)
        print("Model training complete!")
        return self.model

    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        print("\nEvaluating model...")

        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\nModel Performance Metrics:")
        print(f"Mean Squared Error (MSE): ${mse:.2f}")
        print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
        print(f"Mean Absolute Error (MAE): ${mae:.2f}")
        print(f"R² Score: {r2:.4f}")

        return y_pred, {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}

    def visualize_predictions(self, y_test, y_pred):
        """Visualize actual vs predicted prices"""
        print("\nGenerating visualization...")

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
        plt.savefig(f'{self.ticker}_prediction.png', dpi=300, bbox_inches='tight')
        print(f"Visualization saved as '{self.ticker}_prediction.png'")
        plt.close()

    def predict_next_day(self):
        """Predict the next day's closing price"""
        # Get the last row of features
        features = ['Open', 'High', 'Low', 'Volume', 'MA_5', 'MA_10',
                   'MA_20', 'Volatility', 'Daily_Return', 'Price_Change']

        last_features = self.data[features].iloc[-1:].values
        prediction = self.model.predict(last_features)[0]

        last_close = float(self.data['Close'].iloc[-1])

        print(f"\n{'='*50}")
        print(f"Next Day Price Prediction for {self.ticker}")
        print(f"{'='*50}")
        print(f"Last Closing Price: ${last_close:.2f}")
        print(f"Predicted Next Day Price: ${prediction:.2f}")
        print(f"{'='*50}\n")

        return prediction


def main():
    # Configuration
    TICKER = 'GOOGL'  # Change to any stock ticker (AAPL, GOOGL, MSFT, TSLA, etc.)
    START_DATE = '2020-01-01'
    END_DATE = datetime.today().strftime('%Y-%m-%d')
    MODEL_TYPE = 'linear'  # Options: 'linear', 'ridge', 'lasso'

    # Initialize predictor
    predictor = StockPricePredictor(TICKER, START_DATE, END_DATE)

    # Step 1: Fetch data
    predictor.fetch_data()

    # Step 2: Preprocess and engineer features
    predictor.preprocess_data()

    # Step 3: Prepare train/test split
    X_train, X_test, y_train, y_test = predictor.prepare_train_test(test_size=0.2)

    # Step 4: Train model
    predictor.train_model(X_train, y_train, model_type=MODEL_TYPE)

    # Step 5: Evaluate model
    y_pred, metrics = predictor.evaluate_model(X_test, y_test)

    # Step 6: Visualize results
    predictor.visualize_predictions(y_test, y_pred)

    # Step 7: Predict next day's price
    predictor.predict_next_day()


if __name__ == "__main__":
    main()
