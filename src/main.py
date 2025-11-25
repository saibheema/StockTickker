import argparse
from src.data.loader import fetch_data, fetch_fundamental_data
from src.data.sentiment import fetch_alpha_vantage_sentiment
from src.analysis.features import add_features
from src.models.predictor import train_model
from src.config import ALPHA_VANTAGE_API_KEY

def main():
    parser = argparse.ArgumentParser(description="StockTikker CLI")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock Ticker Symbol")
    args = parser.parse_args()
    
    ticker = args.ticker
    print(f"Running analysis for {ticker}...")
    
    # 1. Data Collection
    df, stock, futures_df = fetch_data(ticker)
    
    # 2. Fetch Historical Sentiment
    sentiment_series = fetch_alpha_vantage_sentiment(ticker, ALPHA_VANTAGE_API_KEY)
    
    # 3. Fetch Fundamentals
    earnings_df = fetch_fundamental_data(stock)
    
    # 4. Feature Engineering
    df = add_features(df, sentiment_series, earnings_df)
    
    # 5. Train Model
    model, X_test, features = train_model(df)
    
    if model:
        print("Analysis complete.")
    else:
        print("Analysis failed.")

if __name__ == "__main__":
    main()
