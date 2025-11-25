import yfinance as yf
import pandas as pd
import time
import os
from datetime import datetime
import argparse

def log_option_chain(ticker, interval_minutes=3):
    """
    Logs option chain data for a given ticker every `interval_minutes`.
    Saves to data/{ticker}_option_log.csv
    """
    print(f"Starting Option Chain Logger for {ticker}...")
    print(f"Interval: {interval_minutes} minutes. Press Ctrl+C to stop.")
    
    output_file = f"data/{ticker}_option_log.csv"
    
    # Create data directory if not exists
    os.makedirs("data", exist_ok=True)
    
    while True:
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] Fetching data...")
            
            stock = yf.Ticker(ticker)
            exps = stock.options
            
            if not exps:
                print("No options data found.")
                time.sleep(60)
                continue
                
            # Get nearest expiration
            exp_date = exps[0]
            opt = stock.option_chain(exp_date)
            
            # Process Calls
            calls = opt.calls.copy()
            calls['Type'] = 'Call'
            calls['Expiration'] = exp_date
            
            # Process Puts
            puts = opt.puts.copy()
            puts['Type'] = 'Put'
            puts['Expiration'] = exp_date
            
            # Combine
            df = pd.concat([calls, puts])
            df['Timestamp'] = timestamp
            df['Underlying_Price'] = stock.history(period="1d")['Close'].iloc[-1]
            
            # Select relevant columns
            cols = ['Timestamp', 'Type', 'Expiration', 'strike', 'lastPrice', 'bid', 'ask', 'change', 'percentChange', 'volume', 'openInterest', 'impliedVolatility', 'Underlying_Price']
            df = df[cols]
            
            # Append to CSV
            header = not os.path.exists(output_file)
            df.to_csv(output_file, mode='a', header=header, index=False)
            
            print(f"Logged {len(df)} records to {output_file}")
            
        except Exception as e:
            print(f"Error: {e}")
            
        # Wait for next interval
        time.sleep(interval_minutes * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Log Option Chain Data')
    parser.add_argument('ticker', type=str, help='Stock Ticker (e.g., TSLA)')
    parser.add_argument('--interval', type=int, default=3, help='Interval in minutes')
    
    args = parser.parse_args()
    
    log_option_chain(args.ticker, args.interval)
