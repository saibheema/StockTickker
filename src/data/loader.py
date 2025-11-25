import yfinance as yf
import pandas as pd
from src.utils.helpers import remove_tz

def fetch_data(ticker):
    """Fetches historical data for a given ticker and macro indicators."""
    print(f"Fetching data for {ticker}...")
    stock = yf.Ticker(ticker)
    df = stock.history(period="5y") # 5 years of data
    
    # Fetch Macro & Hedge Fund Proxies
    print("Fetching macro and futures data...")
    
    # 1. 10-Year Treasury Yield (^TNX) - Interest Rate Proxy
    treasury = yf.Ticker("^TNX")
    macro_df = treasury.history(period="5y")['Close'].rename("10Y_Yield")
    
    # 2. VIX (^VIX) - Options Market Fear Gauge (Historical Options Proxy)
    vix = yf.Ticker("^VIX")
    try:
        vix_hist = vix.history(period="5y")
        if not vix_hist.empty and 'Close' in vix_hist.columns:
            vix_df = vix_hist['Close'].rename("VIX_Close")
        else:
            vix_df = pd.Series(dtype='float64')
    except Exception:
        vix_df = pd.Series(dtype='float64')
    
    # 3. S&P 500 Futures (ES=F) - Broad Market Sentiment/Liquidity
    # Note: Futures data might be limited in history or have gaps
    futures = yf.Ticker("ES=F")
    try:
        futures_hist = futures.history(period="5y")
        if not futures_hist.empty and 'Close' in futures_hist.columns:
            futures_df = futures_hist[['Close', 'Volume']].rename(columns={'Close': 'Futures_Close', 'Volume': 'Futures_Volume'})
        else:
            futures_df = pd.DataFrame(columns=['Futures_Close', 'Futures_Volume'])
    except Exception:
        futures_df = pd.DataFrame(columns=['Futures_Close', 'Futures_Volume'])
    
    df = remove_tz(df)
    macro_df = remove_tz(macro_df)
    vix_df = remove_tz(vix_df)
    futures_df = remove_tz(futures_df)
    
    # Merge all external data
    # Use left join to keep stock dates
    df = df.join(macro_df, how='left')
    df = df.join(vix_df, how='left')
    df = df.join(futures_df, how='left')
    
    # Forward fill macro/futures data (as they might have different trading days)
    df = df.ffill().bfill()
    
    print(f"Data shape after macro/futures merge: {df.shape}")
    
    return df, stock, futures_df

def fetch_fundamental_data(stock):
    """
    Fetches historical earnings and fundamental data.
    Returns a DataFrame with earnings dates and surprise % to merge with price data.
    """
    print("Fetching fundamental data (Earnings)...")
    try:
        # 1. Earnings Dates & Surprise
        earnings = stock.earnings_dates
        if earnings is None or earnings.empty:
            return None
            
        # Rename columns for clarity
        # Columns usually: ['EPS Estimate', 'Reported EPS', 'Surprise(%)']
        earnings = earnings.rename(columns={'Surprise(%)': 'Earnings_Surprise'})
        
        # Ensure index is datetime and timezone-naive
        earnings.index = pd.to_datetime(earnings.index).tz_localize(None)
        
        # We only care about the date, not the time
        earnings['Date'] = earnings.index.normalize()
        
        # Filter for relevant columns
        earnings_df = earnings[['Date', 'Earnings_Surprise']].copy()
        
        # Remove duplicates if any (sometimes multiple entries for same date)
        earnings_df = earnings_df.drop_duplicates(subset=['Date'])
        
        # Set Date as index for merging
        earnings_df = earnings_df.set_index('Date')
        
        return earnings_df
        
    except Exception as e:
        print(f"Error fetching fundamentals: {e}")
        return None
