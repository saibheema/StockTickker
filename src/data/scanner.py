import yfinance as yf
import pandas as pd

def get_high_volume_tickers(universe=None, min_volume=5000000, top_n=10):
    """
    Scans a list of tickers and returns those with high volume.
    Since yfinance doesn't have a built-in screener, we scan a predefined universe.
    """
    if universe is None:
        # Default Universe: Tech, EV, Semi, High Beta
        universe = [
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "AMD", 
            "NFLX", "INTC", "QCOM", "CSCO", "CMCSA", "PEP", "AVGO", "TXN",
            "ADBE", "PYPL", "AMAT", "SBUX", "PLTR", "SOFI", "MARA", "COIN",
            "GME", "AMC", "ROKU", "SQ", "SHOP", "NET"
        ]
        
    print(f"Scanning {len(universe)} tickers for volume > {min_volume/1000000:.1f}M...")
    
    # Use yf.Tickers for batch fetching (faster than loop)
    tickers = yf.Tickers(" ".join(universe))
    
    results = []
    
    for symbol in universe:
        try:
            # Access info (this might be slow for many tickers, but okay for ~30)
            # Alternative: Download 1d history for last 5 days and check avg volume
            hist = tickers.tickers[symbol].history(period="5d")
            
            if hist.empty:
                continue
                
            avg_vol = hist['Volume'].mean()
            last_vol = hist['Volume'].iloc[-1]
            last_close = hist['Close'].iloc[-1]
            pct_change = (hist['Close'].iloc[-1] - hist['Close'].iloc[-2]) / hist['Close'].iloc[-2]
            
            if avg_vol > min_volume:
                results.append({
                    "Ticker": symbol,
                    "Price": last_close,
                    "Change": pct_change,
                    "Volume": last_vol,
                    "Avg_Volume": avg_vol,
                    "Vol_Rel": last_vol / avg_vol # Relative Volume
                })
        except Exception as e:
            print(f"Error scanning {symbol}: {e}")
            continue
            
    # Create DataFrame
    df = pd.DataFrame(results)
    
    if df.empty:
        return df
        
    # Sort by Relative Volume (Unusual activity) or Raw Volume
    df = df.sort_values(by="Volume", ascending=False).head(top_n)
    
    return df

if __name__ == "__main__":
    # Test the scanner
    top_stocks = get_high_volume_tickers()
    print("\nTop High Volume Stocks:")
    print(top_stocks[['Ticker', 'Price', 'Change', 'Volume', 'Vol_Rel']])
