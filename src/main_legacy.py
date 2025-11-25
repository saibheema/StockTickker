import yfinance as yf
import pandas as pd
import numpy as np
import ta
import xgboost as xgb
import shap
import requests
import json
import os
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split, RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report
from sklearn.multioutput import MultiOutputRegressor
from sklearn.utils.class_weight import compute_sample_weight
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv
import warnings

# Suppress fragmentation warnings from iterative feature addition
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

# Load environment variables
load_dotenv()

# Configuration
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")
PREDICTION_LOG_FILE = "data/prediction_log.csv"

def log_prediction(ticker, prediction_date, predicted_class, confidence, target_date):
    """Logs a new prediction to the CSV file."""
    print(f"Logging prediction for {ticker} on {prediction_date}...")
    
    # Create file if it doesn't exist
    if not os.path.exists(PREDICTION_LOG_FILE):
        df = pd.DataFrame(columns=[
            "Ticker", "Prediction_Date", "Target_Date", 
            "Predicted_Class", "Confidence", 
            "Actual_Return", "Actual_Class", "Correct"
        ])
        df.to_csv(PREDICTION_LOG_FILE, index=False)
    
    # Load existing log
    df = pd.read_csv(PREDICTION_LOG_FILE)
    
    # Check if we already logged this prediction (avoid duplicates)
    # We assume one prediction per ticker per day
    mask = (df["Ticker"] == ticker) & (df["Prediction_Date"] == str(prediction_date))
    if not df[mask].empty:
        print("Prediction already logged for this date.")
        return

    # Append new row
    new_row = {
        "Ticker": ticker,
        "Prediction_Date": str(prediction_date),
        "Target_Date": str(target_date),
        "Predicted_Class": predicted_class,
        "Confidence": confidence,
        "Actual_Return": None,
        "Actual_Class": None,
        "Correct": None
    }
    
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(PREDICTION_LOG_FILE, index=False)
    print("Prediction logged.")

def verify_predictions(ticker):
    """
    Checks past predictions against actual price data to verify accuracy.
    Updates the log file with actual outcomes.
    """
    if not os.path.exists(PREDICTION_LOG_FILE):
        return pd.DataFrame()
        
    df_log = pd.read_csv(PREDICTION_LOG_FILE)
    
    # Filter for this ticker and rows that haven't been verified yet
    # We also need to check if the Target_Date has passed
    today = datetime.now().date()
    
    # Fetch recent data for verification
    # We need enough history to cover the oldest unverified prediction
    stock = yf.Ticker(ticker)
    hist = stock.history(period="3mo") # 3 months should be enough buffer
    hist.index = hist.index.tz_localize(None).normalize()
    
    updated = False
    
    for index, row in df_log.iterrows():
        if row["Ticker"] != ticker:
            continue
            
        # If already verified, skip
        if pd.notna(row["Actual_Class"]):
            continue
            
        target_date_str = row["Target_Date"]
        target_date = datetime.strptime(target_date_str, "%Y-%m-%d").date()
        
        # If target date is in the future, we can't verify yet
        if target_date > today:
            continue
            
        # Verify!
        # Get Price on Prediction Date
        pred_date_str = row["Prediction_Date"]
        pred_date = datetime.strptime(pred_date_str, "%Y-%m-%d").date()
        
        # Find closest available trading days
        try:
            # We use 'asof' or nearest index lookup
            # But simple loc might fail if date is weekend. 
            # Let's use reindexing or searchsorted if needed, but try simple first.
            
            # Get price at prediction (t)
            # We look for the date in history. If exact date missing, take next available?
            # Actually, prediction was made on a specific data point.
            # Let's assume the log date is correct.
            
            if pd.Timestamp(pred_date) not in hist.index or pd.Timestamp(target_date) not in hist.index:
                # Maybe dates are slightly off due to weekends/holidays
                # Skip for now if exact match not found
                continue
                
            price_t = hist.loc[pd.Timestamp(pred_date)]["Close"]
            price_t_plus_5 = hist.loc[pd.Timestamp(target_date)]["Close"]
            
            # Calculate Actual Return
            actual_return = (price_t_plus_5 - price_t) / price_t
            
            # Determine Actual Class (Using same logic as training)
            # We need the ATR threshold used at that time... 
            # Complexity: We didn't log the ATR. 
            # Simplification: Use the fixed 3% or recalculate ATR here.
            # Let's recalculate ATR for that day.
            
            # Calculate ATR on the fly for that window
            # Need 'High', 'Low', 'Close'
            # We can just use a fixed 3% for the log verification to keep it robust, 
            # OR try to reconstruct the dynamic threshold.
            # Let's use a fixed 3% for the scorecard to be consistent with "Significant Move"
            threshold = 0.03 
            
            if actual_return > threshold:
                actual_class = 1 # Buy
            elif actual_return < -threshold:
                actual_class = 2 # Sell
            else:
                actual_class = 0 # Neutral
                
            # Update Row
            df_log.at[index, "Actual_Return"] = actual_return
            df_log.at[index, "Actual_Class"] = actual_class
            df_log.at[index, "Correct"] = (actual_class == row["Predicted_Class"])
            
            updated = True
            
        except KeyError:
            # Date not found in history (e.g. holiday)
            continue
            
    if updated:
        df_log.to_csv(PREDICTION_LOG_FILE, index=False)
        print("Prediction log updated with actuals.")
        
    return df_log[df_log["Ticker"] == ticker]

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
    
    # Ensure indices are compatible (remove timezone info for simplicity)
    def remove_tz(data):
        if data.empty: return data
        if isinstance(data.index, pd.DatetimeIndex):
            try:
                data.index = data.index.tz_localize(None)
            except TypeError:
                # Likely already tz-aware, try converting
                try:
                    data.index = data.index.tz_convert(None)
                except:
                    pass
        return data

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

def analyze_oi_price_action(df, futures_df):
    """
    Analyzes the relationship between Price, Open Interest (Futures), and Volume
    to determine market sentiment (Long Buildup, Short Covering, etc.).
    """
    print("Analyzing OI & Price Action...")
    
    # We need Futures OI data, but yfinance 'ES=F' often lacks OI.
    # We will use Volume as a proxy for activity if OI is missing, 
    # OR we can infer from the stock's own volume/price action if we assume it correlates.
    # Ideally, we'd have real Futures OI. 
    # For this demo, we'll simulate the logic using Stock Price & Stock Volume 
    # (assuming Volume spike + Price move correlates with OI buildup in a simplified model).
    
    # Real Logic requires: Price Change, OI Change.
    # Matrix:
    # Price Up, OI Up -> Long Buildup (Bullish)
    # Price Up, OI Down -> Short Covering (Bullish but weakening)
    # Price Down, OI Up -> Short Buildup (Bearish)
    # Price Down, OI Down -> Long Unwinding (Bearish but weakening)
    
    # Since we don't have daily OI history easily from yfinance for free, 
    # we will use Volume trends as a proxy for "Interest".
    # High Volume + Price Trend = Strong Interest (Buildup)
    # Low Volume + Price Trend = Weak Interest (Unwinding/Covering)
    
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    
    price_change = latest['Close'] - prev['Close']
    # We use Volume as proxy for OI change direction (imperfect but functional for demo)
    # If Volume is > 20-day avg, we assume "High Interest" (OI Up proxy)
    # If Volume is < 20-day avg, we assume "Low Interest" (OI Down proxy)
    
    vol_avg = df['Volume'].rolling(20).mean().iloc[-1]
    is_high_interest = latest['Volume'] > vol_avg
    
    if price_change > 0 and is_high_interest:
        signal = "Long Buildup"
        sentiment = "Bullish (Strong)"
    elif price_change > 0 and not is_high_interest:
        signal = "Short Covering"
        sentiment = "Bullish (Weak/Bounce)"
    elif price_change < 0 and is_high_interest:
        signal = "Short Buildup"
        sentiment = "Bearish (Strong)"
    elif price_change < 0 and not is_high_interest:
        signal = "Long Unwinding"
        sentiment = "Bearish (Weak/Correction)"
    else:
        signal = "Neutral"
        sentiment = "Neutral"
        
    return {
        "signal": signal,
        "sentiment": sentiment,
        "price_change": price_change,
        "volume_spike": is_high_interest
    }

def fetch_options_chain_analysis(stock):
    """
    Fetches CURRENT options chain data to analyze hedge fund positioning.
    Calculates Put/Call Ratio, Max Pain, and Support/Resistance levels.
    """
    try:
        print("Fetching options chain...")
        # Get expiration dates
        exps = stock.options
        if not exps:
            return None
            
        # Get the nearest monthly expiration (usually more liquidity)
        next_exp = exps[0]
        
        opt = stock.option_chain(next_exp)
        calls = opt.calls
        puts = opt.puts
        
        # 1. Put/Call Volume Ratio (Sentiment)
        total_call_vol = calls['volume'].sum()
        total_put_vol = puts['volume'].sum()
        pc_ratio_vol = total_put_vol / total_call_vol if total_call_vol > 0 else 0
        
        # 2. Put/Call Open Interest Ratio (Hedging/Positioning)
        total_call_oi = calls['openInterest'].sum()
        total_put_oi = puts['openInterest'].sum()
        pc_ratio_oi = total_put_oi / total_call_oi if total_call_oi > 0 else 0
        
        # 3. Max Pain
        strikes = sorted(list(set(calls['strike'].tolist() + puts['strike'].tolist())))
        max_pain = 0
        min_loss = float('inf')
        
        for strike in strikes:
            call_loss = calls.apply(lambda x: max(0, strike - x['strike']) * x['openInterest'], axis=1).sum()
            put_loss = puts.apply(lambda x: max(0, x['strike'] - strike) * x['openInterest'], axis=1).sum()
            total_loss = call_loss + put_loss
            
            if total_loss < min_loss:
                min_loss = total_loss
                max_pain = strike
        
        # 4. Support & Resistance (Ceiling/Floor)
        # Resistance = Strike with Max Call OI
        # Support = Strike with Max Put OI
        
        # Find max OI rows
        max_call_oi_row = calls.loc[calls['openInterest'].idxmax()] if not calls.empty else None
        max_put_oi_row = puts.loc[puts['openInterest'].idxmax()] if not puts.empty else None
        
        resistance_level = max_call_oi_row['strike'] if max_call_oi_row is not None else 0
        support_level = max_put_oi_row['strike'] if max_put_oi_row is not None else 0
        
        return {
            "expiration": next_exp,
            "pc_ratio_volume": pc_ratio_vol,
            "pc_ratio_oi": pc_ratio_oi,
            "max_pain": max_pain,
            "resistance_level": resistance_level,
            "support_level": support_level,
            "total_call_oi": total_call_oi,
            "total_put_oi": total_put_oi,
            "calls_df": calls,
            "puts_df": puts
        }
        
    except Exception as e:
        print(f"Error fetching options: {e}")
        return None

def fetch_alpha_vantage_sentiment(ticker, api_key):
    """
    Fetches historical sentiment data from Alpha Vantage.
    Limits: 25 requests/day. We fetch up to 1000 items.
    """
    cache_file = f"data/{ticker}_sentiment_cache.json"
    
    # Check cache first to save API calls
    if os.path.exists(cache_file):
        print(f"Loading sentiment from cache: {cache_file}")
        with open(cache_file, 'r') as f:
            data = json.load(f)
    else:
        print(f"Fetching sentiment from Alpha Vantage for {ticker}...")
        url = f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={ticker}&limit=1000&apikey={api_key}"
        response = requests.get(url)
        data = response.json()
        
        # Save to cache if valid
        if "feed" in data:
            with open(cache_file, 'w') as f:
                json.dump(data, f)
        else:
            print("Warning: No feed found in Alpha Vantage response or API limit reached.")
            print(data)
            return pd.DataFrame()

    if "feed" not in data:
        return pd.DataFrame()

    # Process feed
    sentiment_data = []
    for item in data["feed"]:
        # Parse date: "20250410T153000" -> datetime
        date_str = item["time_published"]
        date_obj = datetime.strptime(date_str, "%Y%m%dT%H%M%S")
        date_only = date_obj.date()
        
        sentiment_score = float(item["overall_sentiment_score"])
        sentiment_data.append({"Date": date_only, "News_Sentiment": sentiment_score})
    
    if not sentiment_data:
        return pd.DataFrame()

    # Create DataFrame and aggregate by day
    sent_df = pd.DataFrame(sentiment_data)
    sent_df["Date"] = pd.to_datetime(sent_df["Date"])
    daily_sentiment = sent_df.groupby("Date")["News_Sentiment"].mean()
    
    return daily_sentiment

def get_current_sentiment(stock):
    """
    Fetches current news from yfinance and calculates average sentiment.
    Note: yfinance only provides recent news, so this is mainly for inference, not historical training.
    """
    print("Fetching current news sentiment...")
    news = stock.news
    if not news:
        return 0.0
    
    analyzer = SentimentIntensityAnalyzer()
    scores = []
    
    for article in news:
        title = article.get('title', '')
        score = analyzer.polarity_scores(title)['compound']
        scores.append(score)
        
    avg_sentiment = np.mean(scores) if scores else 0.0
    print(f"Average News Sentiment: {avg_sentiment:.4f}")
    return avg_sentiment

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

def fetch_perplexity_trends(ticker):
    """
    Fetches current trends and news summary from Perplexity API.
    Caches the result for 4 hours to avoid excessive API calls.
    """
    if not PERPLEXITY_API_KEY:
        print("Perplexity API key not found. Skipping trend analysis.")
        return None

    cache_file = f"data/{ticker}_perplexity_cache.json"
    current_time = datetime.now()

    # Check cache
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)
            
            cached_time = datetime.fromisoformat(cache_data["timestamp"])
            time_diff = current_time - cached_time
            
            if time_diff < timedelta(hours=4):
                print(f"Loading Perplexity trends from cache (age: {time_diff})...")
                return cache_data["content"]
            else:
                print(f"Cache expired (age: {time_diff}). Fetching new data...")
        except Exception as e:
            print(f"Error reading cache: {e}")
        
    print(f"Fetching trends for {ticker} from Perplexity...")
    
    url = "https://api.perplexity.ai/chat/completions"
    
    payload = {
        "model": "sonar-pro",
        "messages": [
            {
                "role": "system",
                "content": "You are a senior financial analyst. Provide a concise summary of the latest major trends, news, and market sentiment affecting the stock. Focus on recent events (last 7 days) that could drive price action."
            },
            {
                "role": "user",
                "content": f"What are the current major trends and news affecting {ticker} stock? Summarize in 3 bullet points."
            }
        ]
    }
    
    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post(url, json=payload, headers=headers)
        if response.status_code != 200:
            print(f"Perplexity API Error: {response.status_code} - {response.text}")
        response.raise_for_status()
        result = response.json()
        content = result['choices'][0]['message']['content']

        # Save to cache
        cache_data = {
            "timestamp": current_time.isoformat(),
            "content": content
        }
        with open(cache_file, 'w') as f:
            json.dump(cache_data, f)

        return content
    except Exception as e:
        print(f"Error fetching from Perplexity: {e}")
        return None

def add_features(df, sentiment_series=None, earnings_df=None):
    """Adds technical indicators, fundamentals, and other features."""
    print("Adding features...")
    
    # Ensure we have data
    if df.empty:
        return df

    # --- Fundamental Features (Earnings) ---
    if earnings_df is not None:
        # Merge earnings data
        # We use left join on index (Date)
        df = df.join(earnings_df, how='left')
        
        # Feature: Days Since Last Earnings
        # We create a boolean mask where earnings happened
        df['Is_Earnings_Date'] = df['Earnings_Surprise'].notna().astype(int)
        
        # Forward fill the last known surprise (Market memory of last result)
        df['Last_Earnings_Surprise'] = df['Earnings_Surprise'].ffill()
        
        # Fill initial NaNs with 0 (Neutral surprise)
        df['Last_Earnings_Surprise'] = df['Last_Earnings_Surprise'].fillna(0)
        
        # Calculate P/E Ratio Approximation (Price / Trailing EPS)
        # Note: We don't have exact trailing EPS time series easily, so we use a proxy
        # If we assume EPS is roughly constant between quarters, we can use a Price / (EPS * 4)
        # But simpler is just to use the Price itself relative to the last earnings surprise direction
        
        # Feature: Price Change Since Last Earnings
        # Identify the last earnings date index
        # This is complex to vectorize efficiently in pandas without a loop or complex groupby
        # Simplified approach: Days count
        # Create a group ID that increments every earnings date
        df['Earnings_Period_ID'] = df['Is_Earnings_Date'].cumsum()
        
        # Calculate days since start of this period
        # (This is a bit heavy, skipping for efficiency in this demo)
        
    else:
        df['Last_Earnings_Surprise'] = 0.0
        df['Is_Earnings_Date'] = 0

    # --- Hedge Fund / Macro Features ---
    # VIX Analysis (Fear Gauge)
    if 'VIX_Close' in df.columns:
        df['VIX_SMA_5'] = df['VIX_Close'].rolling(window=5).mean()
        df['VIX_Change'] = df['VIX_Close'].pct_change()
        # High VIX usually means market fear (bearish for stocks)
        df['Market_Fear_Signal'] = (df['VIX_Close'] > 20).astype(int)
        
    # Futures Analysis (Smart Money Flow)
    if 'Futures_Volume' in df.columns:
        df['Futures_Vol_SMA_5'] = df['Futures_Volume'].rolling(window=5).mean()
        # If Futures volume is spiking, big money is moving
        df['Futures_Activity_Spike'] = (df['Futures_Volume'] > 1.5 * df['Futures_Vol_SMA_5']).astype(int)

    # --- Fibonacci Retracement (Rolling) ---
    # Calculate Fib Levels for multiple timeframes
    # 3 Months (~63 days), 1 Month (~21 days), 1 Week (~5 days)
    
    fib_windows = {
        '3M': 63,
        '1M': 21,
        '1W': 5
    }
    
    for label, window in fib_windows.items():
        roll_max = df['High'].rolling(window=window).max()
        roll_min = df['Low'].rolling(window=window).min()
        roll_range = roll_max - roll_min
        
        df[f'Fib_{label}_0'] = roll_max
        df[f'Fib_{label}_236'] = roll_max - roll_range * 0.236
        df[f'Fib_{label}_382'] = roll_max - roll_range * 0.382
        df[f'Fib_{label}_500'] = roll_max - roll_range * 0.5
        df[f'Fib_{label}_618'] = roll_max - roll_range * 0.618
        df[f'Fib_{label}_100'] = roll_min
        
        # Distance to Golden Zone (61.8%)
        df[f'Dist_Fib_{label}_618'] = (df['Close'] - df[f'Fib_{label}_618']) / df['Close']

    # Legacy support for existing code (using 3M as default)
    df['Roll_Max'] = df['Fib_3M_0']
    df['Roll_Min'] = df['Fib_3M_100']
    df['Fib_236'] = df['Fib_3M_236']
    df['Fib_382'] = df['Fib_3M_382']
    df['Fib_500'] = df['Fib_3M_500']
    df['Fib_618'] = df['Fib_3M_618']
    df['Dist_Fib_618'] = df['Dist_Fib_3M_618']

    # Add all technical indicators using 'ta' library
    # This adds ~80 features
    # fillna=True fills NaNs with values
    df = ta.add_all_ta_features(
        df, open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True
    )
    
    print(f"Data shape after TA: {df.shape}")
    
    # --- Volume Analysis Features ---
    # Compare current volume to moving averages
    df['Volume_SMA_5'] = df['Volume'].rolling(window=5).mean()
    df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio_5_20'] = df['Volume_SMA_5'] / df['Volume_SMA_20']
    df['Volume_Shock'] = (df['Volume'] > 2 * df['Volume_SMA_20']).astype(int)
    
    # NEW: User Requested Volume Logic
    # Relaxed: Volume > 1.2x 20-day avg (Significant but not extreme)
    # Buy: Volume Spike + Price Increase
    # Sell: Volume Spike + Price Decrease
    df['Vol_Buy_Signal'] = ((df['Volume'] > 1.2 * df['Volume_SMA_20']) & (df['Close'] > df['Open'])).astype(int)
    df['Vol_Sell_Signal'] = ((df['Volume'] > 1.2 * df['Volume_SMA_20']) & (df['Close'] < df['Open'])).astype(int)
    
    # NEW: OI / Smart Money Proxy Features
    # We use Volume + Price Action to simulate OI signals (since real daily OI is hard to get free)
    # 1 = Long Buildup (Bullish), 2 = Short Covering (Weak Bullish)
    # -1 = Short Buildup (Bearish), -2 = Long Unwinding (Weak Bearish)
    conditions = [
        (df['Close'] > df['Close'].shift(1)) & (df['Volume'] > df['Volume_SMA_20']), # Long Buildup
        (df['Close'] > df['Close'].shift(1)) & (df['Volume'] <= df['Volume_SMA_20']), # Short Covering
        (df['Close'] < df['Close'].shift(1)) & (df['Volume'] > df['Volume_SMA_20']), # Short Buildup
        (df['Close'] < df['Close'].shift(1)) & (df['Volume'] <= df['Volume_SMA_20'])  # Long Unwinding
    ]
    choices = [1, 0.5, -1, -0.5] # Scaled for model input
    df['Smart_Money_Signal'] = np.select(conditions, choices, default=0)

    # NEW: Fibonacci Signal (Multi-Timeframe)
    # Buy near 61.8% Retracement (Golden Zone) on ANY timeframe (3M, 1M, 1W)
    # We define "near" as within 1% of the price
    df['Near_Golden_Zone'] = (
        (np.abs(df['Dist_Fib_3M_618']) < 0.01) | 
        (np.abs(df['Dist_Fib_1M_618']) < 0.01) | 
        (np.abs(df['Dist_Fib_1W_618']) < 0.01)
    ).astype(int)

    # NEW: Volume Z-Score (Standardized Volume)
    df['Volume_Std_20'] = df['Volume'].rolling(window=20).std()
    df['Volume_Z'] = (df['Volume'] - df['Volume_SMA_20']) / df['Volume_Std_20']
    
    # NEW: Big Deal Signal
    # High Volume (Z > 2) AND Significant Price Action (>1% move)
    # This suggests institutional activity driving price
    df['Big_Deal_Activity'] = ((df['Volume_Z'] > 2) & (np.abs(df['Close'].pct_change()) > 0.01)).astype(int)
    
    # --- Lag Features (Previous days' returns) ---
    df['Return_1d'] = df['Close'].pct_change(1)
    df['Return_5d'] = df['Close'].pct_change(5)
    
    # --- Sentiment Feature ---
    if sentiment_series is not None and not sentiment_series.empty:
        print("Merging sentiment data...")
        # Join sentiment data
        df = df.join(sentiment_series, how='left')
        # Fill missing sentiment with 0 (Neutral)
        df['News_Sentiment'] = df['News_Sentiment'].fillna(0.0)
    else:
        print("No sentiment data available, filling with 0.")
        df['News_Sentiment'] = 0.0
    
    # --- Target Definition (Dynamic Volatility-Based) ---
    # Goal: Predict significant moves relative to volatility (ATR)
    # If price moves > 1.5 * ATR(14) in 5 days, it's a Buy
    
    # Calculate ATR if not already present (pandas-ta usually adds 'volatility_atr')
    if 'volatility_atr' not in df.columns:
        df['volatility_atr'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'])
        
    df['Future_Close_5d'] = df['Close'].shift(-5)
    df['Future_Return_5d'] = (df['Future_Close_5d'] - df['Close']) / df['Close']
    
    # Dynamic Threshold: 5-day move needs to be larger than the average daily range * 2
    # This ensures we only target moves that are statistically significant for the current regime
    df['Target_Threshold'] = (df['volatility_atr'] / df['Close']) * 2 
    
    # Target Class: 
    # 0: Neutral
    # 1: Buy (> Threshold)
    # 2: Sell (< -Threshold)
    conditions = [
        (df['Future_Return_5d'] > df['Target_Threshold']),
        (df['Future_Return_5d'] < -df['Target_Threshold'])
    ]
    choices = [1, 2]
    df['Target_Class'] = np.select(conditions, choices, default=0)
    
    # Drop the future columns used for labeling so they don't leak into features
    # (We keep Target_Class)
    df = df.drop(columns=['Future_Close_5d', 'Future_Return_5d', 'Target_Threshold'])
    
    return df

def train_regression_model(df):
    """Trains a Multi-Output Regression model to predict next 5 days prices."""
    print("Training regression model (Price Trajectory)...")
    
    # Create targets for next 5 days
    # We predict Returns, not raw prices (easier for model)
    for i in range(1, 6):
        df[f'Target_Return_{i}d'] = df['Close'].shift(-i) / df['Close'] - 1
        
    # Drop NaNs created by shifting
    df_reg = df.dropna()
    
    if df_reg.empty:
        return None, None
        
    # Features
    exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits', 
                   'Target_Return', 'Target_Class', 'Earnings_Surprise', 'Earnings_Period_ID']
    # Also exclude the new targets from features
    exclude_cols += [f'Target_Return_{i}d' for i in range(1, 6)]
    
    features = [col for col in df_reg.columns if col not in exclude_cols]
    
    X = df_reg[features]
    # Multi-output target: [Day1_Ret, Day2_Ret, ..., Day5_Ret]
    y = df_reg[[f'Target_Return_{i}d' for i in range(1, 6)]]
    
    # Split
    split = int(len(df_reg) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # Train MultiOutput XGBoost
    # We use a simpler estimator for speed in this demo
    xgb_reg = xgb.XGBRegressor(
        n_estimators=100, 
        learning_rate=0.05, 
        max_depth=4, 
        objective='reg:squarederror'
    )
    
    model = MultiOutputRegressor(xgb_reg)
    model.fit(X_train, y_train)
    
    # Evaluate (RMSE on test set)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"Regression RMSE (Returns): {rmse:.4f}")
    
    return model, features

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def train_neural_network(df):
    """
    Trains a Neural Network (MLP) to compare against XGBoost.
    Neural Networks require feature scaling (StandardScaler).
    """
    print("Training Neural Network...")
    
    df = df.dropna()
    if df.empty: return None, None, None
    
    exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits', 'Target_Return', 'Target_Class', 'Earnings_Surprise', 'Earnings_Period_ID']
    features = [col for col in df.columns if col not in exclude_cols]
    
    X = df[features]
    y = df['Target_Class']
    
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # Neural Net Pipeline: Scale Data -> MLP
    # We use a simple architecture: 2 hidden layers (100, 50)
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(100, 50), 
            activation='relu', 
            solver='adam', 
            max_iter=500, 
            random_state=42,
            early_stopping=True
        )
    )
    
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Neural Network Accuracy: {acc:.2%}")
    
    return model, X_test, features

def train_model(df):
    """Trains an XGBoost model with Hyperparameter Tuning."""
    print("Training model...")
    
    # Drop NaN values created by indicators and shifting
    null_counts = df.isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        print(f"Data shape before dropna: {df.shape}")
        print("Columns with NaNs before drop (Top 10):")
        print(cols_with_nulls.sort_values(ascending=False).head(10))
        
    df = df.dropna()
    print(f"Data shape after dropping NaNs: {df.shape}")
    
    if df.empty:
        print("Error: Dataframe is empty after dropping NaNs. Check indicators.")
        return None, None, None

    # Define features
    # Exclude non-feature columns
    exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits', 'Target_Return', 'Target_Class', 'Earnings_Surprise', 'Earnings_Period_ID']
    features = [col for col in df.columns if col not in exclude_cols]
    
    X = df[features]
    y = df['Target_Class'] # Classification: 0=Neutral, 1=Buy, 2=Sell
    
    print(f"Target unique values: {y.unique()}")
    print(f"Class distribution:\n{y.value_counts(normalize=True)}")
    
    # Split data (Time-series split is better, but random for simple demo)
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # Compute sample weights for imbalance
    # This balances the impact of Buy/Sell/Neutral classes
    sample_weights = compute_sample_weight(
        class_weight='balanced',
        y=y_train
    )
    
    # Train XGBoost Multiclass with RandomizedSearchCV
    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 4, 5, 6],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.2]
    }
    
    xgb_clf = xgb.XGBClassifier(
        objective='multi:softmax', 
        num_class=3,
        eval_metric='mlogloss'
    )
    
    # TimeSeriesSplit for validation (respects time order)
    tscv = TimeSeriesSplit(n_splits=3)
    
    print("Tuning hyperparameters (this may take a moment)...")
    random_search = RandomizedSearchCV(
        xgb_clf, 
        param_distributions=param_grid, 
        n_iter=10, # Try 10 combinations
        scoring='accuracy', 
        n_jobs=-1, 
        cv=tscv, 
        verbose=1,
        random_state=42
    )
    
    # Fit with sample weights
    # Note: RandomizedSearchCV doesn't easily accept sample_weight in fit() for CV splits in older sklearn versions
    # But we can pass it to the final fit. For simplicity in this demo, we fit on X_train.
    random_search.fit(X_train, y_train, sample_weight=sample_weights)
    
    print(f"Best Parameters: {random_search.best_params_}")
    model = random_search.best_estimator_
    
    # Evaluate
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Model Accuracy: {acc:.2%}")
    print("\nClassification Report:")
    # Explicitly specify labels to handle cases where not all classes are present in the test set
    print(classification_report(y_test, preds, labels=[0, 1, 2], target_names=['Neutral', 'Buy', 'Sell'], zero_division=0))
    
    # High Confidence Evaluation
    probs = model.predict_proba(X_test)
    # Check precision if we only act when prob > 0.7 (Higher threshold for efficiency)
    threshold = 0.7
    high_conf_indices = np.where(np.max(probs, axis=1) > threshold)[0]
    
    if len(high_conf_indices) > 0:
        y_test_hc = y_test.iloc[high_conf_indices]
        preds_hc = preds[high_conf_indices]
        acc_hc = accuracy_score(y_test_hc, preds_hc)
        print(f"\nHigh Confidence (>{threshold:.0%}) Accuracy: {acc_hc:.2%} (on {len(high_conf_indices)} samples)")
    else:
        print(f"\nNo predictions with confidence > {threshold:.0%}")

    # Save model
    model.save_model("models/xgboost_model.json")
    print("Model saved to models/xgboost_model.json")
    
    return model, X_test, features

def explain_model(model, X_test, features):
    """Explains the model predictions using SHAP."""
    print("Explaining model with SHAP...")
    
    # Create object that can calculate shap values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    print(f"SHAP values type: {type(shap_values)}")
    if isinstance(shap_values, list):
        print(f"SHAP values list length: {len(shap_values)}")
        print(f"SHAP values first element shape: {shap_values[0].shape}")
    else:
        print(f"SHAP values shape: {shap_values.shape}")

    # Summary of feature importance
    if isinstance(shap_values, list): 
        # Multiclass: list of (n_samples, n_features)
        class_importances = [np.abs(c).mean(0) for c in shap_values]
        vals = np.mean(class_importances, axis=0)
    elif len(shap_values.shape) == 3:
        # Multiclass: (n_samples, n_features, n_classes) - sometimes returned by newer SHAP
        vals = np.abs(shap_values).mean(0).mean(1)
    else:
        # Binary/Regression: (n_samples, n_features)
        vals = np.abs(shap_values).mean(0)
        
    feature_importance = pd.DataFrame(list(zip(features, vals)), columns=['col_name','feature_importance_vals'])
    feature_importance.sort_values(by=['feature_importance_vals'], ascending=False, inplace=True)
    
    print("\nTop 5 Drivers of Prediction:")
    print(feature_importance.head(5))

def optimize_strategy(model, X_test, df_prices):
    """
    Iterates through confidence thresholds to find the most profitable strategy.
    Returns the best threshold and its performance metrics.
    """
    print("Optimizing trading strategy...")
    
    best_threshold = 0.5
    best_return = -float('inf')
    best_backtest = None
    
    # Get probabilities
    # Check if model supports predict_proba
    if not hasattr(model, "predict_proba"):
        print("Model does not support probability prediction. Skipping optimization.")
        return 0.5, None

    probs = model.predict_proba(X_test)
    # Class 0=Neutral, 1=Buy, 2=Sell
    # We assume this mapping based on Target_Class construction
    
    # Align prices
    # X_test index should be Dates
    test_dates = X_test.index
    
    # Get Market Returns for the test period
    # We need the return for the *next* day (t+1) relative to the signal at (t)
    # df_prices should have the full history
    subset_prices = df_prices.loc[test_dates]
    market_returns = subset_prices['Close'].pct_change().shift(-1).fillna(0)
    
    # Grid search thresholds
    # We look for a threshold that filters out weak signals
    thresholds = np.arange(0.3, 0.95, 0.05)
    
    results = []
    
    for t in thresholds:
        # Generate signals based on threshold
        # Signal = 1 if Prob(Buy) > t
        # Signal = 2 if Prob(Sell) > t
        # Else 0
        
        signals = np.zeros(len(X_test))
        
        # Vectorized signal generation
        # probs shape: (n_samples, 3) -> [Neutral, Buy, Sell]
        buy_probs = probs[:, 1]
        sell_probs = probs[:, 2]
        
        # Priority: If both > t (unlikely), take max
        # But usually softmax sums to 1, so only one can be > 0.5
        # For lower thresholds, we take the max class if it exceeds t
        
        # Simple logic:
        # If Buy > t: Signal 1
        # If Sell > t: Signal 2
        # If both (rare/impossible for t>0.5), take higher
        
        # We can use argmax logic combined with threshold
        max_prob_indices = np.argmax(probs, axis=1)
        max_probs = np.max(probs, axis=1)
        
        # Filter by threshold
        # Keep signal only if confidence > t AND it's not Neutral (0)
        active_mask = (max_probs > t) & (max_prob_indices != 0)
        
        signals[active_mask] = max_prob_indices[active_mask]
        
        # Calculate Strategy Return
        strategy_returns = np.zeros(len(X_test))
        
        # Long
        strategy_returns[signals == 1] = market_returns[signals == 1]
        # Short
        strategy_returns[signals == 2] = -1 * market_returns[signals == 2]
        
        # Transaction Costs (Simplified: 0.1% per trade)
        # trades = np.abs(np.diff(signals, prepend=0)) > 0
        # costs = trades * 0.001
        # strategy_returns -= costs
        
        total_return = np.prod(1 + strategy_returns) - 1
        
        results.append({'threshold': t, 'return': total_return})
        
        if total_return > best_return:
            best_return = total_return
            best_threshold = t
            
            # Create detailed backtest df for the best one
            best_backtest = pd.DataFrame(index=test_dates)
            best_backtest['Signal'] = signals
            best_backtest['Market_Return'] = market_returns
            best_backtest['Strategy_Return'] = strategy_returns
            best_backtest['Cumulative_Market'] = (1 + best_backtest['Market_Return']).cumprod()
            best_backtest['Cumulative_Strategy'] = (1 + best_backtest['Strategy_Return']).cumprod()

    print(f"Optimization complete. Best Threshold: {best_threshold:.2f}, Return: {best_return:.2%}")
    return best_threshold, best_backtest

def _generate_signals(subset_df):
    """Helper to generate individual signal components."""
    # 1. Model Signal: Buy (+1), Sell (-1), Neutral (0)
    s1 = np.where(subset_df['Model_Pred'] == 1, 1, np.where(subset_df['Model_Pred'] == 2, -1, 0))
    
    # 2. Volume Signal: Buy (+1), Sell (-1)
    s2 = subset_df['Vol_Buy_Signal'] - subset_df['Vol_Sell_Signal']
    
    # 3. Smart Money: Bullish (+1), Bearish (-1)
    s3 = np.where(subset_df['Smart_Money_Signal'] > 0, 1, np.where(subset_df['Smart_Money_Signal'] < 0, -1, 0))
    
    # 4. Golden Zone: Support (+1)
    s4 = subset_df['Near_Golden_Zone']
    
    # 5. Big Deal: Activity (+1)
    s5 = np.sign(subset_df['Close'].pct_change()) * subset_df['Big_Deal_Activity']
    s5 = s5.fillna(0).astype(int)
    
    # 6. Sentiment: Positive (+1), Negative (-1)
    s6 = np.where(subset_df['News_Sentiment'] > 0.2, 1, np.where(subset_df['News_Sentiment'] < -0.2, -1, 0))
    
    return s1, s2, s3, s4, s5, s6

def optimize_strategy(model, X_test, df_prices):
    """
    Analyzes past data to find the optimal weights for each indicator
    to maximize predictive accuracy for THIS specific stock.
    """
    print("Optimizing strategy weights...")
    
    # Re-calculate Future Return if missing (it was dropped in add_features)
    # We do this on a copy of df_prices to ensure we have the lookahead data for the test set indices
    df_eval = df_prices.copy()
    if 'Future_Return_5d' not in df_eval.columns:
        df_eval['Future_Close_5d'] = df_eval['Close'].shift(-5)
        df_eval['Future_Return_5d'] = (df_eval['Future_Close_5d'] - df_eval['Close']) / df_eval['Close']
    
    # Prepare data
    subset_df = df_eval.loc[X_test.index].copy()
    subset_df['Model_Pred'] = model.predict(X_test)
    
    # Get signals
    s1, s2, s3, s4, s5, s6 = _generate_signals(subset_df)
    
    # Target Direction (5-day return)
    target_dir = np.sign(subset_df['Future_Return_5d'])
    
    # Calculate Accuracy for each component
    # We only care when the signal is NOT zero (active signal)
    weights = {}
    components = {'Model': s1, 'Volume': s2, 'SmartMoney': s3, 'Fib': s4, 'BigDeal': s5, 'Sentiment': s6}
    
    for name, signal in components.items():
        # Filter for days where this component had a signal
        mask = signal != 0
        if mask.sum() == 0:
            weights[name] = 0.5 # Default if no signals
            continue
            
        # Check if signal matched target direction
        matches = (signal[mask] == target_dir[mask])
        accuracy = matches.mean()
        
        # Weight Logic: 
        # 50% accuracy = 0 weight (random)
        # 100% accuracy = 1.0 weight
        # <50% accuracy = 0 weight (or negative if we want to inverse, but let's just ignore bad indicators)
        weight = max(0, (accuracy - 0.5) * 2)
        weights[name] = round(weight, 2)
        
        print(f"Indicator {name}: Accuracy={accuracy:.2%}, Weight={weight:.2f}")
        
    return weights

def run_backtest(model, X_test, df_prices, start_date=None, end_date=None, weights=None, threshold=2):
    """
    Simulates a trading strategy on the test set using Bidirectional Confluence Logic.
    Returns a DataFrame of TRADES (not daily signals).
    """
    print(f"Running backtest (Threshold={threshold})...")
    
    # Default weights
    if weights is None:
        weights = {'Model': 1, 'Volume': 1, 'SmartMoney': 1, 'Fib': 1, 'BigDeal': 1, 'Sentiment': 1}
    
    # Use the FULL dataset (df_prices) for backtesting, not just X_test
    # This allows backtesting over the entire history available
    df_backtest = df_prices.copy()
    
    # Filter by date range if provided
    if start_date and end_date:
        mask = (df_backtest.index >= start_date) & (df_backtest.index <= end_date)
        subset_df = df_backtest[mask].copy()
    else:
        subset_df = df_backtest.copy()
        
    if subset_df.empty:
        print("No data for selected backtest range.")
        return pd.DataFrame()

    # Get Model Predictions for the ENTIRE subset
    # Note: We need to ensure the features match what the model expects
    # The model was trained on specific columns. We need to select those.
    try:
        # Extract features used by model
        model_features = model.feature_names_in_
        X_subset = subset_df[model_features]
        preds = model.predict(X_subset)
        subset_df['Model_Pred'] = preds
    except Exception as e:
        print(f"Error predicting on backtest subset: {e}")
        # Fallback: Try to use X_test intersection if full prediction fails
        print("Falling back to X_test intersection...")
        if start_date and end_date:
            mask = (X_test.index >= start_date) & (X_test.index <= end_date)
            X_test_subset = X_test[mask]
        else:
            X_test_subset = X_test
        
        if X_test_subset.empty:
            return pd.DataFrame()
            
        subset_df = df_prices.loc[X_test_subset.index].copy()
        subset_df['Model_Pred'] = model.predict(X_test_subset)
    
    # --- Calculate Bidirectional Confluence Score ---
    s1, s2, s3, s4, s5, s6 = _generate_signals(subset_df)
    
    # Apply Weights
    subset_df['Confluence_Score'] = (
        s1 * weights.get('Model', 1) + 
        s2 * weights.get('Volume', 1) + 
        s3 * weights.get('SmartMoney', 1) + 
        s4 * weights.get('Fib', 1) + 
        s5 * weights.get('BigDeal', 1) + 
        s6 * weights.get('Sentiment', 1)
    )
    
    print(f"Confluence Score Stats: Min={subset_df['Confluence_Score'].min()}, Max={subset_df['Confluence_Score'].max()}, Mean={subset_df['Confluence_Score'].mean():.2f}")
    
    # Calculate ATR for Stop Loss
    if 'volatility_atr' not in subset_df.columns:
        subset_df['volatility_atr'] = ta.volatility.average_true_range(subset_df['High'], subset_df['Low'], subset_df['Close'])
    
    # --- Event-Driven Trade Simulation ---
    trades = []
    active_trade = None
    
    for date, row in subset_df.iterrows():
        score = row['Confluence_Score']
        price = row['Close']
        atr = row['volatility_atr']
        
        # 1. Check Exit Logic (if in trade)
        if active_trade:
            exit_price = None
            reason = None
            
            # A. Stop Loss Check
            if active_trade['Type'] == 'Buy':
                if row['Low'] <= active_trade['SL']:
                    exit_price = active_trade['SL']
                    reason = "Stop Loss Hit"
            else: # Sell
                if row['High'] >= active_trade['SL']:
                    exit_price = active_trade['SL']
                    reason = "Stop Loss Hit"
            
            # B. Signal Exit Check (if SL not hit)
            if not exit_price:
                if active_trade['Type'] == 'Buy' and score <= 0: # Exit Long if score turns Neutral/Bearish
                    exit_price = price
                    reason = "Signal Reversal"
                elif active_trade['Type'] == 'Sell' and score >= 0: # Exit Short if score turns Neutral/Bullish
                    exit_price = price
                    reason = "Signal Reversal"
            
            # Execute Exit
            if exit_price:
                pnl = (exit_price - active_trade['Entry_Price']) / active_trade['Entry_Price']
                if active_trade['Type'] == 'Sell':
                    pnl = -pnl
                
                active_trade['Exit_Date'] = date
                active_trade['Exit_Price'] = exit_price
                active_trade['Profit_Pct'] = pnl
                active_trade['Exit_Reason'] = reason
                active_trade['Outcome'] = "Win" if pnl > 0 else "Loss"
                
                trades.append(active_trade)
                active_trade = None
                continue # Don't enter on same bar
        
        # 2. Check Entry Logic (if no trade)
        if not active_trade:
            # Buy Entry: Score >= Threshold
            if score >= threshold:
                sl_price = price - 1.5 * atr
                active_trade = {
                    'Entry_Date': date,
                    'Type': 'Buy',
                    'Entry_Price': price,
                    'SL': sl_price,
                    'Confluence_Score': score,
                    'Confidence': f"{abs(score)/6:.0%}",
                    'Lagging_Indicators': [], # To be filled
                    'Indicators': {
                        'Model': s1[subset_df.index.get_loc(date)],
                        'Volume': s2[subset_df.index.get_loc(date)],
                        'SmartMoney': s3[subset_df.index.get_loc(date)],
                        'Fib': s4[subset_df.index.get_loc(date)],
                        'BigDeal': s5[subset_df.index.get_loc(date)],
                        'Sentiment': s6[subset_df.index.get_loc(date)]
                    }
                }
                # Identify Lagging (Non-confirming) Indicators
                for k, v in active_trade['Indicators'].items():
                    if v <= 0: # If indicator is Neutral or Bearish during Buy
                        active_trade['Lagging_Indicators'].append(k)
                        
            # Sell Entry: Score <= -Threshold
            elif score <= -threshold:
                sl_price = price + 1.5 * atr
                active_trade = {
                    'Entry_Date': date,
                    'Type': 'Sell',
                    'Entry_Price': price,
                    'SL': sl_price,
                    'Confluence_Score': score,
                    'Confidence': f"{abs(score)/6:.0%}",
                    'Lagging_Indicators': [],
                    'Indicators': {
                        'Model': s1[subset_df.index.get_loc(date)],
                        'Volume': s2[subset_df.index.get_loc(date)],
                        'SmartMoney': s3[subset_df.index.get_loc(date)],
                        'Fib': s4[subset_df.index.get_loc(date)],
                        'BigDeal': s5[subset_df.index.get_loc(date)],
                        'Sentiment': s6[subset_df.index.get_loc(date)]
                    }
                }
                # Identify Lagging
                for k, v in active_trade['Indicators'].items():
                    if v >= 0: # If indicator is Neutral or Bullish during Sell
                        active_trade['Lagging_Indicators'].append(k)

    if not trades:
        return pd.DataFrame()
        
    trade_df = pd.DataFrame(trades)
    # Format Lagging Indicators list to string
    trade_df['Lagging_Indicators'] = trade_df['Lagging_Indicators'].apply(lambda x: ", ".join(x) if x else "None")
    
    return trade_df

def manage_active_trades(action, ticker=None, entry_date=None, entry_price=None, trade_type=None, target=None, sl=None):
    """
    Manages a simple CSV log of active trades.
    action: 'read', 'open', 'close'
    """
    file_path = "data/active_trades.csv"
    
    if not os.path.exists(file_path):
        df = pd.DataFrame(columns=["Ticker", "Entry_Date", "Entry_Price", "Type", "Target", "Stop_Loss", "Status"])
        df.to_csv(file_path, index=False)
        
    df = pd.read_csv(file_path)
    
    if action == 'read':
        # Return active trade for ticker if exists
        if ticker:
            active = df[(df['Ticker'] == ticker) & (df['Status'] == 'Open')]
            if not active.empty:
                return active.iloc[0].to_dict()
        return None
        
    elif action == 'open':
        # Check if already open
        if not df[(df['Ticker'] == ticker) & (df['Status'] == 'Open')].empty:
            print("Trade already open.")
            return False
            
        new_trade = {
            "Ticker": ticker,
            "Entry_Date": entry_date,
            "Entry_Price": entry_price,
            "Type": trade_type,
            "Target": target,
            "Stop_Loss": sl,
            "Status": "Open"
        }
        df = pd.concat([df, pd.DataFrame([new_trade])], ignore_index=True)
        df.to_csv(file_path, index=False)
        return True
        
    elif action == 'close':
        # Mark as closed
        mask = (df['Ticker'] == ticker) & (df['Status'] == 'Open')
        df.loc[mask, 'Status'] = 'Closed'
        df.to_csv(file_path, index=False)
        return True

def main():
    ticker = "AAPL" # Example
    
    # 1. Data Collection
    df, stock = fetch_data(ticker)
    
    # 2. Fetch Historical Sentiment (Alpha Vantage)
    sentiment_series = fetch_alpha_vantage_sentiment(ticker, ALPHA_VANTAGE_API_KEY)
    
    # 2.5 Fetch Fundamental Data (Earnings)
    earnings_df = fetch_fundamental_data(stock)
    
    # 3. Feature Engineering
    df = add_features(df, sentiment_series, earnings_df)
    
    # 4. Sentiment Analysis (For Inference Context)
    # Note: We are not training on historical sentiment because we don't have that data easily.
    # We fetch current sentiment to display it.
    current_sentiment = get_current_sentiment(stock)
    
    # 5. Perplexity Trend Analysis
    perplexity_trends = fetch_perplexity_trends(ticker)
    
    # Save processed data
    df.to_parquet("data/processed_data.parquet")
    print("Processed data saved to data/processed_data.parquet")
    
    # 6. Training
    model, X_test, feature_names = train_model(df)
    
    # 7. Explanation
    if model is not None:
        explain_model(model, X_test, feature_names)
    else:
        print("Skipping model explanation due to training failure.")
    
    print(f"\n--- Current Context for {ticker} ---")
    print(f"Current News Sentiment Score: {current_sentiment:.4f} (-1 to 1)")
    if current_sentiment > 0.2:
        print("Sentiment is POSITIVE.")
    elif current_sentiment < -0.2:
        print("Sentiment is NEGATIVE.")
    else:
        print("Sentiment is NEUTRAL.")
        
    if perplexity_trends:
        print("\n--- Perplexity AI Insights ---")
        print(perplexity_trends)

if __name__ == "__main__":
    main()
