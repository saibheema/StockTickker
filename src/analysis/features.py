import pandas as pd
import numpy as np
import ta
import warnings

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
        
        # Feature: Price Change Since Last Earnings
        # Identify the last earnings date index
        # This is complex to vectorize efficiently in pandas without a loop or complex groupby
        # Simplified approach: Days count
        # Create a group ID that increments every earnings date
        df['Earnings_Period_ID'] = df['Is_Earnings_Date'].cumsum()
        
    else:
        df['Last_Earnings_Surprise'] = 0.0
        df['Is_Earnings_Date'] = 0

    # --- Hedge Fund / Macro Features ---
    # VIX Analysis (Fear Gauge)
    if 'VIX_Close' in df.columns:
        df['VIX_SMA_5'] = df['VIX_Close'].rolling(window=5).mean()
        df['VIX_Change'] = df['VIX_Close'].pct_change(fill_method=None)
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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = ta.add_all_ta_features(
            df, open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True
        )
    
    print(f"Data shape after TA: {df.shape}")
    
    # --- Volume Analysis Features ---
    # Calculate features in temporary variables to avoid fragmentation
    vol_sma_5 = df['Volume'].rolling(window=5).mean()
    vol_sma_20 = df['Volume'].rolling(window=20).mean()
    vol_ratio = vol_sma_5 / vol_sma_20
    vol_shock = (df['Volume'] > 2 * vol_sma_20).astype(int)
    
    # NEW: User Requested Volume Logic
    # Relaxed: Volume > 1.2x 20-day avg (Significant but not extreme)
    # Buy: Volume Spike + Price Increase
    # Sell: Volume Spike + Price Decrease
    vol_buy_signal = ((df['Volume'] > 1.2 * vol_sma_20) & (df['Close'] > df['Open'])).astype(int)
    vol_sell_signal = ((df['Volume'] > 1.2 * vol_sma_20) & (df['Close'] < df['Open'])).astype(int)
    
    # NEW: OI / Smart Money Proxy Features
    # We use Volume + Price Action to simulate OI signals (since real daily OI is hard to get free)
    # 1 = Long Buildup (Bullish), 2 = Short Covering (Weak Bullish)
    # -1 = Short Buildup (Bearish), -2 = Long Unwinding (Weak Bearish)
    conditions = [
        (df['Close'] > df['Close'].shift(1)) & (df['Volume'] > vol_sma_20), # Long Buildup
        (df['Close'] > df['Close'].shift(1)) & (df['Volume'] <= vol_sma_20), # Short Covering
        (df['Close'] < df['Close'].shift(1)) & (df['Volume'] > vol_sma_20), # Short Buildup
        (df['Close'] < df['Close'].shift(1)) & (df['Volume'] <= vol_sma_20)  # Long Unwinding
    ]
    choices = [1, 0.5, -1, -0.5] # Scaled for model input
    smart_money_signal = np.select(conditions, choices, default=0)

    # NEW: Fibonacci Signal (Multi-Timeframe)
    # Buy near 61.8% Retracement (Golden Zone) on ANY timeframe (3M, 1M, 1W)
    # We define "near" as within 1% of the price
    near_golden_zone = (
        (np.abs(df['Dist_Fib_3M_618']) < 0.01) | 
        (np.abs(df['Dist_Fib_1M_618']) < 0.01) | 
        (np.abs(df['Dist_Fib_1W_618']) < 0.01)
    ).astype(int)

    # NEW: Volume Z-Score (Standardized Volume)
    vol_std_20 = df['Volume'].rolling(window=20).std()
    vol_z = (df['Volume'] - vol_sma_20) / vol_std_20
    
    # NEW: Big Deal Signal
    # High Volume (Z > 2) AND Significant Price Action (>1% move)
    # This suggests institutional activity driving price
    big_deal_activity = ((vol_z > 2) & (np.abs(df['Close'].pct_change(fill_method=None)) > 0.01)).astype(int)
    
    # --- Lag Features (Previous days' returns) ---
    return_1d = df['Close'].pct_change(1, fill_method=None)
    return_5d = df['Close'].pct_change(5, fill_method=None)
    
    # Combine all new features
    new_features = pd.DataFrame({
        'Volume_SMA_5': vol_sma_5,
        'Volume_SMA_20': vol_sma_20,
        'Volume_Ratio_5_20': vol_ratio,
        'Volume_Shock': vol_shock,
        'Vol_Buy_Signal': vol_buy_signal,
        'Vol_Sell_Signal': vol_sell_signal,
        'Smart_Money_Signal': smart_money_signal,
        'Near_Golden_Zone': near_golden_zone,
        'Volume_Std_20': vol_std_20,
        'Volume_Z': vol_z,
        'Big_Deal_Activity': big_deal_activity,
        'Return_1d': return_1d,
        'Return_5d': return_5d
    }, index=df.index)
    
    df = pd.concat([df, new_features], axis=1)
    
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
