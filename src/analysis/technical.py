import pandas as pd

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
