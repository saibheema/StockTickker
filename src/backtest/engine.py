import pandas as pd
import numpy as np
import ta
import os

def _generate_signals(subset_df, switches=None):
    """Helper to generate individual signal components."""
    
    # Default switches (all enabled) if not provided
    if switches is None:
        switches = {
            "use_fib": True,
            "use_fundamental": True,
            "use_patterns": True, # Maps to Trend/TA
            "use_derivatives": True, # Maps to SmartMoney/BigDeal
            "use_tech": True # Maps to Model/Volume/Sentiment (Core)
        }

    # 1. Model Signal: Buy (+1), Sell (-1), Neutral (0)
    if switches.get("use_tech", True):
        s1 = np.where(subset_df['Model_Pred'] == 1, 1, np.where(subset_df['Model_Pred'] == 2, -1, 0))
    else:
        s1 = np.zeros(len(subset_df), dtype=int)
    
    # 2. Volume Signal: Buy (+1), Sell (-1)
    if switches.get("use_tech", True):
        s2 = (subset_df['Vol_Buy_Signal'] - subset_df['Vol_Sell_Signal']).values
    else:
        s2 = np.zeros(len(subset_df), dtype=int)
    
    # 3. Smart Money: Bullish (+1), Bearish (-1)
    if switches.get("use_derivatives", True):
        s3 = np.where(subset_df['Smart_Money_Signal'] > 0, 1, np.where(subset_df['Smart_Money_Signal'] < 0, -1, 0))
    else:
        s3 = np.zeros(len(subset_df), dtype=int)
    
    # 4. Golden Zone: Support (+1)
    if switches.get("use_fib", True):
        s4 = subset_df['Near_Golden_Zone'].values
    else:
        s4 = np.zeros(len(subset_df), dtype=int)
    
    # 5. Big Deal: High Volume (Z>2) + Price Move
    if switches.get("use_derivatives", True):
        big_deal_dir = np.sign(subset_df['Close'].pct_change(fill_method=None)) * subset_df['Big_Deal_Activity']
        s5 = big_deal_dir.fillna(0).astype(int).values
    else:
        s5 = np.zeros(len(subset_df), dtype=int)
    
    # 6. Sentiment: Positive (+1), Negative (-1)
    if switches.get("use_fundamental", True):
        s6 = np.where(subset_df['News_Sentiment'] > 0.2, 1, np.where(subset_df['News_Sentiment'] < -0.2, -1, 0))
    else:
        s6 = np.zeros(len(subset_df), dtype=int)
    
    # 7. Technical Trend (TA): Bullish (+1), Bearish (-1)
    if switches.get("use_patterns", True):
        if 'trend_macd_diff' in subset_df.columns:
            s7 = np.where(subset_df['trend_macd_diff'] > 0, 1, -1)
        else:
            s7 = np.zeros(len(subset_df), dtype=int)
    else:
        s7 = np.zeros(len(subset_df), dtype=int)

    # 8. Fundamentals: Positive Surprise (+1), Negative (-1)
    if switches.get("use_fundamental", True):
        if 'Last_Earnings_Surprise' in subset_df.columns:
            s8 = np.where(subset_df['Last_Earnings_Surprise'] > 0, 1, np.where(subset_df['Last_Earnings_Surprise'] < 0, -1, 0))
        else:
            s8 = np.zeros(len(subset_df), dtype=int)
    else:
        s8 = np.zeros(len(subset_df), dtype=int)
    
    return s1, s2, s3, s4, s5, s6, s7, s8

def optimize_strategy(model, X_test, df_prices, switches=None):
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
    s1, s2, s3, s4, s5, s6, s7, s8 = _generate_signals(subset_df, switches)
    
    # Target Direction (5-day return)
    target_dir = np.sign(subset_df['Future_Return_5d'])
    
    # Calculate Accuracy for each component
    # We only care when the signal is NOT zero (active signal)
    weights = {}
    
    components = {
        'Model': s1, 
        'Volume': s2, 
        'SmartMoney': s3, 
        'Fib': s4, 
        'BigDeal': s5,
        'Sentiment': s6,
        'Trend': s7,
        'Fundamental': s8
    }
    
    print(f"Target Direction Distribution: {pd.Series(target_dir).value_counts(normalize=True).to_dict()}")
    
    for name, signal in components.items():
        # Filter for days where this component had a signal
        mask = signal != 0
        if mask.sum() == 0:
            weights[name] = 0.0 # Zero weight if no signals or disabled
            # print(f"Indicator {name}: No signals found or disabled. Weight=0.0")
            continue
            
        # Check if signal matched target direction
        # We compare signs: +1 signal should match +1 target (return > 0)
        matches = (signal[mask] == target_dir[mask])
        accuracy = matches.mean()
        
        # Weight Logic: 
        # We use a softer curve to avoid zeroing out indicators that are slightly above random
        # Baseline is 0.5 (random). We want to reward > 0.5.
        # Formula: Weight = (Accuracy - 0.45) * 2
        # Acc 0.50 -> Weight 0.10
        # Acc 0.55 -> Weight 0.20
        # Acc 0.60 -> Weight 0.30
        # Acc 0.95 -> Weight 1.00
        weight = max(0.05, (accuracy - 0.45) * 2)
        weights[name] = round(weight, 2)
        
        print(f"Indicator {name}: Accuracy={accuracy:.2%}, Weight={weight:.2f}")

    # EXPERIMENTAL: Force Model Weight to 0
    print(">>> EXPERIMENTAL: Setting Model Weight to 0 to test performance without it.")
    weights['Model'] = 0.0
        
    # --- Optimize Threshold for >70% Win Rate ---
    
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
    s1, s2, s3, s4, s5, s6, s7, s8 = _generate_signals(subset_df, switches)
    
    # Apply Weights
    subset_df['Confluence_Score'] = (
        s1 * weights.get('Model', 1) + 
        s2 * weights.get('Volume', 1) + 
        s3 * weights.get('SmartMoney', 1) + 
        s4 * weights.get('Fib', 1) + 
        s5 * weights.get('BigDeal', 1) + 
        s6 * weights.get('Sentiment', 1) +
        s7 * weights.get('Trend', 1) +
        s8 * weights.get('Fundamental', 1)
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
                    'Confidence': f"{abs(score)/8:.0%}",
                    'Lagging_Indicators': [], # To be filled
                    'Indicators': {
                        'Model': s1[subset_df.index.get_loc(date)],
                        'Volume': s2[subset_df.index.get_loc(date)],
                        'SmartMoney': s3[subset_df.index.get_loc(date)],
                        'Fib': s4[subset_df.index.get_loc(date)],
                        'BigDeal': s5[subset_df.index.get_loc(date)],
                        'Sentiment': s6[subset_df.index.get_loc(date)],
                        'Trend': s7[subset_df.index.get_loc(date)],
                        'Fundamental': s8[subset_df.index.get_loc(date)]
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
                    'Confidence': f"{abs(score)/8:.0%}",
                    'Lagging_Indicators': [],
                    'Indicators': {
                        'Model': s1[subset_df.index.get_loc(date)],
                        'Volume': s2[subset_df.index.get_loc(date)],
                        'SmartMoney': s3[subset_df.index.get_loc(date)],
                        'Fib': s4[subset_df.index.get_loc(date)],
                        'BigDeal': s5[subset_df.index.get_loc(date)],
                        'Sentiment': s6[subset_df.index.get_loc(date)],
                        'Trend': s7[subset_df.index.get_loc(date)],
                        'Fundamental': s8[subset_df.index.get_loc(date)]
                    }
                }
                # Identify Lagging
                for k, v in active_trade['Indicators'].items():
                    if v >= 0: # If indicator is Neutral or Bullish during Sell
                        active_trade['Lagging_Indicators'].append(k)

    # 3. Handle Open Trade at End of Period
    if active_trade:
        # Mark as Open
        current_price = subset_df['Close'].iloc[-1]
        pnl = (current_price - active_trade['Entry_Price']) / active_trade['Entry_Price']
        if active_trade['Type'] == 'Sell':
            pnl = -pnl
            
        active_trade['Exit_Date'] = "Open"
        active_trade['Exit_Price'] = current_price
        active_trade['Profit_Pct'] = pnl
        active_trade['Exit_Reason'] = "Active"
        active_trade['Outcome'] = "Open"
        trades.append(active_trade)

    if not trades:
        return pd.DataFrame()
        
    trade_df = pd.DataFrame(trades)
    # Format Lagging Indicators list to string
    trade_df['Lagging_Indicators'] = trade_df['Lagging_Indicators'].apply(lambda x: ", ".join(x) if x else "None")
    
    return trade_df

def run_backtest(model, X_test, df_prices, start_date=None, end_date=None, weights=None, threshold=2, switches=None):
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
    s1, s2, s3, s4, s5, s6, s7, s8 = _generate_signals(subset_df, switches)
    
    # Apply Weights
    subset_df['Confluence_Score'] = (
        s1 * weights.get('Model', 1) + 
        s2 * weights.get('Volume', 1) + 
        s3 * weights.get('SmartMoney', 1) + 
        s4 * weights.get('Fib', 1) + 
        s5 * weights.get('BigDeal', 1) + 
        s6 * weights.get('Sentiment', 1) +
        s7 * weights.get('Trend', 1) +
        s8 * weights.get('Fundamental', 1)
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
                    'Confidence': f"{abs(score)/8:.0%}",
                    'Lagging_Indicators': [], # To be filled
                    'Indicators': {
                        'Model': s1[subset_df.index.get_loc(date)],
                        'Volume': s2[subset_df.index.get_loc(date)],
                        'SmartMoney': s3[subset_df.index.get_loc(date)],
                        'Fib': s4[subset_df.index.get_loc(date)],
                        'BigDeal': s5[subset_df.index.get_loc(date)],
                        'Sentiment': s6[subset_df.index.get_loc(date)],
                        'Trend': s7[subset_df.index.get_loc(date)],
                        'Fundamental': s8[subset_df.index.get_loc(date)]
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
                    'Confidence': f"{abs(score)/8:.0%}",
                    'Lagging_Indicators': [],
                    'Indicators': {
                        'Model': s1[subset_df.index.get_loc(date)],
                        'Volume': s2[subset_df.index.get_loc(date)],
                        'SmartMoney': s3[subset_df.index.get_loc(date)],
                        'Fib': s4[subset_df.index.get_loc(date)],
                        'BigDeal': s5[subset_df.index.get_loc(date)],
                        'Sentiment': s6[subset_df.index.get_loc(date)],
                        'Trend': s7[subset_df.index.get_loc(date)],
                        'Fundamental': s8[subset_df.index.get_loc(date)]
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
