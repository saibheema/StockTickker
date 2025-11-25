import pandas as pd
import os
import yfinance as yf
from datetime import datetime
from src.config import PREDICTION_LOG_FILE

def log_prediction(ticker, prediction_date, predicted_class, confidence, target_date):
    """Logs a new prediction to the CSV file."""
    print(f"Logging prediction for {ticker} on {prediction_date}...")
    
    # Create file if it doesn't exist
    if not os.path.exists(PREDICTION_LOG_FILE):
        # Ensure directory exists
        os.makedirs(os.path.dirname(PREDICTION_LOG_FILE), exist_ok=True)
        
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
    if not hist.empty:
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
            if pd.Timestamp(pred_date) not in hist.index or pd.Timestamp(target_date) not in hist.index:
                # Maybe dates are slightly off due to weekends/holidays
                # Skip for now if exact match not found
                continue
                
            price_t = hist.loc[pd.Timestamp(pred_date)]["Close"]
            price_t_plus_5 = hist.loc[pd.Timestamp(target_date)]["Close"]
            
            # Calculate Actual Return
            actual_return = (price_t_plus_5 - price_t) / price_t
            
            # Determine Actual Class (Using same logic as training)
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

def manage_active_trades(action, ticker=None, entry_date=None, entry_price=None, trade_type=None, target=None, sl=None):
    """
    Manages a simple CSV log of active trades.
    action: 'read', 'open', 'close'
    """
    file_path = "data/active_trades.csv"
    
    if not os.path.exists(file_path):
        # Ensure directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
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
