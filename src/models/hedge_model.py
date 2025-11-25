import pandas as pd
import numpy as np
import os
from src.analysis.patterns import identify_patterns
from src.analysis.technical import analyze_oi_price_action

class HedgeVariationModel:
    """
    Implements the 'Hedge Variation Model' based on:
    1. Volume Analysis (2x spike rule)
    2. Derivatives Analysis (OI/Price Action)
    3. Option Chain Flow (Log-based)
    4. Big Deals (Institutional Volume)
    5. News Sentiment
    6. Fibonacci Retracements
    7. Technical Patterns
    """
    
    def __init__(self):
        self.name = "Hedge Variation Model"
        
    def analyze(self, df, sentiment_score=0, option_log_path=None):
        """
        Analyzes the latest data point in the dataframe and returns a signal.
        Returns:
            dict: {
                'Signal': 'Buy'/'Sell'/'Neutral',
                'Score': float (-1 to 1),
                'Reasons': list of strings
            }
        """
        if df.empty:
            return {'Signal': 'Neutral', 'Score': 0, 'Reasons': ["No Data"]}
            
        latest = df.iloc[-1]
        reasons = []
        score = 0
        
        # --- Parameter 1: Volume Analysis ---
        # "changes in volume and 2x within 5days of average"
        # We check if current volume is > 2x the 5-day average
        vol_5d_avg = df['Volume'].rolling(5).mean().iloc[-1]
        vol_spike = latest['Volume'] > (2.0 * vol_5d_avg)
        
        price_change = latest['Close'] - df['Close'].iloc[-2]
        
        if vol_spike:
            if price_change > 0:
                score += 2 # Strong Buy Signal
                reasons.append("Volume Spike (2x 5d-Avg) + Price Up")
            elif price_change < 0:
                score -= 2 # Strong Sell Signal
                reasons.append("Volume Spike (2x 5d-Avg) + Price Down")
                
        # --- Parameter 2: Derivatives Analysis ---
        # Using existing OI/Price Action logic
        # We simulate this using the helper from technical.py
        oi_analysis = analyze_oi_price_action(df, None) # Futures DF is None for now
        if "Bullish" in oi_analysis['sentiment']:
            score += 1
            reasons.append(f"Derivatives: {oi_analysis['signal']}")
        elif "Bearish" in oi_analysis['sentiment']:
            score -= 1
            reasons.append(f"Derivatives: {oi_analysis['signal']}")
            
        # --- Parameter 3: Option Chain Flow (Log Analysis) ---
        # "Log option chain changes every 3 mins... observe changes"
        # This requires the external logger to be running.
        if option_log_path and os.path.exists(option_log_path):
            try:
                flow_score, flow_reason = self._analyze_option_flow(option_log_path)
                score += flow_score
                if flow_reason:
                    reasons.append(flow_reason)
            except Exception as e:
                print(f"Error analyzing option flow: {e}")
        else:
            # Fallback: Use current snapshot metrics if available in DF
            # (Assuming these columns might be added by the app)
            if 'PCR_Vol' in df.columns:
                pcr = latest['PCR_Vol']
                if pcr > 1.5: # Bearish Sentiment
                    score -= 0.5
                    reasons.append("High PCR (Bearish)")
                elif pcr < 0.6: # Bullish Sentiment
                    score += 0.5
                    reasons.append("Low PCR (Bullish)")

        # --- Parameter 4: Big Deals ---
        # "Looked in conjunction with volume"
        # We use the 'Big_Deal_Activity' column if it exists (Z-Score > 2)
        if 'Big_Deal_Activity' in df.columns:
            if latest['Big_Deal_Activity'] > 0:
                # Confirm direction with price
                if price_change > 0:
                    score += 1.5
                    reasons.append("Big Deal (Inst. Vol) + Price Up")
                else:
                    score -= 1.5
                    reasons.append("Big Deal (Inst. Vol) + Price Down")
                    
        # --- Parameter 5: News Sentiment ---
        if sentiment_score > 0.2:
            score += 1
            reasons.append("Positive News Sentiment")
        elif sentiment_score < -0.2:
            score -= 1
            reasons.append("Negative News Sentiment")
            
        # --- Parameter 6: Fibonacci Retracements ---
        # Check if near key levels (0.618, 0.5, 0.382)
        # Assuming 'Dist_Fib_618' etc are in DF (calculated in features.py)
        # If not, we do a quick check
        if 'Fib_618' in df.columns:
            fib_618 = latest['Fib_618']
            close = latest['Close']
            # Within 1% of Golden Ratio
            if abs(close - fib_618) / close < 0.01:
                score += 1 # Support level
                reasons.append("Near Golden Pocket (0.618 Fib)")
                
        # --- Parameter 7: Technical Patterns ---
        patterns = identify_patterns(df)
        if patterns['Double_Bottom']:
            score += 2
            reasons.append("Pattern: Double Bottom")
        if patterns['Double_Top']:
            score -= 2
            reasons.append("Pattern: Double Top")
        if patterns['Head_Shoulders']:
            score -= 2
            reasons.append("Pattern: Head & Shoulders")
        if patterns['Inv_Head_Shoulders']:
            score += 2
            reasons.append("Pattern: Inv. Head & Shoulders")
        if patterns['Falling_Wedge']:
            score += 1.5
            reasons.append("Pattern: Falling Wedge (Bullish)")
        if patterns['Rising_Wedge']:
            score -= 1.5
            reasons.append("Pattern: Rising Wedge (Bearish)")
            
        # --- Final Decision ---
        if score >= 2:
            signal = "Buy"
        elif score <= -2:
            signal = "Sell"
        else:
            signal = "Neutral"
            
        return {
            'Signal': signal,
            'Score': score,
            'Reasons': reasons
        }

    def _analyze_option_flow(self, log_path):
        """
        Reads the option log CSV and looks for rapid changes in Volume/OI.
        """
        # Placeholder logic - requires the logger to define the schema
        # Assuming CSV has: Timestamp, Type (Call/Put), Strike, Volume, Price
        return 0, None
