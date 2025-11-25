import yfinance as yf
import pandas as pd
import numpy as np
import ta
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score
import xgboost as xgb

class MarketAnalyzer:
    def __init__(self, ticker):
        self.ticker = ticker
        self.data = {} # Stores '1d', '1h', '5m' dataframes
        self.scores = {} # Stores component scores
        self.models = {} # Stores trained models
        
    def fetch_data(self):
        """
        Fetches multi-timeframe data:
        - Daily (5y): For long-term trend and fundamentals.
        - Hourly (730d): For swing structure and volume profiles.
        - 5-Min (60d): For precise entry/exit and institutional flow analysis.
        """
        print(f"Fetching multi-timeframe data for {self.ticker}...")
        stock = yf.Ticker(self.ticker)
        
        # 1. Daily Data
        self.data['1d'] = stock.history(period="5y", interval="1d")
        
        # 2. Hourly Data (Max 730 days)
        self.data['1h'] = stock.history(period="2y", interval="1h")
        
        # 3. 5-Minute Data (Max 60 days)
        self.data['5m'] = stock.history(period="60d", interval="5m")
        
        # Clean timezones
        for tf in self.data:
            if not self.data[tf].empty:
                self.data[tf].index = self.data[tf].index.tz_localize(None)
                
        print(f"Loaded: 1d({len(self.data['1d'])}), 1h({len(self.data['1h'])}), 5m({len(self.data['5m'])})")

    def _calculate_smart_money_flow(self, df, row_index=-1):
        """
        Calculates a 'Smart Money' score based on Volume, Price, and Volatility.
        Uses MFI, VWAP, and Force Index.
        """
        if df.empty: return 0
        
        # Calculate indicators if not present
        if 'MFI' not in df.columns:
            df['MFI'] = ta.volume.money_flow_index(df['High'], df['Low'], df['Close'], df['Volume'], window=14)
        if 'VWAP' not in df.columns:
            df['VWAP'] = ta.volume.volume_weighted_average_price(df['High'], df['Low'], df['Close'], df['Volume'], window=14)
        if 'Force_Index' not in df.columns:
            df['Force_Index'] = ta.volume.force_index(df['Close'], df['Volume'], window=13)
        
        # Logic:
        # Price > VWAP + Rising MFI = Accumulation (Bullish)
        # Price < VWAP + Falling MFI = Distribution (Bearish)
        
        try:
            row = df.iloc[row_index]
            prev_row = df.iloc[row_index - 1]
        except IndexError:
            return 0
            
        score = 0
        
        # VWAP Check
        if row['Close'] > row.get('VWAP', row['Close']): 
            score += 2
        else:
            score -= 2
            
        # MFI Check (Smart money buying in dips?)
        if row['MFI'] < 20: score += 1 # Oversold
        if row['MFI'] > 80: score -= 1 # Overbought
        if row['MFI'] > prev_row['MFI']: score += 1 # Rising
        
        # Force Index
        if row['Force_Index'] > 0: score += 1
        else: score -= 1
        
        return score # Range approx -5 to +5

    def _calculate_fib_score(self, df, row_index=-1):
        """
        Calculates score based on proximity to key Fibonacci levels.
        """
        if df.empty: return 0
        
        # Rolling High/Low for dynamic Fibs (Quarterly / 3-Month lookback)
        lookback = 63
        # We need to calculate rolling metrics if not present, but for single row access
        # it's better to assume they are pre-calculated or calculate on the fly for the window ending at row_index
        
        # For efficiency in historical loop, let's pre-calculate rolling columns
        if 'Roll_Max_63' not in df.columns:
            df['Roll_Max_63'] = df['High'].rolling(lookback).max()
            df['Roll_Min_63'] = df['Low'].rolling(lookback).min()
            
        try:
            high = df['Roll_Max_63'].iloc[row_index]
            low = df['Roll_Min_63'].iloc[row_index]
            current = df['Close'].iloc[row_index]
        except IndexError:
            return 0
            
        diff = high - low
        
        if diff == 0: return 0
        
        levels = {
            0.0: "High",
            0.236: "Momentum",
            0.382: "Weak Retrace",
            0.5: "Equilibrium",
            0.618: "Golden Pocket",
            0.786: "Deep Retrace",
            1.0: "Low"
        }
        
        score = 0
        min_dist = float('inf')
        nearest_level = None
        
        for level, name in levels.items():
            price_level = high - (diff * level)
            dist_pct = abs(current - price_level) / current
            
            if dist_pct < min_dist:
                min_dist = dist_pct
                nearest_level = level
        
        # Scoring Logic
        # Near Golden Pocket (0.618) in uptrend context?
        if min_dist < 0.01: # Within 1%
            if nearest_level == 0.618: score = 3
            elif nearest_level == 0.5: score = 2
            elif nearest_level == 0.382: score = 1
            
        # Trend Context (Above 50% is generally bullish structure)
        if current > (high - (diff * 0.5)):
            score += 1
        else:
            score -= 1
            
        return score
        min_dist = float('inf')
        nearest_level = None
        
        for level, name in levels.items():
            price_level = high - (diff * level)
            dist_pct = abs(current - price_level) / current
            
            if dist_pct < min_dist:
                min_dist = dist_pct
                nearest_level = level
        
        # Scoring Logic
        # Near Golden Pocket (0.618) in uptrend context?
        if min_dist < 0.01: # Within 1%
            if nearest_level == 0.618: score = 3
            elif nearest_level == 0.5: score = 2
            elif nearest_level == 0.382: score = 1
            
        # Trend Context (Above 50% is generally bullish structure)
        if current > (high - (diff * 0.5)):
            score += 1
        else:
            score -= 1
            
        return score

    def analyze_market(self):
        """
        Master function to generate scores across all categories.
        """
        if not self.data:
            self.fetch_data()
            
        # 1. Institutional / Smart Money Score (Weighted heavily on Intraday data)
        sm_score_1h = self._calculate_smart_money_flow(self.data['1h'])
        sm_score_5m = self._calculate_smart_money_flow(self.data['5m'])
        self.scores['Smart_Money'] = (sm_score_1h * 0.6) + (sm_score_5m * 0.4)
        
        # 2. Fibonacci / Structure Score (Weighted on Daily data)
        self.scores['Structure'] = self._calculate_fib_score(self.data['1d'])
        
        # 3. Momentum / Volume Score
        # Simple RSI + Volume Trend
        df_d = self.data['1d']
        rsi = ta.momentum.rsi(df_d['Close']).iloc[-1]
        vol_trend = 1 if df_d['Volume'].iloc[-1] > df_d['Volume'].rolling(20).mean().iloc[-1] else -1
        
        mom_score = 0
        if rsi > 50: mom_score += 1
        if rsi > 70: mom_score -= 1 # Overbought risk
        if vol_trend > 0: mom_score += 1
        self.scores['Momentum'] = mom_score
        
        # 4. Total Aggregate Score
        self.scores['Total'] = self.scores['Smart_Money'] + self.scores['Structure'] + self.scores['Momentum']
        
        return self.scores

    def train_price_predictor(self):
        """
        Trains a Regression model to predict the NEXT DAY's Close price.
        Uses Daily data for feature richness.
        """
        print("Training Price Predictor (Regression)...")
        df = self.data['1d'].copy()
        
        # Feature Engineering
        df['Returns'] = df['Close'].pct_change()
        df['Vol_SMA'] = df['Volume'].rolling(5).mean()
        df['RSI'] = ta.momentum.rsi(df['Close'])
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['Dist_SMA_20'] = (df['Close'] - df['SMA_20']) / df['SMA_20']
        
        # Add Smart Money Score proxy to Daily Data (using simplified logic for daily)
        # This helps the regression model align with the "Strong Buy" signal
        df['MFI'] = ta.volume.money_flow_index(df['High'], df['Low'], df['Close'], df['Volume'], window=14)
        df['Force_Index'] = ta.volume.force_index(df['Close'], df['Volume'], window=13)
        
        features = ['Close', 'Volume', 'Returns', 'RSI', 'Dist_SMA_20', 'MFI', 'Force_Index']
        
        # Prepare Data for Prediction (Today's data to predict Tomorrow)
        # We need to save the last row BEFORE dropping NaNs from shifting
        latest_data = df.iloc[[-1]][features].copy()
        
        # Target: Next Day's Close
        df['Target_Price'] = df['Close'].shift(-1)
        
        # Drop NaNs for Training (removes the last row which has no target)
        train_df = df.dropna()
        
        X = train_df[features]
        y = train_df['Target_Price']
        
        # Train/Test Split
        split = int(len(train_df) * 0.9)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]
        
        # Model: XGBoost Regressor
        model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100)
        model.fit(X_train, y_train)
        
        # Evaluate
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"Price Prediction RMSE: {rmse:.2f}")
        
        self.models['Price_Regressor'] = model
        
        # Predict Tomorrow using the LATEST available data (Today)
        future_price = model.predict(latest_data)[0]
        
        return future_price, rmse

    def calculate_historical_scores(self, days=30):
        """
        Calculates the Total Score for the past N days to analyze trends.
        """
        df = self.data['1d'].copy()
        if len(df) < days + 63: # Need lookback for Fibs
            return pd.DataFrame()
            
        # Pre-calculate indicators for speed
        df['MFI'] = ta.volume.money_flow_index(df['High'], df['Low'], df['Close'], df['Volume'], window=14)
        df['VWAP'] = ta.volume.volume_weighted_average_price(df['High'], df['Low'], df['Close'], df['Volume'], window=14)
        df['Force_Index'] = ta.volume.force_index(df['Close'], df['Volume'], window=13)
        df['RSI'] = ta.momentum.rsi(df['Close'])
        df['Vol_SMA_20'] = df['Volume'].rolling(20).mean()
        
        # Fib Rolling
        df['Roll_Max_63'] = df['High'].rolling(63).max()
        df['Roll_Min_63'] = df['Low'].rolling(63).min()
        
        history = []
        
        # Iterate over the last N days
        for i in range(days):
            idx = -(days - i) # e.g. -30, -29, ... -1
            
            # 1. Smart Money (Daily Proxy)
            sm_score = self._calculate_smart_money_flow(df, row_index=idx)
            
            # 2. Structure (Fib)
            fib_score = self._calculate_fib_score(df, row_index=idx)
            
            # 3. Momentum
            mom_score = 0
            try:
                rsi = df['RSI'].iloc[idx]
                vol = df['Volume'].iloc[idx]
                vol_sma = df['Vol_SMA_20'].iloc[idx]
                
                if rsi > 50: mom_score += 1
                if rsi > 70: mom_score -= 1
                if vol > vol_sma: mom_score += 1
            except:
                pass
                
            total = sm_score + fib_score + mom_score
            date = df.index[idx]
            
            history.append({
                'Date': date,
                'Total_Score': total,
                'Smart_Money': sm_score,
                'Structure': fib_score,
                'Momentum': mom_score
            })
            
        return pd.DataFrame(history)

    def predict_next_signal(self):
        """
        Analyzes the trend of the Total Score to predict WHEN the next signal might occur.
        """
        history_df = self.calculate_historical_scores(days=14)
        if history_df.empty:
            return "Insufficient data for prediction."
            
        # Current Score
        current_score = history_df['Total_Score'].iloc[-1]
        
        # Trend Analysis (Linear Regression on Score)
        x = np.arange(len(history_df))
        y = history_df['Total_Score'].values
        slope, intercept = np.polyfit(x, y, 1)
        
        # Thresholds
        buy_threshold = 3
        sell_threshold = -3
        
        prediction_text = ""
        
        if current_score >= buy_threshold:
            prediction_text = "Signal is ACTIVE (Buy)."
        elif current_score <= sell_threshold:
            prediction_text = "Signal is ACTIVE (Sell)."
        else:
            # Predict days to threshold
            if slope > 0.1: # Uptrending score
                days_to_buy = (buy_threshold - current_score) / slope
                if days_to_buy <= 0: days_to_buy = 0 # Should be covered by active check
                prediction_text = f"Bullish Trend. Estimated Buy Signal in {days_to_buy:.1f} days."
            elif slope < -0.1: # Downtrending score
                days_to_sell = (sell_threshold - current_score) / slope
                prediction_text = f"Bearish Trend. Estimated Sell Signal in {days_to_sell:.1f} days."
            else:
                prediction_text = "Score is Neutral/Flat. No imminent signal."
                
        return {
            "Current_Score": current_score,
            "Trend_Slope": slope,
            "Prediction": prediction_text,
            "History": history_df
        }

