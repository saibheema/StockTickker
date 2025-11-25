import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import shap
import numpy as np
import matplotlib.pyplot as plt
import datetime

# Modular Imports
from src.analysis.market import MarketAnalyzer
from src.data.loader import fetch_data, fetch_fundamental_data
from src.data.sentiment import fetch_alpha_vantage_sentiment, get_current_sentiment, fetch_perplexity_trends, fetch_fundamentals_perplexity
from src.data.storage import log_prediction, verify_predictions, manage_active_trades
from src.analysis.features import add_features
from src.analysis.technical import fetch_options_chain_analysis, analyze_oi_price_action
from src.models.predictor import train_model, train_regression_model
from src.backtest.engine import run_backtest, optimize_strategy, _generate_signals
from src.data.scanner import get_high_volume_tickers
from src.models.hedge_model import HedgeVariationModel
from src.config import ALPHA_VANTAGE_API_KEY
from src.utils.preferences import get_ticker_preferences, update_ticker_preferences

# Page Config
st.set_page_config(
    page_title="StockTikker AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .big-font {
        font-size:20px !important;
    }
    .stAlert {
        padding: 10px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🤖 StockTikker AI")
    st.markdown("Your personal AI financial analyst.")
    
    st.markdown("---")
    
    # Navigation
    mode = st.radio("Mode", ["Analysis", "Scan for Opportunities"])
    
    if mode == "Scan for Opportunities":
        st.subheader("🔍 Market Scanner")
        if st.button("Run Scan", type="primary"):
            with st.spinner("Scanning market for abnormal volume..."):
                scan_results = get_high_volume_tickers()
                st.session_state['scan_results'] = pd.DataFrame(scan_results)
        
        if 'scan_results' in st.session_state:
            st.dataframe(st.session_state['scan_results'], use_container_width=True)
            
            # Selection
            tickers = st.session_state['scan_results']['Ticker'].tolist()
            selected_scan = st.selectbox("Select Stock to Analyze", tickers)
            if st.button("Analyze Selected"):
                st.session_state['ticker_input'] = selected_scan
                st.session_state['run_analysis'] = True
                # Force reload of page to switch mode? No, just set mode logic in main
                # We can't easily switch the radio button programmatically in Streamlit without rerun
                # So we'll just rely on the user switching back or handle it in main
                st.success(f"Selected {selected_scan}. Switch to 'Analysis' mode to view.")

    else: # Analysis Mode
        # --- 1. Manual Input (Search) ---
        st.subheader("🔎 Stock Search")
        default_ticker = st.session_state.get('ticker_input', "AAPL")
        ticker = st.text_input("Enter Stock Ticker", value=default_ticker).upper()
        
        if st.button("Analyze Stock", type="primary"):
            st.session_state['run_analysis'] = True
            st.session_state['ticker_input'] = ticker # Ensure sync

        st.markdown("---")
        
        # --- Analysis Switches ---
        st.subheader("⚙️ Analysis Modules")
        
        # Load preferences
        prefs = get_ticker_preferences(ticker)
        
        use_fib = st.checkbox("Fibonacci Retracements", value=prefs.get("use_fib", True))
        use_fundamental = st.checkbox("Fundamental Analysis (Results/News)", value=prefs.get("use_fundamental", True))
        use_patterns = st.checkbox("Pattern Recognition (Double Bottom etc.)", value=prefs.get("use_patterns", True))
        use_derivatives = st.checkbox("Derivative Analysis (Options/Futures)", value=prefs.get("use_derivatives", True))
        use_tech = st.checkbox("Technical Analysis (TA Lib)", value=prefs.get("use_tech", True))
        
        # Save preferences if changed
        current_prefs = {
            "use_fib": use_fib,
            "use_fundamental": use_fundamental,
            "use_patterns": use_patterns,
            "use_derivatives": use_derivatives,
            "use_tech": use_tech
        }
        
        if current_prefs != prefs:
            update_ticker_preferences(ticker, current_prefs)
            st.toast("Preferences saved!")

        st.markdown("---")
        st.markdown("### 🧠 How it works")
        st.markdown("""
        1. **Data Collection**: We pull 5 years of price history and news.
        2. **Sentiment Analysis**: We read headlines to gauge market mood.
        3. **AI Training**: We train a custom XGBoost model *just for this stock*.
        4. **Prediction**: The model predicts if the price will move >3% in 5 days.
        """)

# Main App Logic
if mode == "Analysis" and st.session_state.get('run_analysis', False):
    
    # --- Step 1: Context & Trends ---
    st.header(f"📊 Analysis for {ticker}")
    
    col1, col2 = st.columns([2, 1])
    # 1. Data Collection
    with st.spinner(f"Fetching data for {ticker}..."):
        # Check if we need to reload data (Ticker changed or data missing)
        if 'data_ticker' not in st.session_state or st.session_state.data_ticker != ticker:
            df, stock, futures_df = fetch_data(ticker)
            
            if not df.empty:
                # 2. Fetch Historical Sentiment
                sentiment_series = fetch_alpha_vantage_sentiment(ticker, ALPHA_VANTAGE_API_KEY)
                
                # 2.5 Fetch Fundamental Data (with Fallback)
                earnings_df = fetch_fundamental_data(stock)
                if earnings_df is None:
                    st.warning("Yahoo Finance fundamentals failed. Trying Perplexity AI...")
                    earnings_df = fetch_fundamentals_perplexity(ticker)
                
                # 3. Feature Engineering
                df = add_features(df, sentiment_series, earnings_df)
                
                # 4. Train Model
                model, X_test, features = train_model(df)
                
                # Save to Session State
                st.session_state.data_ticker = ticker
                st.session_state.df = df
                st.session_state.stock = stock
                st.session_state.futures_df = futures_df
                st.session_state.model = model
                st.session_state.X_test = X_test
                st.session_state.features = features
                st.session_state.sentiment_series = sentiment_series
        
        # Restore from Session State
        df = st.session_state.df
        stock = st.session_state.stock
        futures_df = st.session_state.futures_df
        model = st.session_state.model
        X_test = st.session_state.X_test
        features = st.session_state.features
        
        if not df.empty:
            # 4. Current Sentiment
            current_sentiment = get_current_sentiment(stock)
            
            # Display Key Metrics
            col1, col2, col3 = st.columns(3)
            latest_price = df['Close'].iloc[-1]
            prev_price = df['Close'].iloc[-2]
            change = latest_price - prev_price
            pct_change = change / prev_price
            
            col1.metric("Current Price", f"${latest_price:.2f}", f"{change:.2f} ({pct_change:.2%})")
            
            sentiment_label = "NEUTRAL"
            sentiment_color = "off"
            if current_sentiment > 0.2:
                sentiment_color = "normal" # Greenish in delta
                sentiment_label = "POSITIVE"
            elif current_sentiment < -0.2:
                sentiment_color = "inverse" # Reddish in delta
                sentiment_label = "NEGATIVE"
            
            col2.metric(
                label="News Sentiment", 
                value=f"{current_sentiment:.2f}", 
                delta=sentiment_label,
                delta_color=sentiment_color
            )
            
            # Perplexity Trends
            with st.expander("See Market Trends (Perplexity AI)"):
                trends = fetch_perplexity_trends(ticker)
                if trends:
                    st.write(trends)
                else:
                    st.info("Trend analysis unavailable.")

        else:
            st.error("Failed to load stock data.")
            st.stop()

    # --- Step 3: AI Prediction & Analysis Tabs ---
    st.markdown("---")
    
    # Create Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Summary & Signal", 
        "🏦 FO Analysis", 
        "📐 Technicals (Fib)", 
        "🤖 Other Technical Analysis", 
        "🔙 Backtesting"
    ])
    
    # Model is already trained and loaded from session state
        
    # --- Tab 1: Summary & Signal ---
    with tab1:
        st.subheader("Market Summary")
        
        # --- 1. Unified Signal Generation ---
        # We use the same logic as backtesting to ensure consistency
        latest_data = df.iloc[[-1]].copy()
        latest_X = X_test.iloc[[-1]]
        
        # Add Model Prediction to latest_data for _generate_signals
        latest_data['Model_Pred'] = model.predict(latest_X)
        
        # Generate Signals (Respecting Switches)
        s1, s2, s3, s4, s5, s6, s7, s8 = _generate_signals(latest_data, switches=current_prefs)
        
        # Calculate Confluence Score
        # Default weights (can be optimized, but using standard for summary)
        weights = {'Model': 1, 'Volume': 1, 'SmartMoney': 1, 'Fib': 1, 'BigDeal': 1, 'Sentiment': 1, 'Trend': 1, 'Fundamental': 1}
        
        confluence_score = (
            s1[0] * weights.get('Model', 1) + 
            s2[0] * weights.get('Volume', 1) + 
            s3[0] * weights.get('SmartMoney', 1) + 
            s4[0] * weights.get('Fib', 1) + 
            s5[0] * weights.get('BigDeal', 1) + 
            s6[0] * weights.get('Sentiment', 1) +
            s7[0] * weights.get('Trend', 1) +
            s8[0] * weights.get('Fundamental', 1)
        )
        
        # Determine Verdict
        verdict = "WAIT"
        verdict_color = "gray"
        if confluence_score >= 2:
            verdict = "BUY"
            verdict_color = "green"
        elif confluence_score <= -2:
            verdict = "SELL"
            verdict_color = "red"
            
        # --- 2. Tomorrow's Prediction (Regression) ---
        reg_model, reg_features = train_regression_model(df, switches=current_prefs)
        pred_high = 0
        pred_low = 0
        pred_close = 0
        pred_pct = 0.0
        
        # Time-based Logic for Prediction Base
        # If before 5 PM (Market Open/Pre-Market), predict TODAY based on YESTERDAY.
        # If after 5 PM (Market Closed), predict TOMORROW based on TODAY.
        now = datetime.datetime.now()
        current_hour = now.hour
        
        # Check if the last row is from today
        last_date = df.index[-1].date()
        today_date = datetime.date.today()
        is_last_row_today = (last_date == today_date)
        
        # Default: After 5 PM -> Use Last Row (Today) -> Predict Tomorrow
        input_idx = -1
        prediction_label = "Tomorrow's Close (Est)"
        
        if current_hour < 17:
            # Before 5 PM logic
            prediction_label = "Today's Close (Est)"
            if is_last_row_today:
                # If we have a live candle for today, step back to yesterday
                input_idx = -2
            else:
                # If the last row is already yesterday (pre-market), use it
                input_idx = -1
        
        if reg_model:
            reg_input = df[reg_features].iloc[[input_idx]]
            pred_returns = reg_model.predict(reg_input)[0]
            current_close = df['Close'].iloc[input_idx]
            
            # Simple approximation from returns
            pred_pct = pred_returns[0]
            pred_close = current_close * (1 + pred_pct) # Day 1 return
            # Estimate High/Low using ATR
            atr = df['volatility_atr'].iloc[input_idx]
            pred_high = pred_close + 0.5 * atr
            pred_low = pred_close - 0.5 * atr
            
        # --- Display Summary ---
        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Verdict", verdict, delta=f"Score: {confluence_score:.1f}")
        col2.metric(prediction_label, f"${pred_close:.2f}", delta=f"{pred_pct:.2%}")
        col3.metric("Range (High / Low)", f"${pred_high:.2f} / ${pred_low:.2f}")
        
        if abs(pred_pct) > 0.05:
            st.caption("⚠️ **Note:** The model predicts a high volatility move (>5%). This may be due to recent market instability or earnings volatility.")
        
        st.markdown(f"### Current Trade Setup: :{verdict_color}[{verdict}]")
        
        # --- 3. Signal Table ---
        st.markdown("#### Signal Breakdown")
        
        signal_data = {
            "Module": ["Technical Model", "Volume Analysis", "Smart Money", "Fibonacci", "Institutional (Big Deal)", "Sentiment", "Trend Pattern", "Fundamentals"],
            "Switch": ["Technical Analysis", "Technical Analysis", "Derivative Analysis", "Fibonacci Retracements", "Derivative Analysis", "Fundamental Analysis", "Pattern Recognition", "Fundamental Analysis"],
            "Signal": [s1[0], s2[0], s3[0], s4[0], s5[0], s6[0], s7[0], s8[0]]
        }
        
        sig_df = pd.DataFrame(signal_data)
        
        def format_signal(val):
            if val > 0: return "🟢 BUY"
            elif val < 0: return "🔴 SELL"
            return "⚪ WAIT"
            
        sig_df['Status'] = sig_df['Signal'].apply(format_signal)
        st.dataframe(sig_df[['Module', 'Switch', 'Status']], use_container_width=True)
        
        # --- 4. Options Data (Mini) ---
        options_data = fetch_options_chain_analysis(stock)
        if options_data:
            st.markdown("#### Options Levels")
            c1, c2, c3 = st.columns(3)
            c1.metric("Support", f"${options_data['support_level']}")
            c2.metric("Resistance", f"${options_data['resistance_level']}")
            c3.metric("Max Pain", f"${options_data['max_pain']}")
            
        # --- 5. Advanced Analysis (Accordion) ---
        with st.expander("🧠 Advanced Analysis (Hedge Model)"):
            hedge_model = HedgeVariationModel()
            hedge_signals = hedge_model.analyze(df)
            st.json(hedge_signals)

    # --- Tab 2: FO Analysis ---
    with tab2:
        st.subheader("Hedge Fund & Institutional Analysis")
        
        # OI Analysis
        oi_analysis = analyze_oi_price_action(df, futures_df)
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Institutional Signal", oi_analysis['signal'])
        c2.metric("Sentiment", oi_analysis['sentiment'])
        c3.metric("Volume Spike", "Yes" if oi_analysis['volume_spike'] else "No")
        
        st.markdown("---")
        st.markdown("### Options Chain Analysis (Support/Resistance)")
        
        if options_data:
            col1, col2, col3 = st.columns(3)
            col1.metric("Resistance (Max Call OI)", f"${options_data['resistance_level']}")
            col2.metric("Support (Max Put OI)", f"${options_data['support_level']}")
            col3.metric("Max Pain (Magnet)", f"${options_data['max_pain']}")
            
            st.info(f"**Interpretation:** The price is likely to stay between **${options_data['support_level']}** (Floor) and **${options_data['resistance_level']}** (Ceiling) for the expiration on **{options_data['expiration']}**.")
            
            with st.expander("View Raw Options Data"):
                st.write("Calls (Top 5 OI):")
                st.dataframe(options_data['calls_df'].sort_values('openInterest', ascending=False).head(5)[['strike', 'lastPrice', 'openInterest', 'volume']])
                st.write("Puts (Top 5 OI):")
                st.dataframe(options_data['puts_df'].sort_values('openInterest', ascending=False).head(5)[['strike', 'lastPrice', 'openInterest', 'volume']])
        else:
            st.warning("Options data not available.")

    # --- Tab 3: Technicals (Fibonacci) ---
    with tab3:
        st.subheader("Fibonacci Retracement Levels (Multi-Timeframe)")
        
        # Select Timeframe
        fib_tf = st.radio("Select Timeframe", ["3 Months (Trend)", "1 Month (Swing)", "1 Week (Short-Term)"], horizontal=True)
        
        tf_map = {
            "3 Months (Trend)": "3M",
            "1 Month (Swing)": "1M",
            "1 Week (Short-Term)": "1W"
        }
        label = tf_map[fib_tf]
        
        # Calculate Fib Levels (Already in DF but let's display clearly)
        latest = df.iloc[-1]
        fib_levels = {
            "0% (High)": latest[f'Fib_{label}_0'],
            "23.6%": latest[f'Fib_{label}_236'],
            "38.2%": latest[f'Fib_{label}_382'],
            "50%": latest[f'Fib_{label}_500'],
            "61.8% (Golden)": latest[f'Fib_{label}_618'],
            "100% (Low)": latest[f'Fib_{label}_100']
        }
        
        # Plot
        fig_fib = go.Figure()
        # Adjust zoom based on timeframe
        zoom_days = 100 if label == '3M' else (30 if label == '1M' else 10)
        
        fig_fib.add_trace(go.Scatter(x=df.index[-zoom_days:], y=df['Close'].iloc[-zoom_days:], name='Price'))
        
        colors = ["gray", "red", "orange", "yellow", "green", "gray"]
        i = 0
        for label, value in fib_levels.items():
            fig_fib.add_hline(y=value, line_dash="dot", line_color=colors[i], annotation_text=label)
            i += 1
            
        # Add Buy/Sell Zones
        # Buy Zone: Between 50% and 61.8% (Golden Zone)
        fig_fib.add_hrect(y0=fib_levels["50%"], y1=fib_levels["61.8% (Golden)"], line_width=0, fillcolor="green", opacity=0.1, annotation_text="Buy Zone")
        
        # Sell Zone: Below 23.6% (Breakdown) or Resistance
        fig_fib.add_hrect(y0=fib_levels["0% (High)"], y1=fib_levels["23.6%"], line_width=0, fillcolor="red", opacity=0.1, annotation_text="Sell Zone")

        fig_fib.update_layout(title="Fibonacci Levels (Last 3 Months)", height=500)
        st.plotly_chart(fig_fib)
        
        st.dataframe(pd.DataFrame.from_dict(fib_levels, orient='index', columns=['Price Level']))
        st.markdown("**Formula:** `Level = High - (High - Low) * Ratio`")

    # --- Tab 4: Other Technical Analysis ---
    with tab4:
        st.subheader("Detailed Technical Analysis")
        
        # Use the unified signals to generate explanation
        st.markdown(f"### Current Signal: **{verdict}** (Confidence: {abs(confluence_score)/8:.0%})")
        
        st.markdown("#### Why this signal?")
        
        explanation = []
        if s1[0] != 0: explanation.append(f"- **Technical Model**: The XGBoost model detects a {'Bullish' if s1[0]>0 else 'Bearish'} pattern based on RSI, MACD, and Bollinger Bands.")
        if s2[0] != 0: explanation.append(f"- **Volume**: There is significant {'Buying' if s2[0]>0 else 'Selling'} volume relative to the 5-day average.")
        if s3[0] != 0: explanation.append(f"- **Smart Money**: Options flow indicates {'Institutional Buying' if s3[0]>0 else 'Institutional Selling'}.")
        if s4[0] != 0: explanation.append(f"- **Fibonacci**: Price is currently testing a key Golden Zone support level.")
        if s5[0] != 0: explanation.append(f"- **Big Deal**: A large block trade was executed in the {'Bullish' if s5[0]>0 else 'Bearish'} direction.")
        if s6[0] != 0: explanation.append(f"- **Sentiment**: News sentiment is overwhelmingly {'Positive' if s6[0]>0 else 'Negative'}.")
        if s7[0] != 0: explanation.append(f"- **Trend**: The MACD trend momentum is {'Rising' if s7[0]>0 else 'Falling'}.")
        if s8[0] != 0: explanation.append(f"- **Fundamentals**: Recent earnings reports were {'Better' if s8[0]>0 else 'Worse'} than expected.")
        
        if not explanation:
            st.write("No strong signals detected across any module. Market is choppy or neutral.")
        else:
            for exp in explanation:
                st.markdown(exp)
                
        st.info("This analysis combines multiple independent systems. When they align (Confluence), the probability of a successful trade increases.")


    # --- Tab 5: Backtesting ---
    with tab5:
        st.subheader("Backtest Strategy")
        
        col1, col2 = st.columns(2)
        start_date = col1.date_input("Start Date", value=pd.to_datetime("2023-01-01"))
        end_date = col2.date_input("End Date", value=pd.to_datetime("today"))
        
        # Strategy Parameters
        with st.expander("Strategy Parameters"):
            threshold = st.slider("Confluence Threshold", 1.0, 6.0, 2.0, 0.5, help="Lower threshold = More trades (but lower confidence)")
            
            # Backtest Switches (Override global prefs if needed, but for now we use global)
            st.info("Backtest uses the Analysis Modules enabled in the sidebar.")
            
        # Session State for Weights
        if 'strategy_weights' not in st.session_state:
            st.session_state.strategy_weights = None
            
        col_btn1, col_btn2 = st.columns(2)
        
        if col_btn1.button("Run Backtest"):
            with st.spinner("Running simulation..."):
                # We force the model to predict on ALL test data within range
                # The user wants to see ALL trades, even low confidence, to learn
                bt_results = run_backtest(model, X_test, df, start_date=str(start_date), end_date=str(end_date), weights=st.session_state.strategy_weights, threshold=threshold, switches=current_prefs)
                st.session_state.bt_results = bt_results # Save results
        
        if col_btn2.button("Optimize Strategy for " + ticker):
            with st.spinner("Optimizing weights..."):
                weights, suggested_threshold = optimize_strategy(model, X_test, df, switches=current_prefs)
                st.session_state.strategy_weights = weights
                st.success(f"Optimization Complete! Suggested Threshold: {suggested_threshold}")
                st.json(weights)
                
        if 'bt_results' in st.session_state and not st.session_state.bt_results.empty:
            bt_df = st.session_state.bt_results.copy()
            
            # Check for Open Trade
            open_trades = bt_df[bt_df['Outcome'] == 'Open']
            closed_trades = bt_df[bt_df['Outcome'] != 'Open']
            
            # Metrics (Closed Trades Only)
            if not closed_trades.empty:
                total_trades = len(closed_trades)
                win_rate = len(closed_trades[closed_trades['Outcome'] == 'Win']) / total_trades
                avg_profit = closed_trades['Profit_Pct'].mean()
            else:
                total_trades = 0
                win_rate = 0
                avg_profit = 0
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Closed Trades", total_trades)
            m2.metric("Win Rate", f"{win_rate:.1%}")
            m3.metric("Avg Profit", f"{avg_profit:.2%}")
            
            # Display Open Trade
            if not open_trades.empty:
                st.markdown("### 🔔 Active Trade")
                for _, trade in open_trades.iterrows():
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Type", trade['Type'])
                    c2.metric("Entry", f"${trade['Entry_Price']:.2f}")
                    c3.metric("Current Price", f"${trade['Exit_Price']:.2f}", f"{trade['Profit_Pct']:.2%}")
                    c4.metric("Stop Loss", f"${trade['SL']:.2f}")
            
            # Display Trade Log (Formatted)
            st.markdown("### 📜 Trade Log")
            
            # Select and Rename Columns
            display_cols = ['Outcome', 'Entry_Date', 'Exit_Date', 'Type', 'Entry_Price', 'Exit_Price', 'SL', 'Profit_Pct', 'Confluence_Score']
            # Ensure columns exist
            display_cols = [c for c in display_cols if c in bt_df.columns]
            
            display_df = bt_df[display_cols].copy()
            display_df['Profit_Pct'] = display_df['Profit_Pct'] * 100 # Convert to percentage for display
            
            st.dataframe(
                display_df,
                column_config={
                    "Profit_Pct": st.column_config.NumberColumn(
                        "Profit %",
                        format="%.2f%%"
                    ),
                    "Entry_Price": st.column_config.NumberColumn(format="$%.2f"),
                    "Exit_Price": st.column_config.NumberColumn(format="$%.2f"),
                    "SL": st.column_config.NumberColumn("Stop Loss", format="$%.2f"),
                },
                use_container_width=True
            )
            
            # Equity Curve (Closed Trades Only)
            if not closed_trades.empty:
                closed_trades = closed_trades.sort_values('Exit_Date')
                closed_trades['Cumulative_Return'] = (1 + closed_trades['Profit_Pct']).cumprod()
                st.line_chart(closed_trades.set_index('Exit_Date')['Cumulative_Return'])
        elif 'bt_results' in st.session_state:
            st.warning("No trades found with current parameters.")

    # --- Tab 6: Advanced Model (New) ---
else:
    st.info("👈 Enter a ticker symbol in the sidebar and click 'Analyze Stock' to begin.")
