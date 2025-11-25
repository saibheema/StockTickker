import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import shap
import numpy as np
import matplotlib.pyplot as plt
from src.main import (
    fetch_data, 
    fetch_alpha_vantage_sentiment, 
    add_features, 
    get_current_sentiment, 
    fetch_perplexity_trends, 
    train_model, 
    train_neural_network,
    train_regression_model,
    fetch_options_chain_analysis,
    fetch_fundamental_data,
    log_prediction,
    verify_predictions,
    run_backtest,
    optimize_strategy,
    analyze_oi_price_action,
    manage_active_trades,
    ALPHA_VANTAGE_API_KEY
)

# Page Config
st.set_page_config(
    page_title="StockTikker AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for "Layman" feel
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
    
    ticker = st.text_input("Enter Stock Ticker", value="AAPL").upper()
    
    model_type = st.radio(
        "Select AI Model",
        ("XGBoost (Recommended)", "Neural Network (Deep Learning)"),
        help="XGBoost is better for tabular data. Neural Networks are better for complex patterns but need more data."
    )
    
    if st.button("Analyze Stock", type="primary"):
        st.session_state['run_analysis'] = True

    st.markdown("---")
    st.markdown("### 🧠 How it works")
    st.markdown("""
    1. **Data Collection**: We pull 5 years of price history and news.
    2. **Sentiment Analysis**: We read headlines to gauge market mood.
    3. **AI Training**: We train a custom XGBoost model *just for this stock*.
    4. **Prediction**: The model predicts if the price will move >3% in 5 days.
    """)

# Main App Logic
if st.session_state.get('run_analysis', False):
    
    # --- Step 1: Context & Trends ---
    st.header(f"📊 Analysis for {ticker}")
    
    col1, col2 = st.columns([2, 1])
    # 1. Data Collection
    with st.spinner(f"Fetching data for {ticker}..."):
        df, stock, futures_df = fetch_data(ticker)
        
        if not df.empty:
            # 2. Fetch Historical Sentiment
            sentiment_series = fetch_alpha_vantage_sentiment(ticker, ALPHA_VANTAGE_API_KEY)
            
            # 2.5 Fetch Fundamental Data
            earnings_df = fetch_fundamental_data(stock)
            
            # 3. Feature Engineering
            df = add_features(df, sentiment_series, earnings_df)
            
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
        "🏦 Options & Futures", 
        "📐 Technicals (Fib)", 
        "🤖 AI Prediction", 
        "🔙 Backtesting"
    ])
    
    # Train Model Once for all tabs
    with st.spinner("Training AI Model..."):
        model, X_test, features = train_model(df)
        
    # --- Tab 1: Summary & Signal ---
    with tab1:
        st.subheader("Market Summary")
        
        # Check Active Trade
        active_trade = manage_active_trades('read', ticker=ticker)
        
        if active_trade:
            st.info(f"🔵 **Active Trade:** You are currently in a **{active_trade['Type']}** position since {active_trade['Entry_Date']} @ ${active_trade['Entry_Price']:.2f}.")
            st.metric("Current Status", "HOLD", delta="Active Trade Open")
        else:
            # Get latest prediction
            latest_data = X_test.iloc[[-1]]
            prediction = model.predict(latest_data)[0]
            probs = model.predict_proba(latest_data)[0]
            confidence = np.max(probs)
            
            if prediction == 1:
                st.success(f"🟢 **SIGNAL: BUY** (Confidence: {confidence:.1%})")
            elif prediction == 2:
                st.error(f"🔴 **SIGNAL: SELL** (Confidence: {confidence:.1%})")
            else:
                st.warning(f"⚪ **SIGNAL: HOLD** (Confidence: {confidence:.1%})")

    # --- Tab 2: Options & Futures ---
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
        
        options_data = fetch_options_chain_analysis(stock)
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
        st.subheader("Fibonacci Retracement Levels")
        
        # Calculate Fib Levels (Already in DF but let's display clearly)
        latest = df.iloc[-1]
        fib_levels = {
            "0% (High)": latest['Roll_Max'],
            "23.6%": latest['Fib_236'],
            "38.2%": latest['Fib_382'],
            "50%": latest['Fib_500'],
            "61.8% (Golden)": latest['Fib_618'],
            "100% (Low)": latest['Roll_Min']
        }
        
        # Plot
        fig_fib = go.Figure()
        fig_fib.add_trace(go.Scatter(x=df.index[-100:], y=df['Close'].iloc[-100:], name='Price'))
        
        colors = ["gray", "red", "orange", "yellow", "green", "gray"]
        i = 0
        for label, value in fib_levels.items():
            fig_fib.add_hline(y=value, line_dash="dot", line_color=colors[i], annotation_text=label)
            i += 1
            
        fig_fib.update_layout(title="Fibonacci Levels (Last 3 Months)", height=500)
        st.plotly_chart(fig_fib, use_container_width=True)
        
        st.dataframe(pd.DataFrame.from_dict(fib_levels, orient='index', columns=['Price Level']))
        st.markdown("**Formula:** `Level = High - (High - Low) * Ratio`")

    # --- Tab 4: AI Prediction ---
    with tab4:
        st.subheader("AI Trade Setup")
        
        if model:
            # Optimize Strategy
            best_threshold, best_backtest = optimize_strategy(model, X_test, df)
            
            latest_data = X_test.iloc[[-1]]
            latest_date = latest_data.index[0].strftime('%Y-%m-%d')
            
            raw_prediction = model.predict(latest_data)[0]
            probs = model.predict_proba(latest_data)[0]
            confidence = np.max(probs)
            
            # Apply Optimization
            if confidence > best_threshold and raw_prediction != 0:
                final_prediction = raw_prediction
            else:
                final_prediction = 0
            
            # Display Setup if Signal
            if final_prediction != 0:
                # Calculate Levels
                reg_model, reg_features = train_regression_model(df)
                if reg_model:
                    reg_input = df[reg_features].iloc[[-1]]
                    pred_returns = reg_model.predict(reg_input)[0]
                    current_close = df['Close'].iloc[-1]
                    predicted_prices = current_close * (1 + pred_returns)
                    atr = df['volatility_atr'].iloc[-1]
                    
                    entry_price = current_close
                    if final_prediction == 1: # Buy
                        target_price = max(np.max(predicted_prices), entry_price + 1.5*atr)
                        stop_loss = entry_price - 1.5*atr
                        trade_type = "BUY"
                    else: # Sell
                        target_price = min(np.min(predicted_prices), entry_price - 1.5*atr)
                        stop_loss = entry_price + 1.5*atr
                        trade_type = "SELL"
                        
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Entry", f"${entry_price:.2f}")
                    c2.metric("Target", f"${target_price:.2f}")
                    c3.metric("Stop Loss", f"${stop_loss:.2f}")
                    
                    if st.button(f"Take Trade ({trade_type})"):
                        if manage_active_trades('open', ticker=ticker, entry_date=latest_date, entry_price=entry_price, trade_type=trade_type, target=target_price, sl=stop_loss):
                            st.success("Trade Logged Successfully!")
                            st.rerun()
                        else:
                            st.error("Trade already active.")
            else:
                st.info("No high-confidence trade setup currently available.")
                
            # Explanation
            st.markdown("### Why?")
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(latest_data)
            
            # Handle different SHAP output formats
            if isinstance(shap_values, list):
                # Case 1: List of arrays (one per class)
                sv = shap_values[int(raw_prediction)]
            elif len(np.array(shap_values).shape) == 3:
                # Case 2: 3D Array (n_samples, n_features, n_classes)
                sv = shap_values[:, :, int(raw_prediction)]
            else:
                # Case 3: Binary/Regression (n_samples, n_features)
                sv = shap_values
            
            # Calculate mean absolute SHAP values for feature importance
            # sv should be (n_samples, n_features)
            vals = np.abs(sv).mean(0)
            
            feature_importance = pd.DataFrame(list(zip(features, vals)), columns=['Feature', 'Importance'])
            feature_importance.sort_values(by=['Importance'], ascending=False, inplace=True)
            
            fig_shap = go.Figure(go.Bar(x=feature_importance.head(10)['Importance'], y=feature_importance.head(10)['Feature'], orientation='h'))
            st.plotly_chart(fig_shap, use_container_width=True)

    # --- Tab 5: Backtesting ---
    with tab5:
        st.subheader("Backtest Strategy")
        
        col1, col2 = st.columns(2)
        start_date = col1.date_input("Start Date", value=pd.to_datetime("2023-01-01"))
        end_date = col2.date_input("End Date", value=pd.to_datetime("today"))
        
        if st.button("Run Custom Backtest"):
            with st.spinner("Running simulation..."):
                # We force the model to predict on ALL test data within range
                # The user wants to see ALL trades, even low confidence, to learn
                bt_results = run_backtest(model, X_test, df, start_date=str(start_date), end_date=str(end_date))
                
                if not bt_results.empty:
                    st.metric("Total Return", f"{(bt_results['Cumulative_Strategy'].iloc[-1] - 1):.2%}")
                    
                    st.markdown("### Trade Log (Learning Mode)")
                    st.markdown("This log includes **ALL** signals, regardless of confidence, to help identify patterns.")
                    
                    # Filter for days with signals
                    trades = bt_results[bt_results['Signal'] != 0].copy()
                    st.dataframe(trades[['Signal', 'Confidence', 'Strategy_Return', 'Outcome']])
                    
                    # Equity Curve
                    st.line_chart(bt_results[['Cumulative_Strategy', 'Cumulative_Market']])
                else:
                    st.warning("No data in selected range.")

else:
    st.info("👈 Enter a ticker symbol in the sidebar and click 'Analyze Stock' to begin.")
