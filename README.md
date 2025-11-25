# StockTikker AI

Advanced Stock Market Prediction and Analysis Dashboard.

## Features
- **AI Models:** 
  - **XGBoost (Gradient Boosting):** High-performance classification for Buy/Sell signals.
  - **Neural Network (Deep Learning):** MLP for comparing non-linear patterns.
  - **Price Trajectory:** Regression model to forecast 5-day price path.
- **Data Sources:** 
  - `yfinance` (Price, Options, Futures, Macro)
  - `Alpha Vantage` (News Sentiment)
  - `Perplexity AI` (Market Trends & Summaries)
- **Analysis:**
  - **Hedge Fund Signals:** Options Flow (Put/Call Ratios, Max Pain), Dark Pool proxies.
  - **Fundamentals:** Earnings Surprises, P/E context.
  - **Technicals:** Fibonacci, Ichimoku, Bollinger Bands, RSI, MACD.
  - **Explainability:** SHAP values to explain *why* the AI made a decision.
- **Tracking:**
  - **Prediction Scorecard:** Logs predictions and verifies them against actual market moves to track accuracy over time.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set up API Keys:
   - Create a `.env` file in the root directory.
   - Add:
     ```
     ALPHA_VANTAGE_API_KEY=your_key
     PERPLEXITY_API_KEY=your_key
     ```
3. Run the Dashboard:
   ```bash
   streamlit run src/app.py
   ```

