Step 1: Define Product Scope & Requirements
What: Finalize functional and non-functional specifications
Where: Collaborative documents, Jira, or Notion

Users: Traders and analysts needing actionable insights

Features:
- Real-time prediction on individual stocks
- Historical analysis with feature-based explanations (why the price moved)
- Alerts on predicted trends

Success Criteria: 70% or higher accuracy on positive trades (profitable buy/sell signals)

Step 2: Data Pipeline & Infrastructure Setup (Local First)
What: Develop robust data ingestion and storage
Where: Local Environment (Migratable to Cloud)

- **Data Sources:**
    - **Price/Volume:** `yfinance` (Yahoo Finance) for OHLCV.
    - **Fundamentals:** P/E, EPS, Market Cap, Debt-to-Equity (via `yfinance` or scraping).
    - **Technicals:** RSI, MACD, Bollinger Bands, ATR, VWAP (via `pandas-ta`).
    - **Macroeconomics:** Fed Funds Rate, 10Y Treasury Yield, CPI (via `pandas_datareader` / FRED).
    - **Sentiment:** News headlines sentiment (via `FinBERT` or simple VADER/TextBlob).
    - **Sector Data:** Performance of the stock's sector/industry.

- **Storage Strategy:**
    - **Time-Series Data:** Store as **Parquet** files (efficient, compressed, column-oriented). Easy to move to S3/Blob Storage later.
    - **Metadata/Relational:** **SQLite** for stock info, model metadata, trade logs. Easy to migrate to PostgreSQL/RDS.

Step 3: Feature Engineering & Labeling
What: Create comprehensive feature sets
Where: Data processing backend (Python Pandas)

- **Technical Indicators:** Calculate trend, momentum, volatility, and volume indicators.
- **Fundamental Ratios:** Normalize fundamental data relative to sector averages.
- **Lag Features:** Past returns (1d, 5d, 20d).
- **Date Features:** Day of week, month, quarter (seasonality).
- **Labeling:** 
    - **Multiclass Target:** 
        - `0` (Neutral): Price move within ±3%.
        - `1` (Buy): Price move > +3% in 5 days.
        - `2` (Sell): Price move < -3% in 5 days.

Step 4: Model Development & Fine-Tuning
What: Use and customize strong open-source models
Where: Local Python Environment

- **Model Selection:**
    - **Primary (Numerical):** **XGBoost** (Multiclass Classification). Optimized for tabular financial data.
    - **Secondary (Deep Learning):** **Neural Network (MLP)**. Multi-layer Perceptron for capturing non-linear relationships, allowing comparison with XGBoost.
    - **Sentiment Analysis:** 
        - **Historical:** Alpha Vantage News Sentiment.
        - **Real-time Trends:** **Perplexity AI** (Sonar Pro) for qualitative market summaries and trend analysis.
    - **Feature Engineering:** `pandas-ta` for technicals, plus custom Volume Z-Scores and Macroeconomic data (FRED).

- **Explainability (The "Why"):**
    - Use **SHAP (SHapley Additive exPlanations)** to explain individual predictions (e.g., "Prediction is BUY because Volume Z-Score is high AND RSI is oversold").

## 5. AI Model & Analysis Details

### 5.1 The "Model" (XGBoost Classifier)
The core "Model" signal comes from an **XGBoost Classifier** trained on approximately 80 technical indicators.
- **Input**: RSI, MACD, Bollinger Bands, Moving Averages, Volume Trends, etc.
- **Target**: Predicts the direction of the stock over the next 5 days (Buy, Sell, or Neutral).
- **Training**: The model is retrained every time you run the analysis to adapt to the latest market conditions.

### 5.2 Sentiment Analysis
- **Real-Time**: For the "Live" dashboard, we fetch the latest news headlines via `yfinance` or `Perplexity AI` to gauge the *current* market mood.
- **Historical**: For backtesting, we use a cache of historical news sentiment scores (from Alpha Vantage) to simulate how the strategy would have performed in the past.
- **Note**: Sentiment is often a *lagging* or *coincident* indicator. In our system, it acts as a "confirmation" filter rather than a primary entry signal. A Buy signal with negative sentiment is considered lower probability.

### 5.3 "Big Deal" & Institutional Activity
- **Definition**: A "Big Deal" is detected when there is a massive Volume Spike (Z-Score > 2) accompanied by a significant price move (>1%).
- **Logic**: This indicates institutional participation.
- **Integration**: We do not treat this as a standalone signal. Instead, it **boosts the Volume Signal** and increases the **Price Target** (from 2.5 ATR to 4.0 ATR) because institutional moves often have more follow-through.

Step 5: Execution & Backtesting
- Implement a backtesting engine to simulate trading strategies on historical data.
- Calculate metrics: Sharpe Ratio, Max Drawdown, Win Rate.


Validate model against historical data ensuring 70%+ accuracy on positive trades

Step 5: Model Deployment & API Development
What: Serve predictions through RESTful APIs
Where: Python backend (FastAPI/Flask), containerized environments (Docker) on AWS/GCP/Azure

Design APIs for real-time prediction retrieval, historical queries, and explanation data

Ensure low latency for trader responsiveness

Include user authentication and rate limiting

Step 6: Frontend Development & Visualization
What: Build interactive dashboard for traders and analysts
Where: Streamlit (Current) or Web frontend (React.js/Vue.js)

- **Multi-Stock Watchlist:**
    - Replace single ticker input with a **Sidebar Watchlist**.
    - **Auto-Discovery:** Use `yfinance` to scan a predefined universe (e.g., NASDAQ 100, S&P 500) to identify "High Volume" and "High Volatility" stocks.
    - **Criteria for Watchlist:**
        - Volume > 5M (Liquidity)
        - ATR > 1.5% (Volatility/Opportunity)
        - "Big Deal" detected (Institutional Activity)
    - **Dashboard View:** Summary card for each watchlist stock showing:
        - Current Signal (Buy/Sell/Hold)
        - Confidence Score
        - "Big Deal" Status

- **Real-time Visualization:**
    - Price charts with prediction overlays.
    - Interactive "Why" explanations (SHAP values).


Watchlist and alert configuration for predicted trends

Exportable reports and logs of prediction confidence and trade outcomes

Step 7: Monitoring & Continuous Learning
What: Automate performance tracking and retraining
Where: Backend scheduler (Airflow/Prefect) + monitoring dashboards (Grafana/Prometheus)

Monitor prediction accuracy, user engagement, and system health

Schedule retraining with fresh data periodically or on performance drop

Collect user feedback and logs to improve features and model robustness

Step 8: Security & Compliance
What: Ensure data privacy and regulatory compliance
Where: Infrastructure and app codebase

Use encrypted storage and transmission (TLS/SSL)

Apply authentication, authorization, and audit logging

Ensure compliance (e.g., GDPR) based on target market regulations