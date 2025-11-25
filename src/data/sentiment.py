import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.config import PERPLEXITY_API_KEY, DATA_DIR

def fetch_alpha_vantage_sentiment(ticker, api_key):
    """
    Fetches historical sentiment data from Alpha Vantage.
    Limits: 25 requests/day. We fetch up to 1000 items.
    """
    cache_file = os.path.join(DATA_DIR, f"{ticker}_sentiment_cache.json")
    
    # Check cache first to save API calls
    if os.path.exists(cache_file):
        print(f"Loading sentiment from cache: {cache_file}")
        with open(cache_file, 'r') as f:
            data = json.load(f)
    else:
        print(f"Fetching sentiment from Alpha Vantage for {ticker}...")
        url = f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={ticker}&limit=1000&apikey={api_key}"
        response = requests.get(url)
        data = response.json()
        
        # Save to cache if valid
        if "feed" in data:
            with open(cache_file, 'w') as f:
                json.dump(data, f)
        else:
            print("Warning: No feed found in Alpha Vantage response or API limit reached.")
            print(data)
            return pd.DataFrame()

    if "feed" not in data:
        return pd.DataFrame()

    # Process feed
    sentiment_data = []
    for item in data["feed"]:
        # Parse date: "20250410T153000" -> datetime
        date_str = item["time_published"]
        date_obj = datetime.strptime(date_str, "%Y%m%dT%H%M%S")
        date_only = date_obj.date()
        
        sentiment_score = float(item["overall_sentiment_score"])
        sentiment_data.append({"Date": date_only, "News_Sentiment": sentiment_score})
    
    if not sentiment_data:
        return pd.DataFrame()

    # Create DataFrame and aggregate by day
    sent_df = pd.DataFrame(sentiment_data)
    sent_df["Date"] = pd.to_datetime(sent_df["Date"])
    daily_sentiment = sent_df.groupby("Date")["News_Sentiment"].mean()
    
    return daily_sentiment

def get_current_sentiment(stock):
    """
    Fetches current news from yfinance and calculates average sentiment.
    Note: yfinance only provides recent news, so this is mainly for inference, not historical training.
    """
    print("Fetching current news sentiment...")
    news = stock.news
    if not news:
        return 0.0
    
    analyzer = SentimentIntensityAnalyzer()
    scores = []
    
    for article in news:
        title = article.get('title', '')
        score = analyzer.polarity_scores(title)['compound']
        scores.append(score)
        
    avg_sentiment = np.mean(scores) if scores else 0.0
    print(f"Average News Sentiment: {avg_sentiment:.4f}")
    return avg_sentiment

def fetch_perplexity_trends(ticker):
    """
    Fetches current trends and news summary from Perplexity API.
    Caches the result for 4 hours to avoid excessive API calls.
    """
    if not PERPLEXITY_API_KEY:
        print("Perplexity API key not found. Skipping trend analysis.")
        return None

    cache_file = os.path.join(DATA_DIR, f"{ticker}_perplexity_cache.json")
    current_time = datetime.now()

    # Check cache
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)
            
            cached_time = datetime.fromisoformat(cache_data["timestamp"])
            time_diff = current_time - cached_time
            
            if time_diff < timedelta(hours=4):
                print(f"Loading Perplexity trends from cache (age: {time_diff})...")
                return cache_data["content"]
            else:
                print(f"Cache expired (age: {time_diff}). Fetching new data...")
        except Exception as e:
            print(f"Error reading cache: {e}")
        
    print(f"Fetching trends for {ticker} from Perplexity...")
    
    url = "https://api.perplexity.ai/chat/completions"
    
    payload = {
        "model": "sonar-pro",
        "messages": [
            {
                "role": "system",
                "content": "You are a senior financial analyst. Provide a concise summary of the latest major trends, news, and market sentiment affecting the stock. Focus on recent events (last 7 days) that could drive price action."
            },
            {
                "role": "user",
                "content": f"What are the current major trends and news affecting {ticker} stock? Summarize in 3 bullet points."
            }
        ]
    }
    
    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post(url, json=payload, headers=headers)
        if response.status_code != 200:
            print(f"Perplexity API Error: {response.status_code} - {response.text}")
        response.raise_for_status()
        result = response.json()
        content = result['choices'][0]['message']['content']

        # Save to cache
        cache_data = {
            "timestamp": current_time.isoformat(),
            "content": content
        }
        with open(cache_file, 'w') as f:
            json.dump(cache_data, f)

        return content
    except Exception as e:
        print(f"Error fetching from Perplexity: {e}")
        return None

def fetch_fundamentals_perplexity(ticker):
    """
    Fetches fundamental data (Earnings Surprise) via Perplexity API as a fallback.
    Returns a DataFrame compatible with the loader's format.
    """
    if not PERPLEXITY_API_KEY:
        print("Perplexity API key not found. Skipping fundamentals fallback.")
        return None
        
    cache_file = os.path.join(DATA_DIR, f"{ticker}_fundamentals_cache.json")
    
    # Check cache (valid for 7 days as earnings don't change often)
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                data = json.load(f)
            
            # Convert to DataFrame
            df = pd.DataFrame(data)
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')
            print(f"Loaded fundamentals from cache: {cache_file}")
            return df
        except Exception as e:
            print(f"Error reading fundamentals cache: {e}")

    print(f"Fetching fundamentals from Perplexity for {ticker}...")
    
    url = "https://api.perplexity.ai/chat/completions"
    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "sonar-pro",
        "messages": [
            {
                "role": "system",
                "content": "You are a financial data assistant. Return ONLY valid JSON. No markdown formatting."
            },
            {
                "role": "user",
                "content": f"Provide the earnings dates and earnings surprise percentages for {ticker} for the last 12 quarters. Format as a JSON list of objects with keys 'Date' (YYYY-MM-DD) and 'Earnings_Surprise' (float). Example: [{{\"Date\": \"2023-01-01\", \"Earnings_Surprise\": 5.2}}]"
            }
        ]
    }
    
    try:
        response = requests.post(url, json=payload, headers=headers)
        if response.status_code == 200:
            content = response.json()['choices'][0]['message']['content']
            
            # Clean content (remove markdown code blocks if present)
            content = content.replace("```json", "").replace("```", "").strip()
            
            data = json.loads(content)
            
            # Save to cache
            with open(cache_file, 'w') as f:
                json.dump(data, f)
                
            # Convert to DataFrame
            df = pd.DataFrame(data)
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')
            return df
        else:
            print(f"Perplexity API Error: {response.status_code} - {response.text}")
            return None
            
    except Exception as e:
        print(f"Error fetching fundamentals from Perplexity: {e}")
        return None
