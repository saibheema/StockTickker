import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")

# File Paths
PREDICTION_LOG_FILE = "data/prediction_log.csv"
MODEL_PATH = "models/xgboost_model.json"

# Cache Paths
DATA_DIR = "data"
