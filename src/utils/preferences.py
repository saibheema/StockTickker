import json
import os

PREFERENCES_FILE = "data/user_preferences.json"

def load_preferences():
    """Loads user preferences from JSON file."""
    if not os.path.exists(PREFERENCES_FILE):
        return {}
    try:
        with open(PREFERENCES_FILE, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading preferences: {e}")
        return {}

def save_preferences(prefs):
    """Saves user preferences to JSON file."""
    try:
        # Ensure directory exists
        os.makedirs(os.path.dirname(PREFERENCES_FILE), exist_ok=True)
        with open(PREFERENCES_FILE, 'w') as f:
            json.dump(prefs, f, indent=4)
    except Exception as e:
        print(f"Error saving preferences: {e}")

def get_ticker_preferences(ticker):
    """Gets preferences for a specific ticker."""
    prefs = load_preferences()
    # Default preferences if not found
    default_prefs = {
        "use_fib": True,
        "use_fundamental": True,
        "use_patterns": True,
        "use_derivatives": True,
        "use_tech": True
    }
    return prefs.get(ticker, default_prefs)

def update_ticker_preferences(ticker, new_prefs):
    """Updates preferences for a specific ticker."""
    prefs = load_preferences()
    prefs[ticker] = new_prefs
    save_preferences(prefs)
