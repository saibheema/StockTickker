import os
import sys
from pyngrok import ngrok, conf

def main():
    # Check if an auth token is configured, otherwise ask user to set it
    # You can set it via terminal: ngrok config add-authtoken <token>
    # or via python: ngrok.set_auth_token("<token>")
    
    print("Initializing ngrok tunnel...")
    
    # Open a HTTP tunnel on the default Streamlit port 8501
    try:
        # Start ngrok tunnel
        public_url = ngrok.connect(8501).public_url
        print(f"\n\n========================================================")
        print(f"🚀 Streamlit App is LIVE at: {public_url}")
        print(f"========================================================\n\n")
    except Exception as e:
        print(f"Error starting ngrok: {e}")
        print("Note: You may need to sign up at https://dashboard.ngrok.com/get-started/your-authtoken")
        print("and run: ngrok config add-authtoken <YOUR_TOKEN>")
        return

    # Run Streamlit
    # We use sys.executable to ensure we use the same python environment
    os.system(f'"{sys.executable}" -m streamlit run src/app.py')

if __name__ == "__main__":
    main()
