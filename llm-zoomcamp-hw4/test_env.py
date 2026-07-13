import os
from dotenv import load_dotenv

# Load variables from .env
load_dotenv()

# Print the key to confirm it's being read
api_key = os.getenv("OPENAI_API_KEY")

if api_key:
    print("✅ Your OpenAI key was loaded successfully!")
    print("Key starts with:", api_key[:10], "...")  # show only first part for safety
else:
    print("❌ No OpenAI key found. Check your .env file.")

