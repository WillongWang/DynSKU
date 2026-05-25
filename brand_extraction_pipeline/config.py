"""
Brand extraction pipeline configuration.
"""

# API credentials
GEMINI_API_KEY = ""
GEMINI_BASE_URL = ""

OPENAI_API_KEY = ""  
OPENAI_BASE_URL = ""

# Model selection for step1 (--model flag)
# Valid values: "gemini" or "gpt5"
SEARCH_MODEL = "gemini"

# Step1: actual model IDs used per backend (can be changed independently of SEARCH_MODEL)
# Gemini: {GEMINI_BASE_URL}/models/{GEMINI_GENERATE_MODEL_ID}:generateContent
GEMINI_GENERATE_MODEL_ID = "gemini-3.1-flash-lite-preview"
# OpenAI Responses API: payload["model"]
GPT_RESPONSES_MODEL_ID = "gpt-5.4-nano"

# File paths (absolute, so scripts can be run from any directory)
import os as _os
OUTPUT_DIR = _os.path.join(_os.path.dirname(__file__), "outputs")
LOG_DIR = _os.path.join(_os.path.dirname(__file__), "logs")

# Step1: directory for category JSON files (written by query_generation)
CATEGORY_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "query_generation", "queries")
CATEGORY_BOOTSTRAP_GLOB = "category_*.json"

# Crawler settings
USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 1  # delay between requests (seconds)

# Brand extraction settings
BRAND_EXTRACTION_MODEL = "gemini-2.5-flash"
BRAND_EXTRACTION_TEMPERATURE = 0.1

# Paragraph extraction settings
MIN_PARAGRAPH_LENGTH = 10  # minimum paragraph length (characters)
