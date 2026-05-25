"""
RAID Configuration
"""

import os

# API Configuration (inherit from parent project if needed)
OPENAI_API_KEY = ""
OPENAI_BASE_URL = ""

# Model Configuration
INTENT_MODEL = "gpt-5.4-nano"  # Stage 1: intent derivation (generic query + 4W / refined intent)
OPTIMIZATION_MODEL = "gpt-5.4-mini"  # Stage 2: specific query generation (+ optional paraphrase); can use a stronger model
TEMPERATURE = 0.7  # Balance between creativity and consistency

# Category JSON files shared with brand_extraction_pipeline (sole persistent output location)
BRAND_EXTRACTION_PIPELINE_DIR = os.path.join(os.path.dirname(__file__), "queries")
os.makedirs(BRAND_EXTRACTION_PIPELINE_DIR, exist_ok=True)

