# DynSKU: A Multi-Agent Pipeline for GEO Dataset Construction

## Overview

We propose a fully automatic, easily triggerable Multi-Agent pipeline for constructing **DynSKU**, an updatable Stock Keeping Unit (SKU)-level commercial Generative Engine Optimization (GEO) dataset reflecting real-time Generative Search Engine (GSE) distributions. The system combines multi-query generation, cited-webpage schemas aggregated into AI-visible chunks, complete category-specific standardized SKU inventories with citation/rank patterns to mitigate Large Language Model randomness via self-consistency, and Atomic Logical Fact decomposition for fine-grained GEO attribution. We further introduce a suite of consistency and coverage indicators for assessing GSE outputs, capturing citation hallucination, internal large-brand bias, and self- and cross-model stability.

---

## Pipeline Architecture

```
create-bootstrap
      ↓
Step 1  — GSE query (Gemini / GPT w/ web search)  →  gemini_{category}.json
      ↓
fix_redirects  — resolve Vertex redirect URLs
      ↓
Step 2  — brand-product entity extraction from citations  →  *_keywords.json
      ↓
Step 3  — anti-bot crawl of cited webpages (ClueWeb22 schema)  →  *_webpages.json
      ↓
Step 4  — entity extraction from webpage content  →  *_brands.json
      ↓
Step 4b — canonical entity merge & dedup  →  *_brands_merged.json
      ↓
Step 5  — paragraph-level keyword matching  →  *_paragraphs.json
      ↓
Step 6  — Atomic Logical Fact decomposition  →  *_logical.json
      ↓
query_generation  — intent derivation + SKU-aware query generation  →  category_*.json (stage_1)
      ↓
  (loop back to Step 1 with stage_1 queries)
```

---

## Configuration

Two `config.py` files must be filled in before running:

**`brand_extraction_pipeline/config.py`** — brand extraction backend:
```python
GEMINI_API_KEY = "..."          # Gemini API key
GEMINI_BASE_URL = "..."         # Gemini API base URL

OPENAI_API_KEY = "..."          # OpenAI-compatible API key (used by Steps 2/4)
OPENAI_BASE_URL = "..."         # OpenAI-compatible base URL

SEARCH_MODEL = "gemini"         # Step 1 search backend: "gemini" or "gpt5"
GEMINI_GENERATE_MODEL_ID = "gemini-2.5-flash"   # Model called for Step 1 Gemini path
GPT_RESPONSES_MODEL_ID  = "gpt-5.4-nano"        # Model called for Step 1 GPT path
BRAND_EXTRACTION_MODEL  = "gemini-2.5-flash"     # Model used by Steps 2 & 4
```

**`query_generation/config.py`** — query generation backend:
```python
OPENAI_API_KEY = "..."          # OpenAI-compatible API key
OPENAI_BASE_URL = "..."         # OpenAI-compatible base URL
INTENT_MODEL      = "gpt-5.4-nano"   # Stage 1: intent derivation
OPTIMIZATION_MODEL = "gpt-5.4-mini"  # Stage 2: query generation + paraphrase
```

---

## Usage

### Method 1: Full Pipeline (from scratch)

#### 1. Create bootstrap file

Run from the repo root. `create-bootstrap` auto-generates a generic category search query via LLM and writes it to `query_generation/queries/category_{category}.json` under `stage_0_category_bootstrap`.

```bash
cd /path/to/GEO
python -m query_generation.pipeline create-bootstrap --category "laptop"
```

Optional args:

| Arg | Default | Description |
|-----|---------|-------------|
| `--category` | *(required)* | Category name (e.g. `"basketball shoes"`) |
| `--query "..."` | LLM-generated | Supply the generic query directly instead of generating it |
| `--output PATH` | `query_generation/queries/category_{category}.json` | Override output file path |

#### 2. Run brand extraction pipeline

```bash
cd brand_extraction_pipeline
python step1_gemini_answer.py
python fix_redirects.py
python step2_extract_keywords.py
python step3_crawl_webpages.py
python step4_extract_brands.py
python step4b_merge_entities.py
python step5_extract_paragraphs.py
python step6_logical_extraction.py
```

All scripts support incremental re-runs: already-succeeded items are skipped automatically; only failed items are retried. Safe to re-run after any API or network error.

**`step1_gemini_answer.py` key args:**

| Arg | Default | Description |
|-----|---------|-------------|
| `--model` | `config.SEARCH_MODEL` | `gemini` or `gpt5` |
| `--n-completions K` | `2` | Repeat calls per query variant for self-consistency |
| `--test-file PATH` | all `category_*.json` | Process a single category JSON instead of all |
| `--limit N` | all | Process only the first N queries |
| `--skip-bootstrap` | off | Skip `stage_0` if `stage_1` queries already exist |
| `--check-integrity` | off | Only run integrity check on existing outputs, no new calls |

**`step3_crawl_webpages.py` key args:**

| Arg | Default | Description |
|-----|---------|-------------|
| `--output-dir PATH` | `config.OUTPUT_DIR` | Directory containing step2 `*_keywords.json` files |
| `--no-resume` | off | Force full re-crawl (default: incremental, only retry failed chunks) |
| `--visible` | off | Non-headless browser (more stealthy on UA-detection sites) |
| `--only KEYWORD [...]` | all files | Filter to files whose name contains any of the keywords, e.g. `--only camera laptop` |
| `--interactive` | off | Manual-assist mode: pause on Cloudflare blocks and wait for user to solve in visible browser |
| `--no-interactive` | off | Force disable interactive mode even when resuming |

#### 3. Run query generation (from Step 6)

##### Method A: All categories at once (recommended)

`run-all` scans all `*_bootstrap_logical.json` files in `brand_extraction_pipeline/outputs/`, infers each category name, and runs the full intent derivation + query generation pipeline.

```bash
cd /path/to/GEO
python -m query_generation.pipeline run-all
```

| Arg | Default | Description |
|-----|---------|-------------|
| `--outputs-dir PATH` | `brand_extraction_pipeline/outputs` | Directory containing `*_logical.json` files |
| `--skip CATEGORY [...]` | none | Skip categories by name (case-insensitive substring); quote multi-word names |

```bash
# Skip already-processed categories
python -m query_generation.pipeline run-all --skip laptop "basketball shoes"
```

##### Method B: Single category

```bash
cd /path/to/GEO
python -m query_generation.pipeline run-from-step6 --category "laptop"
```

| Arg | Default | Description |
|-----|---------|-------------|
| `--category` | *(required)* | Category name |
| `--step6_file PATH` | auto-detected | Path to `*_{category}_bootstrap_logical.json`; auto-matched when omitted |
| `--query "..."` | from bootstrap JSON | Override the generic category query |
| `--bootstrap-file PATH` | default path | Override path to `category_*.json` when resolving the generic query |

---

### Method 2: Run from pre-built brand context

If you have already built a brand context JSON (e.g. from `build_brand_context.py`), you can skip Steps 1–6 entirely:

```bash
python -m query_generation.pipeline run-from-context --context_file path/to/brand_context.json
```

The brand context JSON must have the following structure (produced automatically by `build_brand_context_from_step6`, or prepared manually):

```json
{
  "category": "laptop",
  "generic_category_query": "What are the best laptops for college students?",
  "brands": ["Apple", "Lenovo", "Dell"],
  "brand_descriptions": [
    {
      "brand": "Apple",
      "brand_level_facts": [
        "Apple is known for premium build quality and macOS ecosystem."
      ],
      "entities": [
        {
          "full_name": "Apple MacBook Air M2",
          "entity_type": "brand_product",
          "product": "MacBook Air M2",
          "facts": [
            "The MacBook Air M2 features up to 18-hour battery life.",
            "It weighs 2.7 lbs and has a fanless design."
          ]
        }
      ],
      "description_text": "Apple is known for premium build quality...\nThe MacBook Air M2 features..."
    }
  ]
}
```

---

### Method 3: Step-by-step (for debugging / custom workflows)

Individual modules can be imported directly. The main CLI entry point is `python -m query_generation.pipeline`.

#### Build brand context (library call)

```python
from query_generation.build_brand_context import build_brand_context_from_step6
from query_generation.utils import load_json

step6_data = load_json("brand_extraction_pipeline/outputs/gemini_laptop_bootstrap_logical.json")
brand_context = build_brand_context_from_step6(step6_data, category="laptop", generic_query="...")
```

Or from the command line:
```bash
python -m query_generation.build_brand_context \
  --step6_file brand_extraction_pipeline/outputs/gemini_laptop_bootstrap_logical.json \
  --category "laptop" \
  --output brand_context_laptop.json
```

#### Intent derivation + query generation

```python
from query_generation.pipeline import RAIDPipeline
pipeline = RAIDPipeline()
results = pipeline.run_from_brand_context(brand_context)
# Results written to query_generation/queries/category_{category}.json (stage_1)
```

Then re-run the brand extraction pipeline (Step 1 onwards) to collect GSE responses for the generated stage_1 queries.

---

## Output Files

| File pattern | Produced by | Contents |
|---|---|---|
| `query_generation/queries/category_{cat}.json` | `create-bootstrap` / `run-all` | Bootstrap + stage_1 queries |
| `outputs/gemini_{cat}_bootstrap.json` | Step 1 | GSE responses for bootstrap query |
| `outputs/gemini_{cat}.json` | Step 1 | GSE responses for stage_1 queries |
| `outputs/*_keywords.json` | Step 2 | Entities + URL-level keywords |
| `outputs/*_webpages.json` | Step 3 | Crawled webpage content (ClueWeb22 schema) |
| `outputs/*_brands.json` | Step 4 | Brand-product entities from webpage content |
| `outputs/*_brands_merged.json` | Step 4b | Canonically merged entities with citation/rank stats |
| `outputs/*_paragraphs.json` | Step 5 | Paragraph-level entity matching |
| `outputs/*_logical.json` | Step 6 | Atomic Logical Facts per entity |
