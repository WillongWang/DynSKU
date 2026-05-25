"""
Step 4: Brand-Product Entity Extraction
- Reuse Gemini keywords from step2 to avoid redundant extraction
- Extract brand-product entities from webpage content (merge all webpages → chunk → deduplicate)
- Merge and deduplicate entities from both sources
- Comparative analysis: Identify brand-products mentioned in webpages but not in Gemini answers

Webpage extraction hierarchy:
1. Merge all webpage content into a single long text
2. If text exceeds 30000 chars, split by sentence boundaries (max 30000 chars per chunk)
3. Call LLM separately on each chunk to extract brand-product entities
4. Deduplicate and merge results from all chunks
"""

import json
import re
import asyncio
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import AsyncOpenAI
from config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OUTPUT_DIR,
    BRAND_EXTRACTION_MODEL,
    BRAND_EXTRACTION_TEMPERATURE,
)
from webpage_nlp_preprocess import preprocess_webpage_text
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct
from keyword_utils import any_keyword_in, strip_entity_quotes, is_generic_entity, strip_tm_symbols

# Initialize async OpenAI client
async_client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)


BRAND_EXTRACTION_PROMPT = """You are an expert Brand & Entity Recognition Specialist. Extract all brand or brand-product entities mentioned in the following text. This text may cover any domain: consumer electronics, fashion, beauty, health, automotive, education, entertainment, travel, and more.

**Requirements:**
1. If a brand is mentioned **with** a specific product or product line → entity_type "brand_product"; create a **separate entry for each product**. If a brand is mentioned **without** any product → entity_type "brand_only", product null.
2. **Multiple models listed together** — split into one entry per model in ALL of these notations:
   - Slash: "Canon EOS R5/R6" → {{brand:"Canon", product:"EOS R5"}} + {{brand:"Canon", product:"EOS R6"}}
   - "and"/"or" enumeration: "the R5 and R6 both ship with…" → same split (apply only when both sides are model identifiers, not generic nouns)
   - Series shorthand: "a7/a9/a1 series" → split each model variant
   - **`brand` and `product` must NEVER contain "/" or list multiple models.**
3. **aliases:**
   - brand_only: ONLY the brand's own alternative names — other-language names ("联想" for Lenovo, "资生堂" for Shiseido, "比亚迪" for BYD), official full names ("Hewlett-Packard" for HP), abbreviations ("LRP" for La Roche-Posay, "UA" for Under Armour). ❌ Never include product names, product lines, or sub-brand names — "MacBook Air", "ThinkPad", "Anthelios" (La Roche-Posay sunscreen line), "Air Max" (Nike line) all belong in separate brand_product entries.
   - brand_product: ONLY the product's own shortened references or abbreviations ("MBP M3" for "MacBook Pro M3", "G14" for "ASUS ROG Zephyrus G14").
4. **Verbatim extraction**: Copy `brand`, `product`, `aliases` **exactly as they appear in the text**. `full_name` = brand + " " + product (the only composed field). **`product` must NOT include the brand name as a prefix** (for brand "Apple", product is "Watch Ultra 2" not "Apple Watch Ultra 2") — except when the brand is officially part of the product name (e.g., "Nothing Phone" for brand "Nothing").

**Good Example:**
Text: "Apple makes great laptops including the MacBook Air and MacBook Pro M3. The MBP M3 handles video editing well. Lenovo, also known as 联想, offers the ThinkPad X1 Carbon for enterprise users, nicknamed 小黑. HP offers a wide range of laptops."
Output:
[
  {{
    "brand": "Apple",
    "product": "MacBook Air",
    "full_name": "Apple MacBook Air",
    "entity_type": "brand_product",
    "aliases": []
  }},
  {{
    "brand": "Apple",
    "product": "MacBook Pro M3",
    "full_name": "Apple MacBook Pro M3",
    "entity_type": "brand_product",
    "aliases": ["MBP M3"]
  }},
  {{
    "brand": "Lenovo",
    "product": "ThinkPad X1 Carbon",
    "full_name": "Lenovo ThinkPad X1 Carbon",
    "entity_type": "brand_product",
    "aliases": ["小黑"]
  }},
  {{
    "brand": "HP",
    "product": null,
    "full_name": "HP",
    "entity_type": "brand_only",
    "aliases": ["Hewlett-Packard"]
  }}
]

**❌ Never extract these as brand OR product entities:**
**Core principle:** `brand` must be a legal entity name (company, manufacturer, institution, or registered brand); `product` must be a specific named model, line, or series. Generic descriptors → exclude from both fields. The examples below are illustrative; apply the same principle to any unlisted domain or term.

- Generic product categories or market segments:
  - Electronics: "Gaming Laptops", "Ultrabooks", "Budget Phones", "True Wireless Earphones", "GPS Smartwatches", "Mirrorless Camera"
  - Fashion/Footwear: "High-top Sneakers", "Basketball Shoes" (type, not brand), "Running Shoes", "Performance Footwear"
  - Beauty/Health: "Mineral Sunscreen", "SPF 50+", "Vitamin C Serum", "Brightening Essence", "Probiotic Supplement", "Multivitamin"
  - Automotive: "Battery Electric Vehicle", "Long Range EV", "Compact SUV"
  - Education/Entertainment/Travel: program types ("Online MBA", "Executive MBA"), genre/format labels ("Sci-fi Film", "AAA Game"), destination or accommodation types ("Paris", "Beach Resort", "Luxury Hotel") — the actual institution, studio, or service provider IS the brand (e.g., "Harvard Business School", "Warner Bros", "Booking.com")
- Descriptive adjectives, feature claims, or market tier labels: "Thin and Light", "High Performance", "Noise Cancelling", "Long Range", "Portable", "Budget-friendly", "Premium", "Brightening", "Hydrating", "Organic", "Cruelty-Free", "Entry-level", "Mid-range", "Flagship"
- Person names unless a registered trademark (e.g., "Jordan Brand", "Calvin Klein" count; director, professor, or athlete names do not)
- Geographic locations or country/city names used as descriptors (not service companies operating there)
- Active ingredients or chemical compounds:
  - Skincare/beauty: "Niacinamide", "Vitamin C", "Retinol", "AHAs", "Glycolic Acid", "Hyaluronic Acid", "Peptides", "Ceramides", "Tranexamic Acid"
  - Sunscreen filters: "Avobenzone", "Homosalate", "Octisalate", "Octocrylene", "Zinc Oxide", "Titanium Dioxide"
  - Supplements/VMS: "Omega-3", "Collagen", "Biotin", "Magnesium", "Vitamin D3", "Iron", "Probiotics"
  - Electronics specs used as device descriptors: "AMOLED", "OLED", "Wi-Fi 6E", "Snapdragon 8 Gen 3" — extract as brand entity only if the text is primarily about the component itself (e.g., a Qualcomm product page)
- Regulatory agencies and certification bodies: "FCC", "CE", "RoHS", "UL", "ISO", "FDA", "EFSA", "USDA", "USP", "NSF", "NSF International", "NSF Certified for Sport", "GMP", "Informed Choice", "Informed Sport", "EWG", "ECOCERT", "COSMOS", "Leaping Bunny", "PETA Beauty Without Bunnies"
- Cultural/origin labels: "K-beauty", "J-beauty", "Indie beauty", "Clean beauty", "Luxury beauty"
- Section headings or structural document labels — if a phrase introduces a content section rather than naming a specific entity, exclude it. Examples: "### Major Brand & Series Breakdown", "Mainstream Laptops", "Best Mineral Sunscreens of 2024", "Top Court Basketball Shoes", "Long-Range EV Picks", "Top Picks", "Overview", "Best for Beginners"

**❌ Wrong (do NOT do this):**
[
  {{
    "brand": "Apple",
    "product": null,
    "entity_type": "brand_only",
    "aliases": ["MacBook Air", "MacBook Pro"]
  }},
  {{
    "brand": "Lenovo",
    "product": null,
    "entity_type": "brand_only",
    "aliases": ["ThinkPad", "IdeaPad", "联想"]
  }}
]
Explanation: "MacBook Air" and "ThinkPad" are products/product lines, NOT brand aliases. "联想" IS a valid brand alias for Lenovo and should be in aliases, but product names must NOT be in brand_only aliases — create separate brand_product entries instead.

**Output Format (JSON only, no other content):**
[
  {{
    "brand": "Brand Name",
    "product": "Product Model or null",
    "full_name": "Brand Name or Brand Name Product Model",
    "entity_type": "brand_only or brand_product",
    "aliases": ["alias1", "alias2"]
  }}
]

**Text to analyze:**
{text}"""





def _ordered_entity_keywords(entity: Dict) -> List[str]:
    """Generate keyword list in brand → product → full_name → aliases order (order-preserving dedup).
    Min length 2: excludes single digits/letters (e.g. product='1', alias='S') to avoid spurious matches.

    For names with parentheses (e.g. "Alpha (a7 series)"), also extract the parenthesized content
    (e.g. "a7 series") as a candidate keyword, covering cases where only the inner text appears in source.
    """
    seen: set = set()
    result: List[str] = []
    for val in [
        entity.get("brand"),
        entity.get("product"),
        entity.get("full_name"),
        *entity.get("aliases", []),
    ]:
        if not val:
            continue
        v = val.strip()
        if len(v) >= 2 and v not in seen:
            seen.add(v)
            result.append(v)
        # Also extract content inside parentheses (e.g. "a7 series" from "Alpha (a7 series)")
        for pc in re.findall(r'\(([^)]+)\)', v):
            pc = pc.strip()
            if len(pc) >= 2 and pc not in seen:
                seen.add(pc)
                result.append(pc)
    return result


def normalize_brand_name(brand: str) -> str:
    """
    Normalize brand name for key comparison in deduplicate_entities (within-chunk dedup).
    Cross-chunk/cross-source brand alias merging (e.g. "HP" vs "Hewlett-Packard", "联想" vs "Lenovo")
    is handled by step4b BRAND_UNIFY_PROMPT (LLM); this function only does lightweight key normalization.

    Rules: strip ®™© + lowercase + collapse whitespace + strip leading/trailing spaces.
    """
    if not brand:
        return ""
    return re.sub(r'\s+', ' ', strip_tm_symbols(brand)).lower().strip()


def normalize_product_name(product: str) -> str:
    """
    Normalize product name for comparison and deduplication.

    Rules:
    1. Strip ®™©, lowercase, collapse whitespace (aligned with keyword_utils.normalize_keyword), strip edges
    2. Remove parenthesized year suffixes (e.g. "(2023)") to avoid duplicate entities for the same product
    """
    if not product:
        return ""
    normalized = re.sub(r'\s+', ' ', strip_tm_symbols(product)).lower().strip()
    normalized = re.sub(r'\s*\(\d{4}\)', '', normalized)
    return normalized.strip()



def _smart_text_split(text: str, max_chunk_size: int = 30000, overlap: int = 500) -> List[str]:
    """
    Split text into chunks at natural boundaries with overlap.
    
    Args:
        text: Input text to split
        max_chunk_size: Max chars per chunk
        overlap: Overlap chars between adjacent chunks (to avoid losing boundary entities)
    
    Returns:
        List of text chunks
    
    Split strategy (priority order):
    1. Paragraph boundary (\\n\\n) — original webpage paragraphs
    2. Line boundary (\\n) — preprocessed text has one sentence per line
    3. Sentence boundary (. ! ? followed by space/newline) — sentence-ending punctuation
    4. Hard cut (last resort) — no suitable boundary found
    
    Overlap design:
    - Each chunk (except the first) includes the last `overlap` chars of the previous chunk
    - Ensures entities near chunk boundaries are captured in at least one chunk
    """
    if len(text) <= max_chunk_size:
        return [text]
    
    chunks = []
    current_pos = 0
    
    while current_pos < len(text):
        # Compute end position of current chunk
        end_pos = min(current_pos + max_chunk_size, len(text))
        
        # Reached end of text; append the remainder
        if end_pos >= len(text):
            chunks.append(text[current_pos:])
            break
        
        # Search for a break point in the last 2000 chars to avoid tiny chunks
        search_start = max(current_pos, end_pos - 2000)
        half_pos = current_pos + max_chunk_size // 2  # chunk must be at least half the target size

        # Strategy 1: paragraph boundary (\n\n)
        paragraph_break = text.rfind('\n\n', search_start, end_pos)
        if paragraph_break > half_pos:
            end_pos = paragraph_break + 2
            chunks.append(text[current_pos:end_pos])
            current_pos = max(current_pos + 1, end_pos - overlap)
            continue

        # Strategy 2: line boundary (\n)
        # Preprocessed text has one sentence per line; search the full current range,
        # use the last \n as break point; half_pos ensures the chunk is not too small
        newline_break = text.rfind('\n', current_pos, end_pos)
        if newline_break > half_pos:
            end_pos = newline_break + 1
            chunks.append(text[current_pos:end_pos])
            current_pos = max(current_pos + 1, end_pos - overlap)
            continue

        # Strategy 3: sentence boundary (. ! ? followed by space/newline)
        sentence_boundary = -1
        for i in range(end_pos - 1, max(half_pos, end_pos - 2000), -1):
            if text[i] in '.!?' and i + 1 < len(text) and text[i + 1] in ' \n\t':
                # Exclude common abbreviations (e.g. U.S.A., Dr., Mr.)
                if not (i > 0 and text[i] == '.' and text[i - 1].isupper() and
                        i + 2 < len(text) and text[i + 2].isupper()):
                    sentence_boundary = i + 1
                    break

        if sentence_boundary > 0:
            end_pos = sentence_boundary
            chunks.append(text[current_pos:end_pos])
            current_pos = max(current_pos + 1, end_pos - overlap)
            continue

        # Strategy 4: hard cut (no suitable boundary found)
        print(f"    ⚠️ Hard cut at position {end_pos} (no natural boundary found)")
        chunks.append(text[current_pos:end_pos])
        current_pos = max(current_pos + 1, end_pos - overlap)
    
    return chunks


async def extract_brands_with_llm_async(text: str, source_name: str = "text") -> Tuple[List[Dict], bool]:
    """
    Extract brand-product entities via LLM (async, with smart chunking and parallel processing).

    Features:
    1. Smart chunking: splits at paragraph/sentence boundaries to avoid cutting product names
    2. Overlap: adjacent chunks share 500 chars, preventing boundary entity loss
    3. Parallel: asyncio.gather processes all chunks concurrently (2–3× speedup)
    4. Fault isolation: one chunk failure does not affect others
    5. Auto-dedup: merges duplicate entities produced in overlapping regions
    """
    if not text:
        print(f"    ⚠️ {source_name} no text")
        return [], False
    
    # Chunk oversized text to stay within API token limits
    max_chunk_size = 30000  ### max chars per chunk (≈7500 tokens, 1/5 of GPT-4 context)
    overlap = 500  # 500-char overlap between chunks (≈2–3 sentences)
    
    if len(text) > max_chunk_size:
        chunks = _smart_text_split(text, max_chunk_size, overlap)
        print(f"    📦 {source_name} chunked: {len(text):,} chars → {len(chunks)} chunks (overlap {overlap} chars)")

        tasks = [
            _extract_brands_from_chunk(chunk, f"{source_name} chunk {i+1}/{len(chunks)}")
            for i, chunk in enumerate(chunks)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_entities = []
        failed_chunks = 0
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"    ❌ Chunk {i+1} failed: {result}")
                failed_chunks += 1
            else:
                all_entities.extend(result)

        if failed_chunks > 0:
            print(f"    ⚠️ {failed_chunks}/{len(chunks)} chunks failed")

        deduplicated = deduplicate_entities(all_entities)
        print(f"    🔗 Dedup: {len(all_entities)} → {len(deduplicated)} unique entities")
        return deduplicated, failed_chunks > 0
    else:
        try:
            entities = await _extract_brands_from_chunk(text, source_name)
            return deduplicate_entities(entities), False
        except Exception as e:
            print(f"    ❌ {source_name} extraction failed: {e}")
            return [], True


async def _extract_brands_from_chunk(text: str, source_name: str, max_retries: int = 3) -> List[Dict]:
    """
    Extract brand entities from a single text chunk (with retry logic).

    Args:
        text: Text chunk
        source_name: Source label for logging
        max_retries: Maximum retry attempts

    Returns:
        List of extracted brand-product entities

    Retry strategy:
    - Exponential backoff (1s, 2s, 4s...)
    - Retries on API rate-limit errors
    - Retries on JSON parse errors
    - Returns empty list on final failure
    """
    prompt = BRAND_EXTRACTION_PROMPT.format(text=text)
    
    for attempt in range(max_retries):
        try:
            response = await async_client.chat.completions.create(
                model=BRAND_EXTRACTION_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=BRAND_EXTRACTION_TEMPERATURE,
                seed=42,
            )
            
            _ct.log_call("step4", BRAND_EXTRACTION_MODEL,
                         response.usage.prompt_tokens, response.usage.completion_tokens,
                         label=source_name)
            content = response.choices[0].message.content.strip()

            # Extract JSON from response (LLM may include explanatory text)
            json_match = re.search(r'\[[\s\S]*\]', content)
            if json_match:
                entities = json.loads(json_match.group())
            else:
                entities = json.loads(content)
            
            # Validate response structure
            if not isinstance(entities, list):
                raise ValueError(f"Expected list from LLM, got: {type(entities)}")
            
            # Validate each entity; discard invalid ones
            valid: List[Dict] = []
            for entity in entities:
                if not isinstance(entity, dict):
                    print(f"    ⚠️ [{source_name}] entity is not a dict, skipped: {entity!r}")
                    continue
                brand = strip_entity_quotes(entity.get('brand') or '')
                entity['brand'] = brand
                if not brand:
                    print(f"    ⚠️ [{source_name}] empty brand, skipped: {entity}")
                    continue
                etype = entity.get('entity_type', '')
                if etype not in ('brand_only', 'brand_product'):
                    print(f"    ⚠️ [{source_name}] invalid entity_type '{etype}' (brand={brand}), skipped")
                    continue
                product = strip_entity_quotes(entity.get('product') or '')
                entity['product'] = product or None
                if etype == 'brand_only' and product:
                    print(f"    ⚠️ [{source_name}] brand_only but product non-null ({brand}/{product}), skipped")
                    continue
                if etype == 'brand_product' and not product:
                    print(f"    ⚠️ [{source_name}] brand_product but product is null (brand={brand}), skipped")
                    continue
                # Slash in brand/product violates prompt rule 2 — LLM error, skip directly.
                if ('/' in brand) or (product and '/' in product):
                    field = 'brand' if '/' in brand else 'product'
                    val = brand if field == 'brand' else product
                    print(f"    ⚠️ [{source_name}] {field}='{val}' contains '/' (violates prompt rule 2), skipped")
                    continue
                # Reject generic / section-heading / certification entities via shared filter
                if is_generic_entity(brand, product):
                    print(f"    ⚠️ [{source_name}] brand='{brand}' filtered by is_generic_entity, skipped")
                    continue
                # Smart full_name: avoid "Apple Apple Watch" when product starts with brand
                if etype == 'brand_product':
                    if product.lower().startswith(brand.lower() + ' ') or product.lower() == brand.lower():
                        entity['full_name'] = product
                    else:
                        entity['full_name'] = f"{brand} {product}"
                else:
                    entity['full_name'] = brand
                if not isinstance(entity.get('aliases', []), list):
                    print(f"    ⚠️ [{source_name}] aliases not a list (brand={brand}), reset to []")
                    entity['aliases'] = []
                entity['keywords'] = _ordered_entity_keywords(entity)
                valid.append(entity)

            # Hallucination filter: at least one brand keyword must appear in the text;
            # brand_product also requires a product keyword
            filtered: List[Dict] = []
            for entity in valid:
                kws = entity.get('keywords') or []
                if not any_keyword_in(text, kws):
                    print(f"    ⚠️ [{source_name}] no keywords found in text, likely hallucination, skipped: "
                          f"{entity.get('full_name')}")
                    continue
                if entity.get('entity_type') == 'brand_product':
                    prod_kws = [v for v in [
                        entity.get('product'), entity.get('full_name'),
                        *(entity.get('aliases') or [])
                    ] if v]
                    if not any_keyword_in(text, prod_kws):
                        print(f"    ⚠️ [{source_name}] product keyword not in text, likely hallucination, skipped: "
                              f"{entity.get('full_name')}")
                        continue
                filtered.append(entity)
            if len(filtered) < len(valid):
                print(f"    ℹ️ Hallucination filter: dropped {len(valid) - len(filtered)}, kept {len(filtered)}")

            return filtered
        
        except json.JSONDecodeError as e:
            print(f"    ⚠️ {source_name} JSON parse error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
            else:
                print(f"    ❌ {source_name} JSON parsing failed permanently")
                raise
        
        except ValueError as e:
            print(f"    ⚠️ {source_name} validation failed (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
            else:
                print(f"    ❌ {source_name} validation failed permanently")
                raise
        
        except Exception as e:
            error_message = str(e).lower()
            is_rate_limit = any(k in error_message for k in ('rate limit', 'too many requests', '429'))
            if is_rate_limit:
                print(f"    ⏳ {source_name} rate limited (attempt {attempt + 1}/{max_retries})")
            else:
                print(f"    ⚠️ {source_name} LLM call failed (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep((2 ** attempt) * (3 if is_rate_limit else 1))
            else:
                print(f"    ❌ {source_name} failed permanently")
                raise
    
    raise RuntimeError(f"{source_name}: _extract_brands_from_chunk exceeded max retries")


def deduplicate_entities(entities: List[Dict]) -> List[Dict]:
    """Deduplicate entities based on normalized brand and product.

    Two-pass deduplication:
    1. Primary key: (normalize_brand, normalize_product) — standard brand+product dedup.
    2. Secondary key: normalize_full_name — catches cases where the LLM split a product
       name differently across calls (e.g., brand='GT Cut'/product='Academy' vs
       brand='GT Cut Academy'/product=None).  brand_product wins over brand_only.
    """
    seen = set()
    result = []
    
    for entity in entities:
        brand = normalize_brand_name(entity['brand'])
        product = normalize_product_name(entity.get('product') or '')
        key = (brand, product)
        
        if key not in seen:
            seen.add(key)
            result.append(entity)
        else:
            # Merge keywords and aliases into existing entity (order-preserving dedup)
            for existing in result:
                existing_key = (
                    normalize_brand_name(existing['brand']),
                    normalize_product_name(existing.get('product') or '')
                )
                if existing_key == key:
                    # Merge aliases (order-preserving dedup)
                    seen_aliases: set = set(existing.get('aliases', []))
                    merged_aliases: List = list(existing.get('aliases', []))
                    for a in entity.get('aliases', []):
                        if a and a not in seen_aliases:
                            seen_aliases.add(a)
                            merged_aliases.append(a)
                    existing['aliases'] = merged_aliases
                    # Regenerate ordered keywords
                    existing['keywords'] = _ordered_entity_keywords(existing)
                    break

    # Secondary pass: full_name dedup (handles brand/product split ambiguity).
    # Prefer brand_product over brand_only; first occurrence wins among same type.
    fn_seen: Dict[str, int] = {}  # normalized full_name → index in result
    for i, entity in enumerate(result):
        fn_key = normalize_brand_name(entity.get('full_name') or entity['brand'])
        if fn_key not in fn_seen:
            fn_seen[fn_key] = i
        else:
            prev_idx = fn_seen[fn_key]
            prev = result[prev_idx]
            # If current is brand_product and previous is brand_only, replace
            if entity.get('entity_type') == 'brand_product' and prev.get('entity_type') == 'brand_only':
                # Merge aliases from the brand_only entry into the brand_product one
                seen_aliases = set(entity.get('aliases', []))
                for a in prev.get('aliases', []):
                    if a and a not in seen_aliases:
                        seen_aliases.add(a)
                        entity.setdefault('aliases', []).append(a)
                entity['keywords'] = _ordered_entity_keywords(entity)
                result[prev_idx] = entity  # replace brand_only with brand_product
            else:
                # Keep previous; mark current for removal
                result[i] = None  # type: ignore[call-overload]
    result = [e for e in result if e is not None]

    return result


async def _process_one_entry(kw_entry: Dict, wp_entry: Dict, label: str = "") -> Dict:
    """
    Process a single (step2 keywords, step3 webpages) data pair; return a step4 result entry.

    Output key order matches step2 `_process_single_query` return (lines 293–299),
    followed by step4-specific fields.
    """
    lbl = f"[{label}] " if label else ""

    raw_gemini = kw_entry.get("gemini_brand_products") or []
    # step2 already deduplicates before writing; this call is a safety re-check only.
    gemini_entities: List[Dict] = deduplicate_entities(raw_gemini)
    if raw_gemini:
        dropped = len(raw_gemini) - len(gemini_entities)
        msg = f"Loaded {len(raw_gemini)} brand-product entities from step2"
        if dropped:
            msg += f" (safety dedup: kept {len(gemini_entities)}, removed {dropped} duplicates)"
        print(f"    {lbl}✅ {msg}")
    else:
        print(f"    {lbl}⚠️ gemini_brand_products not found in step2 output!")

    # NLP preprocess + LLM extraction of webpage entities
    filtered_webpage_text, preprocess_stats = preprocess_webpage_text(wp_entry)
    print(
        f"    {lbl}Webpage content length (orig → filtered): "
        f"{preprocess_stats['original_length']} → {preprocess_stats['filtered_length']} chars"
    )
    print(
        f"    {lbl}Sentences (orig → filtered): "
        f"{preprocess_stats['original_sentences']} → {preprocess_stats['filtered_sentences']}"
    )

    webpage_start = time.time()
    webpage_entities, had_llm_error = await extract_brands_with_llm_async(
        filtered_webpage_text, f"{lbl}Webpage content (filtered)"
    )
    webpage_time = time.time() - webpage_start
    print(f"    {lbl}📊 Stats: Gemini {len(gemini_entities)}, Webpage {len(webpage_entities)}  ⏱️ {webpage_time:.2f}s")

    entry = {
        "original_query": kw_entry.get("original_query") or "",
        "paraphrases": kw_entry.get("paraphrases") or [],
        "kind": kw_entry.get("kind") or "",
        "n_completions": kw_entry.get("n_completions"),
        "web_search_queries_by_variant": kw_entry.get("web_search_queries_by_variant"),
        "total_chunks": kw_entry.get("total_chunks") or 0,
        "source_stability": kw_entry.get("source_stability"),
        "all_keywords": kw_entry.get("all_keywords") or [],
        "url_mappings": kw_entry.get("url_mappings") or [],
        "webpage_preprocess_stats": preprocess_stats,
        "gemini_brand_products": gemini_entities,
        "webpage_brand_products": webpage_entities,
        "statistics": {
            "gemini_count": len(gemini_entities),
            "webpage_count": len(webpage_entities),
        },
        "performance": {
            "webpage_extraction_time": round(webpage_time, 2),
        },
    }
    if had_llm_error:
        entry["has_llm_errors"] = True
    return entry


async def process_single_query_async(
    keywords_file: Path, webpage_file: Path, output_dir: Path
) -> Optional[str]:
    """
    Process a (keywords_file, webpage_file) pair and output _brands.json.

    - Single query (neither file has a top-level queries list): result is at top level.
    - Multi-query (both files have a queries list of equal length):
        Process kw_list[i] ↔ wp_list[i] independently; output {"queries": [...]},
        aligned entry-by-entry with the step2/step3 queries structure.
    """
    with open(keywords_file, "r", encoding="utf-8") as f:
        keywords_data = json.load(f)
    with open(webpage_file, "r", encoding="utf-8") as f:
        webpage_data = json.load(f)

    kw_list = keywords_data.get("queries")
    wp_list = webpage_data.get("queries")
    kw_is_multi = isinstance(kw_list, list) and len(kw_list) > 0
    wp_is_multi = isinstance(wp_list, list) and len(wp_list) > 0

    # Validate that both files have the same structure
    if kw_is_multi != wp_is_multi:
        print(
            f"    ❌ step2 and step3 structure mismatch: "
            f"{keywords_file.name} queries={'present, ' + str(len(kw_list)) + ' entries' if kw_is_multi else 'absent/empty'}, "
            f"{webpage_file.name} queries={'present, ' + str(len(wp_list)) + ' entries' if wp_is_multi else 'absent/empty'}. "
            f"Check upstream step outputs."
        )
        sys.exit(1)

    if kw_is_multi and len(kw_list) != len(wp_list):
        print(
            f"    ❌ step2 and step3 query count mismatch: "
            f"{keywords_file.name} len={len(kw_list)}, "
            f"{webpage_file.name} len={len(wp_list)}. Aborting."
        )
        sys.exit(1)

    base_stem = keywords_file.stem.rsplit('_keywords', 1)[0]
    output_file = output_dir / f"{base_stem}_brands.json"

    if kw_is_multi:
        # Multi-query: process each entry independently, aligned with step2/step3 queries

        # --- Resume: load existing output ---
        done_map: Dict[str, Dict] = {}
        if output_file.exists():
            try:
                existing = json.loads(output_file.read_text(encoding="utf-8"))
                for r in existing.get("queries", []):
                    key = r.get("original_query", "")
                    if key and not r.get("has_llm_errors"):
                        done_map[key] = r
                if done_map:
                    print(f"  ↩️  Resumed {len(done_map)}/{len(kw_list)} queries (errored entries will be reprocessed)")
            except Exception as exc:
                print(f"  ⚠️  Failed to read existing output, reprocessing from scratch: {exc}")

        query_results: List[Dict] = []
        for idx, (k, w) in enumerate(zip(kw_list, wp_list), 1):
            q_key = k.get("original_query", "")
            if q_key in done_map:
                print(f"    [{idx}/{len(kw_list)}] ⏭️  Already done: {q_key}")
                query_results.append(done_map[q_key])
                continue
            print(f"    [{idx}/{len(kw_list)}] query: {q_key}")
            entry = await _process_one_entry(k, w, label=str(idx))
            query_results.append(entry)
            # Incremental write (atomic replace)
            _kws = list(dict.fromkeys(
                kw for q in query_results for kw in (q.get("all_keywords") or [])
            ))
            _tmp = output_file.with_suffix(".tmp")
            _tmp.write_text(
                json.dumps({"all_keywords": _kws, "queries": query_results}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            _tmp.replace(output_file)

        # Top-level all_keywords: ordered merge-dedup across all queries.
        # Multi-query path: already written incrementally inside the loop; no additional write needed.
        category_all_keywords = list(dict.fromkeys(
            kw for q in query_results for kw in (q.get("all_keywords") or [])
        ))
        result: Dict = {"all_keywords": category_all_keywords, "queries": query_results}
        print(f"    💾 Saved to: {output_file.name}")
        return str(output_file)
    else:
        # Single query: process top-level data directly
        if not keywords_data.get("gemini_brand_products"):
            print("    ⚠️ gemini_brand_products not found in step2 output, skipping.")
            return None
        result = await _process_one_entry(keywords_data, webpage_data)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"    💾 Saved to: {output_file.name}")
    return str(output_file)


def process_single_query(keywords_file: Path, webpage_file: Path, output_dir: Path) -> Optional[str]:
    """Sync wrapper for async processing"""
    try:
        loop = asyncio.get_running_loop()
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, process_single_query_async(keywords_file, webpage_file, output_dir))
            return future.result()
    except RuntimeError:
        return asyncio.run(process_single_query_async(keywords_file, webpage_file, output_dir))


def process_all_files(output_dir: str = OUTPUT_DIR) -> List[str]:
    """Process all files"""
    print("=" * 80)
    print("Step 4: Brand-Product Entity Extraction (with merging)")
    print("=" * 80)
    
    base_dir = Path(output_dir)
    
    if not base_dir.exists():
        print(f"❌ Step 3 output directory not found: {base_dir}")
        return []
    
    keywords_files = list(base_dir.glob("*_keywords.json"))
    print(f"📊 Found {len(keywords_files)} keywords files\n")
    
    result_files = []
    for i, keywords_file in enumerate(keywords_files, 1):
        print(f"[{i}/{len(keywords_files)}] Processing: {keywords_file.name}")

        base_stem = keywords_file.stem.rsplit('_keywords', 1)[0]
        webpage_file = base_dir / f"{base_stem}_webpages.json"

        if not webpage_file.exists():
            print(f"  ⚠️ Webpage file not found: {webpage_file.name}")
            continue

        output_file = process_single_query(keywords_file, webpage_file, base_dir)
        if output_file:
            result_files.append(output_file)
    
    _ct.print_step_total("step4")
    _ct.save_step_summary("step4")
    print("\n" + "=" * 80)
    print(f"Step 4 Complete! Processed {len(result_files)}/{len(keywords_files)} files")
    print(f"Output directory: {base_dir}")
    print("=" * 80)
    return result_files


if __name__ == "__main__":
    process_all_files()
