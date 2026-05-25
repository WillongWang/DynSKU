"""
Step 5: Keyword-Match Paragraph Extraction
- Uses keyword matching (non-LLM) from AI answers to extract brand/product-relevant paragraphs from webpage text
- Operates on the unified_brands structure from step4b
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from config import OUTPUT_DIR, MIN_PARAGRAPH_LENGTH
from keyword_utils import any_keyword_in

MIN_SENTENCE_LENGTH = 10  # Min sentence length in chars
# step3 uses \n\n to delimit block elements (headings, paragraphs, list blocks, table blocks),
# and \n for list items / table rows within a block.
# If a \n\n-split block still exceeds this limit (e.g. a very long list or table),
# it is further split on single \n to prevent one giant "paragraph".
_MAX_PARA_CHARS = 1500  ### max chars per paragraph fed to step6; oversized blocks are re-split on \n


def split_into_paragraphs(text: str) -> List[str]:
    """Split text into paragraphs (for step6 logical extraction; preserves full context).

    Strategy:
    1. Split on double newline (\\n\\n) first (suitable for structured HTML sources).
    2. If a resulting block exceeds _MAX_PARA_CHARS, the source uses single newlines (common in step3);
       split further on single newlines and greedily merge consecutive lines into blocks <= _MAX_PARA_CHARS,
       so step6 receives focused text rather than full-page content.
    """
    raw_blocks = re.split(r'\n\s*\n+', text)
    cleaned: List[str] = []
    for block in raw_blocks:
        block = block.strip()
        if not block or len(block) < MIN_PARAGRAPH_LENGTH:
            continue
        if len(block) <= _MAX_PARA_CHARS:
            cleaned.append(block)
        else:
            # Split on single newlines, then greedily merge into sub-blocks <= _MAX_PARA_CHARS
            lines = [l.strip() for l in block.split('\n') if l.strip()]
            current_lines: List[str] = []
            current_len = 0
            for line in lines:
                if current_lines and current_len + len(line) + 1 > _MAX_PARA_CHARS:
                    chunk = '\n'.join(current_lines)
                    if len(chunk) >= MIN_PARAGRAPH_LENGTH:
                        cleaned.append(chunk)
                    current_lines = [line]
                    current_len = len(line)
                else:
                    current_lines.append(line)
                    current_len += len(line) + 1
            if current_lines:
                chunk = '\n'.join(current_lines)
                if len(chunk) >= MIN_PARAGRAPH_LENGTH:
                    cleaned.append(chunk)
    return cleaned


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences (supports Chinese and English); finer-grained than paragraphs for precise keyword matching."""
    sentences = []
    # Split on newlines first (handles list items, single-line sentences, headings, etc.)
    for line in re.split(r'\n+', text):
        line = line.strip()
        if not line:
            continue
        # Split further by sentence-ending punctuation within each line.
        # Chinese: 。！？ split directly; English: .!? only before whitespace (avoids splitting decimals/abbreviations)
        parts = re.split(r'(?<=[。！？])|(?<=[.!?])(?=\s)', line)
        for part in parts:
            part = part.strip()
            if len(part) >= MIN_SENTENCE_LENGTH:
                sentences.append(part)
    return sentences


def _compile_keyword_patterns(keywords: List[str]) -> List[Tuple[str, re.Pattern]]:
    """
    Pre-compile keyword regex patterns for batch paragraph matching; avoids recompiling each time.

    Whitespace tolerance: any internal whitespace sequence in keywords is matched by \\s+,
    so "MacBook Pro" matches "MacBook  Pro" (double space), "MacBook\\nPro" (newline), "MacBook\\tPro" (tab), etc.
    """
    compiled = []
    seen = set()
    for kw in keywords:
        if not kw or kw in seen:
            continue
        seen.add(kw)
        # Split by whitespace, escape each part, join with \s+ to match any internal whitespace
        parts = [re.escape(p) for p in kw.split() if p]
        if not parts:
            continue
        escaped = r'\s+'.join(parts)
        if re.search(r'[a-zA-Z]', kw):
            # Contains English letters → word-boundary matching + case-insensitive.
            # Boundary rule (mirrors the logic for any script):
            #   keyword starts with \w char → use \b (e.g. "Dell", "iPhone")
            #   keyword starts with non-\w → use (?<!\w) (e.g. ".NET")
            #   keyword ends with \w char → use \b (e.g. "Galaxy S24")
            #   keyword end with non-\w → use (?!\w) (e.g. "C#", "C++")
            left  = r'\b' if re.match(r'^\w', kw) else r'(?<!\w)'
            right = r'\b' if re.search(r'\w$', kw) else r'(?!\w)'
            pattern = re.compile(left + escaped + right, re.IGNORECASE)
        else:
            # No English letters (Chinese, Japanese Kana, Korean Hangul, Cyrillic…):
            # direct literal match without word boundaries.
            # CJK / Kana / Hangul text does not separate words with spaces, and
            # Korean/Cyrillic brands may have particles attached — substring match is the correct and intentional behaviour here.
            pattern = re.compile(escaped)
        compiled.append((kw, pattern))
    return compiled


def keyword_match_paragraph(paragraph: str, compiled_patterns: List[Tuple[str, re.Pattern]]) -> List[str]:
    """Check if a paragraph contains any keyword; return matched keywords.

    Primary path: regex \\b...\\b word-boundary matching (precise; avoids "i3" matching "i30").
    Fallback path: any_keyword_in handles slash/paren variants (e.g. "Alpha (a7/a9/a1 series)"
                   matches keyword "Alpha a9 series" via text_expanded).
    """
    matched = [kw for kw, pat in compiled_patterns if pat.search(paragraph)]
    # Fallback: any_keyword_in handles slash/paren expansion and ®™© stripping
    return matched or [kw for kw, _ in compiled_patterns if any_keyword_in(paragraph, [kw])]


def build_keywords_for_brand(brand_data: Dict) -> List[str]:
    """Build brand-level keywords from unified_brands structure (ordered, order-preserving dedup)."""
    seen: Set[str] = set()
    keywords: List[str] = []

    def _add(val: str) -> None:
        if val and val not in seen:
            seen.add(val)
            keywords.append(val)

    _add(brand_data.get('brand', ''))
    for alias in brand_data.get('brand_aliases', []):
        _add(alias)

    return keywords


def build_keywords_for_product(brand_name: str, product_data: Dict) -> List[str]:
    """Build product-level keywords from a product entry in unified_brands.

    Order: full_name → product_name → aliases.
    Note: brand_name is excluded — it is too broad and would pull in every paragraph mentioning the brand
    (e.g. "Nike" would match every paragraph on a Nike-focused page, severely diluting precision).
    """
    seen: Set[str] = set()
    keywords: List[str] = []

    def _add(val: str) -> None:
        if val and val not in seen:
            seen.add(val)
            keywords.append(val)

    product_name = product_data.get('product', '')
    # full_name first so the most specific match ranks highest
    if brand_name and product_name:
        _add(f"{brand_name} {product_name}")
    def _is_specific(name: str) -> bool:
        """Return True if name is specific enough to use as a standalone keyword.
        Rejects pure-digit strings (e.g. "18", "3", "165") which match any
        occurrence of that number and produce noisy, irrelevant paragraph matches.
        Short alphanumeric codes (e.g. "i3", "ZV", "R3") are kept because they
        are product-specific identifiers within their domain.
        """
        s = name.strip()
        return bool(s) and not s.isdigit()

    # Only add product_name alone when it's specific enough
    if product_name and _is_specific(product_name):
        _add(product_name)
    for alias in product_data.get('product_aliases', []):
        if alias and _is_specific(alias):
            _add(alias)

    return keywords


def extract_paragraphs_for_brand(
    paragraphs: List[str],
    brand_data: Dict,
    para_to_url: Optional[List[str]] = None,
) -> Dict:
    """Extract relevant paragraphs for a brand-only entity (paragraph-level matching; richer context)."""
    keywords = list(build_keywords_for_brand(brand_data))
    compiled_patterns = _compile_keyword_patterns(keywords)

    matched_paragraphs = []

    for idx, para in enumerate(paragraphs):
        matched_keywords = keyword_match_paragraph(para, compiled_patterns)
        if matched_keywords:
            entry: Dict = {
                "paragraph_idx": idx,
                "original_url": para_to_url[idx] if para_to_url and idx < len(para_to_url) else None,
                "text": para,
                "matched_keywords": matched_keywords,
            }
            matched_paragraphs.append(entry)

    return {
        "brand": brand_data.get('brand'),
        "product": None,
        "full_name": brand_data.get('brand'),
        "entity_type": "brand_only",
        "keywords": keywords,
        "mentioned_in_gemini": brand_data.get('mentioned_in_gemini', False),
        "mentioned_in_gemini_uncited_only": brand_data.get('mentioned_in_gemini_uncited_only', False),
        "mentioned_in_webpage": brand_data.get('mentioned_in_webpage', False),
        "gemini_brand_rank": brand_data.get('gemini_brand_rank'),
        "gemini_brand_rank_by_run": brand_data.get('gemini_brand_rank_by_run') or {},
        "gemini_product_rank": None,
        "gemini_product_rank_by_run": None,
        "n_cited": brand_data.get('n_cited'),
        "hit_rate": brand_data.get('hit_rate'),
        "matched_paragraphs": matched_paragraphs,
        "paragraph_count": len(matched_paragraphs)
    }


def extract_paragraphs_for_product(
    paragraphs: List[str],
    brand_name: str,
    product_data: Dict,
    gemini_brand_rank: Optional[int] = None,
    gemini_brand_rank_by_run: Optional[Dict] = None,
    para_to_url: Optional[List[str]] = None,
) -> Dict:
    """Extract relevant paragraphs for a single product (paragraph-level matching; richer context)."""
    keywords = list(build_keywords_for_product(brand_name, product_data))
    compiled_patterns = _compile_keyword_patterns(keywords)

    matched_paragraphs = []

    for idx, para in enumerate(paragraphs):
        matched_keywords = keyword_match_paragraph(para, compiled_patterns)
        if matched_keywords:
            entry: Dict = {
                "paragraph_idx": idx,
                "original_url": para_to_url[idx] if para_to_url and idx < len(para_to_url) else None,
                "text": para,
                "matched_keywords": matched_keywords,
            }
            matched_paragraphs.append(entry)

    product_name = product_data.get('product', '')
    full_name = f"{brand_name} {product_name}" if product_name else brand_name

    return {
        "brand": brand_name,
        "product": product_name,
        "full_name": full_name,
        "entity_type": "brand_product",
        "keywords": keywords,
        "mentioned_in_gemini": product_data.get('mentioned_in_gemini', False),
        "mentioned_in_gemini_uncited_only": product_data.get('mentioned_in_gemini_uncited_only', False),
        "mentioned_in_webpage": product_data.get('mentioned_in_webpage', False),
        "gemini_brand_rank": gemini_brand_rank,
        "gemini_brand_rank_by_run": gemini_brand_rank_by_run or {},
        "gemini_product_rank": product_data.get('gemini_product_rank'),
        "gemini_product_rank_by_run": product_data.get('gemini_product_rank_by_run') or {},
        "n_cited": product_data.get('n_cited'),
        "hit_rate": product_data.get('hit_rate'),
        "matched_paragraphs": matched_paragraphs,
        "paragraph_count": len(matched_paragraphs)
    }


def extract_sentences_for_brand(
    sentences: List[str],
    brand_data: Dict,
    sent_to_url: Optional[List[str]] = None,
) -> Dict:
    """Extract relevant sentences for a brand-only entity (sentence-level precise matching)."""
    keywords = list(build_keywords_for_brand(brand_data))
    compiled_patterns = _compile_keyword_patterns(keywords)

    matched_sentences = []

    for idx, sent in enumerate(sentences):
        matched_keywords = keyword_match_paragraph(sent, compiled_patterns)
        if matched_keywords:
            entry: Dict = {
                "sentence_idx": idx,
                "original_url": sent_to_url[idx] if sent_to_url and idx < len(sent_to_url) else None,
                "text": sent,
                "matched_keywords": matched_keywords,
            }
            matched_sentences.append(entry)

    return {
        "brand": brand_data.get('brand'),
        "product": None,
        "full_name": brand_data.get('brand'),
        "entity_type": "brand_only",
        "keywords": keywords,
        "mentioned_in_gemini": brand_data.get('mentioned_in_gemini', False),
        "mentioned_in_gemini_uncited_only": brand_data.get('mentioned_in_gemini_uncited_only', False),
        "mentioned_in_webpage": brand_data.get('mentioned_in_webpage', False),
        "gemini_brand_rank": brand_data.get('gemini_brand_rank'),
        "gemini_brand_rank_by_run": brand_data.get('gemini_brand_rank_by_run') or {},
        "gemini_product_rank": None,
        "gemini_product_rank_by_run": None,
        "n_cited": brand_data.get('n_cited'),
        "hit_rate": brand_data.get('hit_rate'),
        "matched_sentences": matched_sentences,
        "sentence_count": len(matched_sentences)
    }


def extract_sentences_for_product(
    sentences: List[str],
    brand_name: str,
    product_data: Dict,
    gemini_brand_rank: Optional[int] = None,
    gemini_brand_rank_by_run: Optional[Dict] = None,
    sent_to_url: Optional[List[str]] = None,
) -> Dict:
    """Extract relevant sentences for a single product (sentence-level precise matching)."""
    keywords = list(build_keywords_for_product(brand_name, product_data))
    compiled_patterns = _compile_keyword_patterns(keywords)

    matched_sentences = []

    for idx, sent in enumerate(sentences):
        matched_keywords = keyword_match_paragraph(sent, compiled_patterns)
        if matched_keywords:
            entry: Dict = {
                "sentence_idx": idx,
                "original_url": sent_to_url[idx] if sent_to_url and idx < len(sent_to_url) else None,
                "text": sent,
                "matched_keywords": matched_keywords,
            }
            matched_sentences.append(entry)

    product_name = product_data.get('product', '')
    full_name = f"{brand_name} {product_name}" if product_name else brand_name

    return {
        "brand": brand_name,
        "product": product_name,
        "full_name": full_name,
        "entity_type": "brand_product",
        "keywords": keywords,
        "mentioned_in_gemini": product_data.get('mentioned_in_gemini', False),
        "mentioned_in_gemini_uncited_only": product_data.get('mentioned_in_gemini_uncited_only', False),
        "mentioned_in_webpage": product_data.get('mentioned_in_webpage', False),
        "gemini_brand_rank": gemini_brand_rank,
        "gemini_brand_rank_by_run": gemini_brand_rank_by_run or {},
        "gemini_product_rank": product_data.get('gemini_product_rank'),
        "gemini_product_rank_by_run": product_data.get('gemini_product_rank_by_run') or {},
        "n_cited": product_data.get('n_cited'),
        "hit_rate": product_data.get('hit_rate'),
        "matched_sentences": matched_sentences,
        "sentence_count": len(matched_sentences)
    }


def _extract_from_entry(
    query_label: str,
    unified_brands: List[Dict],
    crawled_contents: List[Dict],
    statistics: Dict,
    granularity: str,
) -> Dict:
    """
    Run keyword-match extraction for a single (unified_brands, crawled_contents) data pair.
    Returns the extraction result dict (no file I/O).
    """
    print(f"\n    📝 Query: {query_label}")

    # Build paragraphs/sentences per URL so original_url can be tracked in matched entries
    paragraphs: List[str] = []
    para_to_url: List[str] = []
    sentences: List[str] = []
    sent_to_url: List[str] = []
    for item in crawled_contents:
        if item.get('success') and item.get('content') and item.get('content_validated', True):
            url = item.get('real_url', '') or ''
            item_paras = split_into_paragraphs(item['content'])
            paragraphs.extend(item_paras)
            para_to_url.extend([url] * len(item_paras))
            item_sents = split_into_sentences(item['content'])
            sentences.extend(item_sents)
            sent_to_url.extend([url] * len(item_sents))
    print(f"    📄 {len(paragraphs)} paragraphs / {len(sentences)} sentences (granularity: {granularity})")

    gemini_brands = [b for b in unified_brands if b.get('mentioned_in_gemini', False)]
    print(f"    🏷️ {len(unified_brands)} brands total, {len(gemini_brands)} mentioned in Gemini")

    extractions: List[Dict] = []
    skipped_products = 0

    for brand_data in gemini_brands:
        brand_name = brand_data.get('brand', '')
        products = brand_data.get('products', [])
        gemini_products = [p for p in products if p.get('mentioned_in_gemini', False)]

        if not gemini_products:
            if granularity == "sentence":
                res = extract_sentences_for_brand(sentences, brand_data, sent_to_url=sent_to_url)
                count, unit = res['sentence_count'], "sentences"
            else:
                res = extract_paragraphs_for_brand(paragraphs, brand_data, para_to_url=para_to_url)
                count, unit = res['paragraph_count'], "paragraphs"
            extractions.append(res)
            label = f"{res['full_name']} (brand_only)"
            print(
                f"      {'✅' if count > 0 else '⚠️'} {label}: {count} {unit}"
                if count > 0
                else f"      ⚠️ {label}: no matching {unit}"
            )
        else:
            skipped_products += len(products) - len(gemini_products)
            _gbr    = brand_data.get('gemini_brand_rank')
            _gbr_br = brand_data.get('gemini_brand_rank_by_run') or {}
            for product_data in gemini_products:
                if granularity == "sentence":
                    res = extract_sentences_for_product(
                        sentences, brand_name, product_data,
                        gemini_brand_rank=_gbr,
                        gemini_brand_rank_by_run=_gbr_br,
                        sent_to_url=sent_to_url,
                    )
                    count, unit = res['sentence_count'], "sentences"
                else:
                    res = extract_paragraphs_for_product(
                        paragraphs, brand_name, product_data,
                        gemini_brand_rank=_gbr,
                        gemini_brand_rank_by_run=_gbr_br,
                        para_to_url=para_to_url,
                    )
                    count, unit = res['paragraph_count'], "paragraphs"
                extractions.append(res)
                print(
                    f"      {'✅' if count > 0 else '⚠️'} {res['full_name']}: {count} {unit}"
                    if count > 0
                    else f"      ⚠️ {res['full_name']}: no matching {unit}"
                )

    if skipped_products > 0:
        print(f"    ⏭️ Skipped {skipped_products} products not mentioned in Gemini")

    # Sanity check: full_name must be unique within a query
    seen_fns: set = set()
    for ext in extractions:
        fn = ext.get('full_name', '')
        if fn in seen_fns:
            print(f"    ⚠️ [step5] duplicate full_name={fn!r}; step6 resume may incorrectly hit cache")
        seen_fns.add(fn)

    unit_key = "sentence_count" if granularity == "sentence" else "paragraph_count"
    return {
        "unified_brands": unified_brands,
        "brand_coverage_stats": statistics,
        "granularity": granularity,
        "total_paragraphs": len(paragraphs),
        "total_sentences": len(sentences),
        "extractions": extractions,
        "extraction_statistics": {
            "total_entities": len(extractions),
            "entities_with_matches": sum(1 for e in extractions if e.get(unit_key, 0) > 0),
            "total_matched_units": sum(e.get(unit_key, 0) for e in extractions),
        },
    }


def process_single_query(
    merged_file: Path,
    webpage_file: Path,
    output_dir: Path,
    granularity: str = "paragraph"
) -> Optional[str]:
    """Process a single file for paragraph extraction (auto-detect single/multi query)."""
    with open(merged_file, 'r', encoding='utf-8') as f:
        merged_data = json.load(f)
    with open(webpage_file, 'r', encoding='utf-8') as f:
        webpage_data = json.load(f)

    output_stem = merged_file.stem
    if output_stem.endswith('_brands_merged'):
        output_stem = output_stem[:-14]
    suffix = "sentences" if granularity == "sentence" else "paragraphs"
    output_file = output_dir / f"{output_stem}_{suffix}.json"

    queries_list    = merged_data.get("queries")  if isinstance(merged_data.get("queries"), list)  else None
    webpage_queries = webpage_data.get("queries") if isinstance(webpage_data.get("queries"), list) else None

    # If both have queries, counts must match; otherwise structure mismatch, abort
    if queries_list is not None and webpage_queries is not None:
        if len(queries_list) != len(webpage_queries):
            print(
                f"  ❌ Structure mismatch: step4b has {len(queries_list)} queries, "
                f"webpages file has {len(webpage_queries)}, skipping"
            )
            return None

    if queries_list is not None and len(queries_list) > 0:
        # ---- Multi-query path ----
        print(f"\n  📦 Multi-query: {merged_file.name} ({len(queries_list)} entries)")
        processed_queries: List[Dict] = []
        for idx, q in enumerate(queries_list):
            # Match crawled_contents for the corresponding query
            if webpage_queries and idx < len(webpage_queries):
                crawled = webpage_queries[idx].get("crawled_contents", [])
            else:
                crawled = webpage_data.get("crawled_contents", [])

            entry = _extract_from_entry(
                query_label=str(q.get("original_query", "")),
                unified_brands=q.get("unified_brands", []),
                crawled_contents=crawled,
                statistics=q.get("statistics", {}),
                granularity=granularity,
            )
            processed_queries.append({
                "original_query": q.get("original_query", ""),
                **entry,
            })

        output_data: Dict = {
            "category_unified_brands": merged_data.get("category_unified_brands", []),
            "category_statistics": merged_data.get("statistics", {}),
            "granularity": granularity,
            "queries": processed_queries,
        }
    else:
        # ---- single-query path (backward compatibility) ----
        entry = _extract_from_entry(
            query_label=str(merged_data.get("original_query", "")),
            unified_brands=merged_data.get("unified_brands", []),
            crawled_contents=webpage_data.get("crawled_contents", []),
            statistics=merged_data.get("statistics", {}),
            granularity=granularity,
        )
        output_data = {
            "original_query": merged_data.get("original_query", ""),
            **entry,
        }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"    💾 Saved to: {output_file.name}")
    return str(output_file)


def process_all_files(output_dir: str = OUTPUT_DIR, granularity: str = "paragraph") -> List[str]:
    """Process all files.
    
    Args:
        granularity: Matching granularity; "sentence" (more precise) or "paragraph" (richer context).
    """
    print("=" * 80)
    print(f"Step 5: Keyword-Match Extraction (granularity: {granularity}, based on Step4b unified_brands)")
    print("=" * 80)
    
    base_dir = Path(output_dir)
    if not base_dir.exists():
        print(f"❌ Output directory not found: {base_dir}")
        return []

    merged_files = list(base_dir.glob("*_brands_merged.json"))
    print(f"📊 Found {len(merged_files)} merged entity files\n")

    result_files = []
    for i, merged_file in enumerate(merged_files, 1):
        print(f"[{i}/{len(merged_files)}] Processing: {merged_file.name}")

        base_name = merged_file.stem.rsplit('_brands_merged', 1)[0]
        webpage_file = base_dir / f"{base_name}_webpages.json"

        if not webpage_file.exists():
            print(f"  ⚠️ Webpage file not found: {webpage_file.name}")
            continue

        output_file = process_single_query(merged_file, webpage_file, base_dir, granularity)
        if output_file:
            result_files.append(output_file)

    print("\n" + "=" * 80)
    print(f"Step 5 Complete! Processed {len(result_files)}/{len(merged_files)} files")
    print(f"Output directory: {base_dir}")
    print("=" * 80)
    


if __name__ == "__main__":
    process_all_files(granularity='paragraph') ### use paragraph-level (not sentence-level) text units

