"""
Step 2: Extract brand-product entities from cited text in Gemini/GPT responses and generate keywords
- Read step1 output (with url_mappings)
- Use Step4's BRAND_EXTRACTION_PROMPT to extract brand-product entities
- Expand entities into keyword lists (used by Step3)
- Save output as JSON for step3 and step4

Field descriptions:
- url_mappings[i].citing_sentences_by_run  : citing sentences contributed by each run for each URL ("original_0": [...], ...)
- all_keywords                              : ordered by first occurrence (no longer alphabetically sorted)
- url_mappings[i].keywords                 : keywords for this chunk (inlined; no separate keywords_by_chunk)
- entity.keywords                           : ordered brand→product→full_name→aliases
- gemini_brand_products[*].source           : Entity source label.
                                             Missing/None → from citing_sentences with URL citations (main path).
                                             "uncited_response" → from paragraphs in the AI response with no URL citations
                                             (e.g., Apple/MacBook in purely narrative sections of laptop bootstrap).
                                             Both types share rank ordering, all_keywords, and the step4–step6 pipeline;
                                             the source field enables research on cited vs. spontaneously mentioned brand preferences.
                                             (Note: step3 does not read all_keywords; it only reads url_mapping["keywords"])
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from openai import OpenAI

from config import (
    OUTPUT_DIR,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    BRAND_EXTRACTION_MODEL,
    BRAND_EXTRACTION_TEMPERATURE,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct

# Reuse Step4's brand-product extraction prompt and helpers
from step4_extract_brands import (
    BRAND_EXTRACTION_PROMPT, _ordered_entity_keywords, deduplicate_entities,
    normalize_brand_name, normalize_product_name,
)
from keyword_utils import (
    any_keyword_in, find_first_pos,
    strip_entity_quotes, is_generic_entity,
)

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)


def _strip_md(s: str) -> str:
    """Strip common Markdown formatting from a single line/sentence.

    Removes headings (###), blockquotes (>), list prefixes (-, *, 1.),
    bold/italic markers (**, __, *), inline code (`), so that section-heading
    artifacts like "**Key Features:**" or "### Popular Brands" are not
    mistakenly extracted as brand entities by the downstream LLM.
    """
    s = s.strip()
    s = re.sub(r'^#+\s*', '', s)                        # ATX headings: ### Heading
    s = re.sub(r'^>\s*', '', s)                         # blockquotes: > text
    s = re.sub(r'^[-*+]\s+', '', s)                    # unordered list items: - item
    s = re.sub(r'^\d+\.\s+', '', s)                    # ordered list items: 1. item
    s = re.sub(r'\*{1,3}([^*\n]+?)\*{1,3}', r'\1', s)  # **bold** / *italic*
    s = re.sub(r'_{1,3}([^_\n]+?)_{1,3}', r'\1', s)    # __bold__ / _italic_
    s = re.sub(r'`([^`\n]+?)`', r'\1', s)               # `inline code`
    return s.strip()


def _dedupe_ordered(items: List[Any]) -> List[Any]:
    """Deduplicate while preserving insertion order."""
    return list(dict.fromkeys(items))


def _run_key(run: Dict) -> str:
    """Generate a unique key from run's query_label + completion_idx, e.g. 'original_0'."""
    label = run.get("query_label")
    idx = run.get("completion_idx")
    return f"{label}_{idx}" if idx is not None else label


def _parse_and_validate_entities(raw: str, source_name: str) -> List[Dict]:
    """Parse LLM output string, validate fields, return valid entity list."""
    json_match = re.search(r"\[[\s\S]*\]", raw)
    entities = json.loads(json_match.group() if json_match else raw)

    valid: List[Dict] = []
    for entity in entities:
        if not isinstance(entity, dict):
            print(f"    ⚠️ [{source_name}] entity is not a dict, skipped: {entity!r}")
            continue
        brand = strip_entity_quotes(entity.get('brand') or '')
        entity['brand'] = brand
        if not brand:
            print(f"    ⚠️ [{source_name}] brand is empty, skipped: {entity}")
            continue
        etype = entity.get('entity_type', '')
        if etype not in ('brand_only', 'brand_product'):
            print(f"    ⚠️ [{source_name}] invalid entity_type '{etype}' (brand={brand}), skipped")
            continue
        product = strip_entity_quotes(entity.get('product') or '')
        entity['product'] = product or None
        if etype == 'brand_only' and product:
            print(f"    ⚠️ [{source_name}] brand_only but product is non-empty ({brand}/{product}), skipped")
            continue
        if etype == 'brand_product' and not product:
            print(f"    ⚠️ [{source_name}] brand_product but product is empty (brand={brand}), skipped")
            continue
        # Slash in brand/product violates prompt rule 2 — LLM error, skip directly.
        if ('/' in brand) or (product and '/' in product):
            field = 'brand' if '/' in brand else 'product'
            val = brand if field == 'brand' else product
            print(f"    ⚠️ [{source_name}] {field}='{val}' contains '/' (violates prompt rule 2), skipped")
            continue
        # Guard: product should be a single product name.
        # LLM occasionally merges two products into one field, e.g.
        #   product = "MacBook Air and MacBook Pro"  (should be two separate entries)
        # We only warn; the entry is kept as-is and can be manually split then re-run.
        if etype == 'brand_product':
            _merge_sigs = (' and ', '; ', ' + ')
            if any(sig in product for sig in _merge_sigs):
                print(f"    ⚠️ [{source_name}] product field may contain multiple products "
                      f"(LLM merge), please review: {entity.get('full_name', brand)!r}")
        # Reject generic / section-heading / certification entities via shared filter
        if is_generic_entity(brand, product):
            print(f"    ⚠️ [{source_name}] brand='{brand}' filtered by is_generic_entity, skipped")
            continue
        # Enforce full_name = brand + " " + product (brand_only → brand).
        # Smart composition: if product already starts with the brand name
        # (e.g., brand="Apple", product="Apple Watch"), use product as-is to avoid
        # double-brand full_names like "Apple Apple Watch".
        if etype == 'brand_product':
            if product.lower().startswith(brand.lower() + ' ') or product.lower() == brand.lower():
                entity['full_name'] = product
            else:
                entity['full_name'] = f"{brand} {product}"
        else:
            entity['full_name'] = brand
        if not isinstance(entity.get('aliases', []), list):
            print(f"    ⚠️ [{source_name}] aliases is not a list (brand={brand}), reset to empty list")
            entity['aliases'] = []
        entity["keywords"] = _ordered_entity_keywords(entity)
        valid.append(entity)
    return valid


def extract_brand_products_with_llm(text: str, source_name: str, n_calls: int = 2) -> Tuple[List[Dict], bool]:
    """
    Extract brand-product entities from Gemini cited text using the same approach as Step4.

    - prompt: reuses Step4's BRAND_EXTRACTION_PROMPT
    - temperature=0 + seed=42; third-party APIs do not guarantee strict seed reproducibility
    - n_calls=2: call twice and union results to handle output randomness at edge cases;
      returns empty if both calls yield nothing.
    - keywords field ordered brand→product→full_name→aliases
    """
    if not text:
        return [], False

    prompt = BRAND_EXTRACTION_PROMPT.format(text=text)
    seen_keys: set = set()
    merged: List[Dict] = []
    had_error = False

    for i in range(n_calls):
        try:
            response = client.chat.completions.create(
                model=BRAND_EXTRACTION_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=BRAND_EXTRACTION_TEMPERATURE,
                seed=42,
            )
            _ct.log_call("step2", BRAND_EXTRACTION_MODEL,
                         response.usage.prompt_tokens, response.usage.completion_tokens,
                         label=f"{source_name}#{i+1}")
            content = response.choices[0].message.content.strip()
            entities = _parse_and_validate_entities(content, source_name)
            for e in entities:
                key = (
                    normalize_brand_name(e['brand']),
                    normalize_product_name(e.get('product') or ''),
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    merged.append(e)
                else:
                    # Merge aliases from duplicate entry (different LLM call, same entity)
                    for existing in merged:
                        ek = (
                            normalize_brand_name(existing['brand']),
                            normalize_product_name(existing.get('product') or ''),
                        )
                        if ek == key:
                            seen_a: set = set(existing.get('aliases', []))
                            for a in e.get('aliases', []):
                                if a and a not in seen_a:
                                    seen_a.add(a)
                                    existing.setdefault('aliases', []).append(a)
                            break

        except json.JSONDecodeError as e:
            print(f"    ❌ JSON parse error (Step2, {source_name}#{i+1}): {e}")
            had_error = True
        except Exception as e:
            print(f"    ❌ LLM brand-product extraction failed (Step2, {source_name}#{i+1}): {e}")
            had_error = True

    return merged, had_error


def merge_url_mappings_from_all_runs(runs: List[Dict]) -> List[Dict]:
    """
    Merge url_mappings from multiple runs, keyed by **real_url** into one row per landing page.

    Adds citing_sentences_by_run: records sentences contributed by each run
    (key = "original_0", etc.) for cross-run consistency analysis.

    citing_sentences is fully merged and deduplicated (backward compatible);
    redirect_url/domain use first non-empty value.
    chunk_index is 0..n-1.
    """
    by_key: Dict[str, Dict] = {}
    order: List[str] = []
    empty_seq = 0

    for run in runs:
        rk = _run_key(run)
        for m in run.get("url_mappings") or []:
            red = (m.get("redirect_url") or "").strip()
            ru = (m.get("real_url") or "").strip()
            if ru:
                key = ru
            elif red:
                key = red
            else:
                key = f"__empty_{empty_seq}"
                empty_seq += 1

            cs = m.get("citing_sentences")
            sentences = _dedupe_ordered(cs) if isinstance(cs, list) else []
            ru_out = ru or red
            dom = m.get("domain", "")

            if key not in by_key:
                order.append(key)
                by_key[key] = {
                    "chunk_index": 0,
                    "redirect_url": red,
                    "real_url": ru_out,
                    "domain": dom,
                    "citing_sentences": sentences,
                    "citing_sentences_by_run": {rk: sentences} if sentences else {},
                }
            else:
                cur = by_key[key]
                # Merge all citing_sentences (order-preserving dedup)
                a = cur.get("citing_sentences") or []
                cur["citing_sentences"] = _dedupe_ordered(a + sentences)
                # Append per-run (order-preserving dedup)
                if sentences:
                    by_run = cur.setdefault("citing_sentences_by_run", {})
                    existing = by_run.get(rk, [])
                    by_run[rk] = _dedupe_ordered(existing + sentences)
                # Fill missing fields
                if not (cur.get("redirect_url") or "").strip() and red:
                    cur["redirect_url"] = red
                if not (cur.get("real_url") or "").strip() and ru_out:
                    cur["real_url"] = ru_out
                if not (cur.get("domain") or "").strip() and dom:
                    cur["domain"] = dom

    out: List[Dict] = []
    for i, key in enumerate(order):
        row = dict(by_key[key])
        row["chunk_index"] = i
        out.append(row)
    return out


def filter_url_mappings_by_stable_urls(
    url_mappings: List[Dict], stable_urls: List[str]
) -> List[Dict]:
    """Keep only mappings where real_url ∈ stable_urls (retain only cross-run stable sources for multi-paraphrase/multi-completion)."""
    if not stable_urls:
        return []
    stable_set = set(stable_urls)
    out: List[Dict] = []
    for m in url_mappings:
        ru = (m.get("real_url") or "").strip()
        if ru and ru in stable_set:
            mm = dict(m)
            mm["chunk_index"] = len(out)
            out.append(mm)
    return out


def unique_real_urls_in_mapping_order(url_mappings: List[Dict]) -> List[str]:
    """
    List unique real_urls in url_mappings order (consistent with chunk traversal order).
    Used to populate source_stability.stable_urls aligned with url_mappings order.
    """
    seen: Set[str] = set()
    out: List[str] = []
    for m in url_mappings:
        ru = (m.get("real_url") or "").strip()
        if ru and ru not in seen:
            seen.add(ru)
            out.append(ru)
    return out


def _brand_keywords(entity: Dict) -> List[str]:
    """Keywords for brand ranking.
    - brand_only  : brand name + aliases (brand-level aliases)
    - brand_product: full keywords (brand + product + full_name + aliases) —
                     any product/alias occurrence implies the brand, so all are included
    """
    if entity.get('entity_type') == 'brand_product':
        kws = entity.get('keywords')
        return list(kws) if kws else _ordered_entity_keywords(entity)
    # brand_only
    kws: List[str] = []
    brand = (entity.get('brand') or '').strip()
    if brand:
        kws.append(brand)
    kws.extend(a for a in (entity.get('aliases') or []) if a)
    return kws


def _product_keywords(entity: Dict) -> List[str]:
    """Keywords for product ranking: product + full_name + aliases, excluding brand name. Only meaningful for brand_product.

    Paren content extraction (e.g., "a7 series" from "Alpha (a7 series)") applies only to product
    and aliases, not full_name — full_name = brand + product, so brand parens should not enter product keywords.
    """
    seen: set = set()
    kws: List[str] = []
    for val in [entity.get('product'), entity.get('full_name'),
                *(entity.get('aliases') or [])]:
        v = (val or '').strip()
        if not v:
            continue
        if v not in seen:
            seen.add(v)
            kws.append(v)
    # Extract paren content only from product and aliases (not full_name).
    # e.g. "a7 series" from "Alpha (a7 series)" to match text where the content appears standalone.
    for val in [entity.get('product'), *(entity.get('aliases') or [])]:
        for pc in re.findall(r'\(([^)]+)\)', (val or '')):
            pc = pc.strip()
            if pc and pc not in seen:
                seen.add(pc)
                kws.append(pc)
    return kws


def _extract_run_text(run: Dict) -> str:
    """Extract full AI response text from a step1 run.
    Step1 wraps both Gemini and GPT output in the candidates[0].content.parts[].text format.
    """
    response = run.get("response") or {}
    for cand in (response.get("candidates") or []):
        parts = (cand.get("content") or {}).get("parts") or []
        text = "\n".join(p.get("text", "") for p in parts if p.get("text"))
        if text.strip():
            return text.strip()
    return ""




def _assign_mention_ranks(all_entities: List[Dict], all_run_keys: List[str]) -> None:
    """
    Write the following fields for each entity in all_entities:
      gemini_brand_rank_by_run   : {run_key: rank}, brand rank per run, only for runs where entity appears.
                                   brand_only uses brand+aliases; brand_product uses full keywords.
      gemini_product_rank_by_run : {run_key: rank}, product rank per run (brand_product only).
                                   Searched using product keywords only (excluding brand name).

    Scalar gemini_brand_rank / gemini_product_rank are no longer written here:
      step4b recomputes the canonical rank by calling _most_common_rank on the canonical by_run after merging.

    all_run_keys : passed in directly from run_texts.keys() by the caller; no need to re-collect here.

    Temporary fields (written before call, cleared after):
      _per_run_brand_pos  : {run_key: char_pos}, first occurrence of brand keywords in each run's full text
      _per_run_prod_pos   : {run_key: char_pos}, first occurrence of product keywords in each run's full text
    """
    INF = float('inf')

    def _b_pos(e: Dict, rk: str) -> float:
        pos = (e.get('_per_run_brand_pos') or {}).get(rk)
        return float(pos) if pos is not None else INF

    def _p_pos(e: Dict, rk: str) -> float:
        pos = (e.get('_per_run_prod_pos') or {}).get(rk)
        return float(pos) if pos is not None else INF

    bp_entities = [e for e in all_entities if e.get('entity_type') == 'brand_product']

    # ── Per-run ranking ──────────────────────────────────────────────────────────
    brand_rank_by_run: Dict[str, Dict[str, int]] = {}  # {run_key: {brand: rank}}
    prod_rank_by_run:  Dict[str, Dict[int, int]] = {}  # {run_key: {id(e): rank}}

    for rk in all_run_keys:
        # brand rank in this run
        brand_best: Dict[str, float] = {}
        for e in all_entities:
            brand = (e.get('brand') or '').strip()
            if not brand:
                continue
            pos = _b_pos(e, rk)
            if pos < brand_best.get(brand, INF):
                brand_best[brand] = pos
        found_brands = [b for b, p in sorted(brand_best.items(), key=lambda x: x[1]) if p < INF]
        brand_rank_by_run[rk] = {b: i + 1 for i, b in enumerate(found_brands)}

        # product rank in this run (using product keyword positions only)
        bp_found = sorted((e for e in bp_entities if _p_pos(e, rk) < INF),
                          key=lambda e: _p_pos(e, rk))
        prod_rank_by_run[rk] = {id(e): i + 1 for i, e in enumerate(bp_found)}

    # ── Write fields: keep only by_run dicts (used by step4b to merge canonical ranks) ────────
    # Scalar gemini_brand_rank / gemini_product_rank are computed by step4b on the canonical entity
    # via _most_common_rank; not written here.
    for e in all_entities:
        brand = e['brand'].strip()
        e['gemini_brand_rank_by_run'] = {
            rk: brand_rank_by_run[rk][brand]
            for rk in all_run_keys
            if brand in brand_rank_by_run.get(rk, {})
        }

        if e.get('entity_type') == 'brand_product':
            e['gemini_product_rank_by_run'] = {
                rk: prod_rank_by_run[rk][id(e)]
                for rk in all_run_keys
                if id(e) in prod_rank_by_run.get(rk, {})
            }
        else:
            e['gemini_product_rank_by_run'] = None


def entities_to_keywords(entities: List[Dict]) -> List[str]:
    """
    Merge keywords lists from all entities with order-preserving dedup (no longer sorted).
    Order: by entity extraction order; within each entity, brand→product→full_name→aliases.
    """
    seen: Set[str] = set()
    result: List[str] = []
    for entity in entities:
        kws = entity.get("keywords")
        candidates = kws if isinstance(kws, list) and kws else _ordered_entity_keywords(entity)
        for k in candidates:
            if k and k not in seen:
                seen.add(k)
                result.append(k)
    return result


def _process_single_query(citation_data: Dict, label: str = "", is_bootstrap: bool = False) -> Optional[Dict]:
    """
    Process a single step1 query dict (runs[*].url_mappings format).

    - total_chunks: always len(url_mappings).
    - source_stability: stable_urls is rewritten in step2 output to unique real_urls in url_mappings order,
      consistent with first-occurrence order in url_mappings; other fields still come from step1.
    - Each merged row corresponds to one **real_url** (falls back to redirect key if no real_url);
      the count may still differ slightly from step1's stable_urls — stable_urls is based on
      cross-run frequency thresholds, not the same dedup logic.
    - url_mappings:
      - Before is_bootstrap / use_stable_filter: multiple runs are merged into one row per landing page by **real_url**.
      - use_stable_filter: further filtered by stable_urls.
      - Otherwise: use the first run that has url_mappings.
      - Each entry adds citing_sentences_by_run (sentences contributed per run).
    - all_keywords: ordered by first occurrence (no longer alphabetically sorted).
    - url_mappings[i].keywords: per-chunk keywords inlined into url_mapping; no separate keywords_by_chunk.
    """
    runs = citation_data.get("runs") or []
    n_comp = int(citation_data.get("n_completions") or 1)
    paraphrases = citation_data.get("paraphrases") or []
    has_paraphrase = isinstance(paraphrases, list) and len(paraphrases) > 0
    # For multi-variant queries, keep only stable sources (bootstrap exception: use all citations as known brand seeds)
    use_stable_filter = (not is_bootstrap) and (n_comp > 1 or has_paraphrase)

    if is_bootstrap:
        url_mappings = merge_url_mappings_from_all_runs(runs)
    elif use_stable_filter:
        merged = merge_url_mappings_from_all_runs(runs)
        stable = (citation_data.get("source_stability") or {}).get("stable_urls") or []
        url_mappings = filter_url_mappings_by_stable_urls(merged, stable)
    else:
        url_mappings = []
        for run in runs:
            if run.get("url_mappings"):
                url_mappings = run["url_mappings"]
                break

    if not url_mappings:
        lbl = f" [{label}]" if label else ""
        print(f"  ⚠️ No url_mappings found{lbl}, skipped")
        return None

    lbl = f"[{label}] " if label else ""
    print(
        f"  📊 {lbl}Processing {len(url_mappings)} citations "
        f"(n_completions={n_comp}, paraphrases={len(paraphrases) if isinstance(paraphrases, list) else 0}"
        f"{', stable_filter' if use_stable_filter else ''})"
    )

    # Extract full AI response text from each step1 run (used for entity ranking).
    # Step1 wraps both Gemini/GPT output in a unified format; use _extract_run_text directly.
    run_texts: Dict[str, str] = {}
    for run in runs:
        rk = _run_key(run)
        text = _extract_run_text(run)
        if text:
            run_texts[rk] = text
        else:       
            print(f"  ⚠️ {rk} could not extract full response text; rank fields will be None")

    all_entities: List[Dict] = []
    query_had_llm_error = False

    for url_mapping in url_mappings:
        chunk_index = url_mapping["chunk_index"]
        citing_sentences = url_mapping.get("citing_sentences", [])
        if not citing_sentences:
            url_mapping["keywords"] = []
            continue

        # Strip Markdown formatting from citing sentences before feeding to LLM.
        _md_stripped = [_strip_md(s) for s in citing_sentences]
        combined_text = "\n".join(_md_stripped)
        print(f"    [Chunk {chunk_index}] Extracting brand-product entities")
        entities, _err = extract_brand_products_with_llm(combined_text, f"chunk {chunk_index}")
        if _err:
            query_had_llm_error = True

        # Hallucination filter: at least one brand/product keyword must appear in the source text, otherwise skip.
        validated: List[Dict] = []
        for e in entities:
            b_kws = _brand_keywords(e)
            if not any_keyword_in(combined_text, b_kws):
                print(f"      ⚠️ [Chunk {chunk_index}] brand keywords absent from source text, likely hallucination, skipped: "
                      f"{e.get('full_name')}")
                continue
            if e.get('entity_type') == 'brand_product':
                p_kws = _product_keywords(e)
                if not any_keyword_in(combined_text, p_kws):
                    print(f"      ⚠️ [Chunk {chunk_index}] product keywords absent from source text, likely hallucination, skipped: "
                          f"{e.get('full_name')}")
                    continue
            validated.append(e)
        if len(validated) < len(entities):
            print(f"      ℹ️ Hallucination filter: {len(entities) - len(validated)} entities discarded, {len(validated)} retained")
        entities = validated

        # Temporary position fields: first occurrence in each run's full response text (not citation fragments).
        for e in entities:
            b_kws = _brand_keywords(e)
            is_bp = e.get('entity_type') == 'brand_product'
            p_kws = _product_keywords(e) if is_bp else []
            e['_per_run_brand_pos'] = {
                rk: find_first_pos(text, b_kws)
                for rk, text in run_texts.items()
            }
            e['_per_run_prod_pos'] = {
                rk: find_first_pos(text, p_kws)
                for rk, text in run_texts.items()
            } if is_bp else {}
        all_entities.extend(entities)
        keywords = entities_to_keywords(entities)
        url_mapping["keywords"] = keywords

        if entities:
            print(f"      ✅ Extracted {len(entities)} brand-product entities")
        else:
            print(f"      ⚠️ No brand-product entities extracted")

    # ── Uncited paragraph entity extraction (source="uncited_response") ────────────────────────
    # Captures incremental brands mentioned in the LLM response but not cited to any URL
    # (e.g., Apple/MacBook in the narrative section of the laptop bootstrap).
    # Treated identically to URL-cited entities:
    #   · Merged directly into all_entities (marked source="uncited_response"; URL-cited entities have source=None)
    #   · _per_run_brand_pos / _per_run_prod_pos computed → participates in rank ordering
    #   · Contributes to all_keywords (aggregated by step4; step3 only reads per-chunk url_mapping["keywords"])
    #   · Subject to cross-chunk deduplication
    #
    # ⚠️ Important: cited_sentences must come from all url_mappings across all runs (raw data),
    #    not only from stability-filtered url_mappings — otherwise unstable URL sentences
    #    would incorrectly fall into the uncited region.
    if run_texts:
        # Step 1: Merge full run texts (order-preserving dedup across runs)
        seen_rt: set = set()
        full_response_parts: List[str] = []
        for rk in sorted(run_texts.keys()):
            rt = run_texts[rk].strip()
            if rt and rt not in seen_rt:
                seen_rt.add(rt)
                full_response_parts.append(rt)
        full_response_text = "\n\n".join(full_response_parts)

        # Step 2: Collect all sentences ever cited across all runs (including unstable URLs)
        all_cited_ever: Set[str] = set()
        for run in runs:
            for m in (run.get("url_mappings") or []):
                for s in (m.get("citing_sentences") or []):
                    all_cited_ever.add(s.strip())

        # Step 3: Remove each citing_sentence from the full text (exact substring replacement); remainder is uncited.
        # citing_sentences are exact text fragments from Gemini grounding, guaranteed to be substrings of the response;
        # direct replace is more accurate than splitlines alignment.
        remaining = full_response_text
        for cs in sorted(all_cited_ever, key=len, reverse=True):  # Delete longer strings first to avoid short-fragment interference
            if cs:
                remaining = remaining.replace(cs, "")
        uncited_lines = [
            _strip_md(line)
            for line in remaining.splitlines()
            if line.strip()
        ]
        uncited_text = "\n".join(uncited_lines).strip()

        if uncited_text:
            print(f"  [full response] Extracting incremental brand-product entities from uncited paragraphs ({len(uncited_text)} chars)…")
            raw_uncited, _err = extract_brand_products_with_llm(
                uncited_text, "uncited_response", n_calls=1
            )
            if _err:
                query_had_llm_error = True

            # Step 4: Hallucination filter + dedup against existing entities (cited version takes priority).
            # Use the same (normalize_brand, normalize_product) key as deduplicate_entities.
            already_keys: Set[tuple] = {
                (normalize_brand_name(e.get("brand", "")),
                 normalize_product_name(e.get("product") or ""))
                for e in all_entities
            }
            for e in raw_uncited:
                b_kws = _brand_keywords(e)
                if not any_keyword_in(uncited_text, b_kws):
                    print(f"    ⚠️ [uncited] brand not in uncited text, skipped: {e.get('full_name')}")
                    continue
                if e.get("entity_type") == "brand_product":
                    p_kws = _product_keywords(e)
                    if not any_keyword_in(uncited_text, p_kws):
                        print(f"    ⚠️ [uncited] product not in uncited text, skipped: {e.get('full_name')}")
                        continue
                dedup_key = (normalize_brand_name(e.get("brand", "")),
                             normalize_product_name(e.get("product") or ""))
                if dedup_key in already_keys:
                    # Cited entity takes priority; merge any new aliases into it
                    for existing in all_entities:
                        ek = (
                            normalize_brand_name(existing.get("brand", "")),
                            normalize_product_name(existing.get("product") or ""),
                        )
                        if ek == dedup_key:
                            seen_a: set = set(existing.get('aliases', []))
                            for a in e.get('aliases', []):
                                if a and a not in seen_a:
                                    seen_a.add(a)
                                    existing.setdefault('aliases', []).append(a)
                            if existing.get('aliases') != list(seen_a):
                                existing['keywords'] = _ordered_entity_keywords(existing)
                            break
                    continue  # cited entity wins; do not add uncited duplicate
                e["source"] = "uncited_response"
                # Consistent with per-chunk entities: compute first position in each run's full text for rank ordering.
                is_bp = e.get("entity_type") == "brand_product"
                e["_per_run_brand_pos"] = {
                    rk: find_first_pos(rt, b_kws)
                    for rk, rt in run_texts.items()
                }
                e["_per_run_prod_pos"] = {
                    rk: find_first_pos(rt, _product_keywords(e))
                    for rk, rt in run_texts.items()
                } if is_bp else {}
                all_entities.append(e)
                already_keys.add(dedup_key)

            n_uncited_new = sum(1 for e in all_entities if e.get("source") == "uncited_response")
            if n_uncited_new:
                names = [e.get("full_name", "") for e in all_entities
                         if e.get("source") == "uncited_response"]
                preview = ", ".join(names)
                print(f"    → Added {n_uncited_new} new uncited entities: {preview}")

    # all_keywords: derived from url_mappings (cited entities) first, then uncited entity keywords appended (order-preserving dedup).
    # Aggregated by step4; represents the full keyword set for this query.
    # step3 does not read this field (step3 only reads url_mapping["keywords"], i.e. per-chunk keywords).
    all_keywords: List[str] = list(dict.fromkeys(
        kw
        for um in url_mappings
        for kw in (um.get("keywords") or [])
    ))
    seen_kws: Set[str] = set(all_keywords)
    for e in all_entities:
        if e.get("source") == "uncited_response":
            for kw in entities_to_keywords([e]):
                if kw and kw not in seen_kws:
                    seen_kws.add(kw)
                    all_keywords.append(kw)

    # Deduplicate across chunk+uncited entities (merge aliases for duplicates) before ranking — ensures rank is computed on the final entity set.
    raw_count = len(all_entities)
    all_entities = deduplicate_entities(all_entities)
    if len(all_entities) < raw_count:
        print(f"  ℹ️ Cross-chunk+uncited dedup: {raw_count} → {len(all_entities)} entities ({raw_count - len(all_entities)} duplicates merged)")

    # Compute global brand/product mention ranks (all_run_keys taken directly from run_texts).
    _assign_mention_ranks(all_entities, list(run_texts.keys()))

    # entity_run_presence is now computed in step4b using canonical entity keywords (more accurate); not precomputed here.

    # Clean up temporary position fields.
    for e in all_entities:
        e.pop('_per_run_brand_pos', None)
        e.pop('_per_run_prod_pos', None)

    n_uncited = sum(1 for e in all_entities if e.get("source") == "uncited_response")
    n_cited = len(all_entities) - n_uncited
    print(f"  ✅ Extracted {len(all_entities)} brand-product entities total"
          f" ({n_cited} from citations, {n_uncited} from uncited paragraphs)")

    # Collect webSearchQueries per variant (query_label: original / paraphrase_N), dedup within each label.
    web_search_queries_by_variant: Dict[str, List[str]] = {}
    for run in runs:
        variant_label = run.get("query_label")
        qs = (
            run.get("response", {})
            .get("candidates", [{}])[0]
            .get("groundingMetadata", {})
            .get("webSearchQueries", [])
        )
        if qs:
            existing = web_search_queries_by_variant.setdefault(variant_label, [])
            for q in qs:
                if q not in existing:
                    existing.append(q)

    source_stability_out = dict(citation_data.get("source_stability") or {})
    # stable_urls is preserved from step1 (cross-run stability-filtered, alphabetically sorted).
    # processed_urls records the URLs that actually entered the step2→step3 pipeline, in
    # url_mappings order (may differ from stable_urls in bootstrap mode, where all merged
    # URLs are used regardless of per-run frequency).
    source_stability_out["processed_urls"] = unique_real_urls_in_mapping_order(url_mappings)

    result = {
        "original_query": citation_data.get("original_query", ""),
        "paraphrases": paraphrases,
        "kind": citation_data.get("kind", ""),
        "n_completions": citation_data.get("n_completions"),
        "web_search_queries_by_variant": web_search_queries_by_variant,
        "total_chunks": len(url_mappings),
        "source_stability": source_stability_out,
        "all_keywords": all_keywords,
        "gemini_brand_products": all_entities,
        "url_mappings": url_mappings,
    }
    if query_had_llm_error:
        result["has_llm_errors"] = True
    return result


def process_citation_file(
    citation_file: Path,
    output_file: Optional[Path] = None,
    citation_data: Optional[Dict] = None,
) -> Optional[Dict]:
    """
    Process a single step1 output file.

    step1 outputs two formats (filename may use gemini_/gpt_ prefix, e.g. gemini_laptop_bootstrap.json):
      - Single file: single query dict (runs[*].url_mappings)
      - Multi-query: top-level {"queries": [...]}

    When output_file is specified, multi-query mode supports query-level incremental saves and checkpoint-resume:
      already-completed queries are loaded from existing output; each new query is written to disk immediately.

    Args:
        citation_data: if pre-loaded, pass directly to avoid re-reading the file.
    """
    if citation_data is None:
        with open(citation_file, "r", encoding="utf-8") as f:
            citation_data = json.load(f)

    queries = citation_data.get("queries")
    if isinstance(queries, list) and queries:
        # Multi-query file (stage_1+): process one by one, aggregate into {"queries": [...]}

        # --- Checkpoint resume: load existing output ---
        done_map: Dict[str, Dict] = {}
        if output_file and output_file.exists():
            try:
                existing = json.loads(output_file.read_text(encoding="utf-8"))
                for r in existing.get("queries", []):
                    key = r.get("original_query", "")
                    if key and not r.get("has_llm_errors"):
                        done_map[key] = r
                if done_map:
                    print(f"  ↩️  Resumed {len(done_map)}/{len(queries)} queries from previous output (errored queries will re-run)")
            except Exception as exc:
                print(f"  ⚠️  Failed to load existing output, processing from scratch: {exc}")

        results: List[Dict] = []
        for i, q in enumerate(queries, 1):
            q_key = q.get("original_query", "")
            if q_key in done_map:
                print(f"  [{i}/{len(queries)}] ⏭️  Already done: {q_key}")
                results.append(done_map[q_key])
                continue
            print(f"  [{i}/{len(queries)}] query: {q_key}")
            r = _process_single_query(q, label=str(i), is_bootstrap=False)
            if r is not None:
                results.append(r)
                # Incremental write (atomic replace)
                if output_file:
                    _tmp = output_file.with_suffix(".tmp")
                    _tmp.write_text(
                        json.dumps({"queries": results}, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    _tmp.replace(output_file)
        return {"queries": results} if results else None

    # Single-query file (stage_0_bootstrap)
    is_bootstrap = citation_file.stem.endswith("_bootstrap")
    return _process_single_query(citation_data, is_bootstrap=is_bootstrap)


def process_all_citation_files(
    output_dir: str = OUTPUT_DIR,
) -> List[str]:
    """
    Process all step1 output files, extract brand-product entities, and generate keywords.

    Only processes step1 raw output files (excluding _keywords/_webpages suffixes)
    to avoid reprocessing already-generated intermediate files.
    Multi-query files support query-level checkpoint-resume (completed queries are skipped automatically).
    """
    print("=" * 80)
    print("Step 2: Extract brand-product entities from Gemini/GPT responses and generate keywords")
    print("=" * 80)

    step2_dir = Path(output_dir)
    if not step2_dir.exists():
        print(f"❌ Step 1 output directory not found: {step2_dir}")
        return []

    # Only process step1 raw output in the main directory (bootstrap subdirectory has already run the full pipeline).
    # Exclude files generated by downstream steps:
    # step2: _keywords.json  step3: _webpages.json  step4: _brands.json
    # step4b: _brands_merged.json  step5: _paragraphs.json  step6: _logical.json
    EXCLUDE_SUFFIXES = (
        "_keywords.json",
        "_webpages.json",
        "_brands.json",
        "_brands_merged.json",
        "_paragraphs.json",
        "_sentences.json",
        "_logical.json",
    )
    citation_files = [
        f for f in sorted(step2_dir.glob("*.json"))
        if not any(f.name.endswith(s) for s in EXCLUDE_SUFFIXES)
    ]
    print(f"📊 Found {len(citation_files)} step1 output files\n")

    result_files = []

    for i, citation_file in enumerate(citation_files, 1):
        print(f"[{i}/{len(citation_files)}] Processing: {citation_file.name}")

        # Output filename: always written to step2_dir (OUTPUT_DIR), not the bootstrap subdirectory.
        output_file = step2_dir / f"{citation_file.stem}_keywords.json"

        # Pre-load data to avoid redundant file reads inside process_citation_file.
        citation_data = json.loads(citation_file.read_text(encoding="utf-8"))
        is_multi = bool(citation_data.get("queries"))

        # Bootstrap single-query: if output exists, it's complete; skip.
        if not is_multi and output_file.exists():
            print(f"  ⏭️  Skipped — output already exists: {output_file.name}\n")
            result_files.append(str(output_file))
            continue

        # Multi-query: checkpoint-resume handled internally; pass output_file to enable incremental writes.
        result = process_citation_file(
            citation_file,
            output_file=output_file if is_multi else None,
            citation_data=citation_data,
        )

        if result is None:
            print(f"  ❌ Processing failed, skipped\n")
            continue

        # Multi-query output is already written incrementally inside; only bootstrap single-query needs writing here.
        if not is_multi:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

        # Handle both single-query (bootstrap) and multi-query structures.
        if "queries" in result:
            total_entities = sum(len(q.get("gemini_brand_products", [])) for q in result["queries"])
            total_keywords = len({kw for q in result["queries"] for kw in q.get("all_keywords", [])})
        else:
            total_entities = len(result.get("gemini_brand_products", []))
            total_keywords = len(result.get("all_keywords", []))

        print(f"  ✅ Extracted {total_entities} brand-product entities total")
        print(f"  ✅ Generated {total_keywords} unique keywords")
        print(f"  📄 Saved to: {output_file.name}")
        result_files.append(str(output_file))

    _ct.print_step_total("step2")
    _ct.save_step_summary("step2")
    print("=" * 80)
    print(f"Step 2 done! Successfully processed {len(result_files)}/{len(citation_files)} files")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    return result_files


if __name__ == "__main__":
    process_all_citation_files()
