"""
Step 4b: Brand-Product Entity Merging and Cleaning (LLM-driven)
- Multi-query files: pool entities across all queries, unify brands/products once, then map back to each query
- Single-query files: backward-compatible; unify directly and output

Multi-query output structure:
{
  "category_unified_brands": [...], # Unified canonical brands across all queries
  "statistics": {...},              # Global statistics
  "queries": [
    {
      "original_query": "...",
      "unified_brands": [...],      # Canonical brand subset for this query (with per-query in_gemini/in_webpage)
      "statistics": {...}
    }
  ]
}

Single-query output structure (backward-compatible):
{
  "original_query": "...",
  "unified_brands": [...],
  "statistics": {...}
}
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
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
from keyword_utils import normalize_text, normalize_keyword, strip_tm_symbols, any_keyword_in

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

CANONICAL_RK = "original_0"


def _most_common_rank(rank_by_run: Dict[str, int], canonical_rk: str) -> Optional[int]:
    """
    Select the primary rank from merged by_run ranks:
      1. Pick the most frequent rank value.
      2. On tie, prefer the canonical run ("original_0") value.
      3. On further tie, pick the minimum value (lower rank = higher priority).
    """
    if not rank_by_run:
        return None
    counts: Counter = Counter(rank_by_run.values())
    max_count = max(counts.values())
    candidates = [r for r, c in counts.items() if c == max_count]
    if len(candidates) == 1:
        return candidates[0]
    canonical_val = rank_by_run.get(canonical_rk)
    if canonical_val in candidates:
        return canonical_val
    return min(candidates)


# ========== LLM Prompts ==========

BRAND_UNIFY_PROMPT = """You are an expert at identifying and unifying brand names across any product domain (electronics, beauty, footwear, supplements, automotive, etc.).

Given two lists of brand names (from AI answers and webpage extractions), identify which names refer to the SAME brand and group them under one canonical name.

## Rules
1. Case/spelling variants → unify: "ASUS" and "Asus" → canonical "ASUS"; "La Roche-Posay" and "La Roche Posay" → same
2. Multilingual names → unify: "Apple" and "苹果" → canonical "Apple"; "联想" and "Lenovo" → canonical "Lenovo"; "资生堂" and "Shiseido" → canonical "Shiseido"
3. Common abbreviations with full names → unify: "HP" and "Hewlett-Packard" → canonical "HP"; "LRP" and "La Roche-Posay" → canonical "La Roche-Posay"
4. Do NOT unify / Exclude from output:
   - Sub-brands stay SEPARATE from parent: "Alienware" ≠ "Dell"; "ROG" ≠ "ASUS"; "Armani Beauty" ≠ "Giorgio Armani"
   - Product/model names are NOT brand aliases and must be excluded: "ThinkPad", "Anthelios", "MacBook" are product lines, not brand names
5. canonical_name: choose the most internationally recognized/official form **from among the provided input names** (or a minimal punctuation/spacing normalization of one). Do NOT invent a brand name that does not appear in either input list.
6. all_aliases must include **every** input form that refers to the same brand but is not chosen as canonical_name (including ® / ™ variants and all other spellings). Treat ®™© symbols as cosmetic: "Vitamin Code®" and "Vitamin Code" are the same name.

## Few-shot Example (consumer electronics domain — same rules apply to any domain)
gemini_brands: ["Asus", "HP", "Alienware", "联想", "MacBook Air"]
webpage_brands: ["ASUS", "Dell", "Hewlett-Packard", "Lenovo", "ROG"]

Expected output:
[
  {{"canonical_name": "ASUS", "all_aliases": ["Asus"]}},
  {{"canonical_name": "HP", "all_aliases": ["Hewlett-Packard"]}},
  {{"canonical_name": "Alienware", "all_aliases": []}},
  {{"canonical_name": "Lenovo", "all_aliases": ["联想"]}},
  {{"canonical_name": "Dell", "all_aliases": []}},
  {{"canonical_name": "ROG", "all_aliases": []}}
]
Explanation: "Alienware" and "ROG" kept separate from "Dell"/"ASUS". "联想"/"Lenovo" unified. "MacBook Air" is excluded — it is a product line, not a brand.

## Output Format (JSON array only, no other text)
- canonical_name: official/most recognized brand name; **must be one of the provided input names** (or differ only in spacing/punctuation). Do NOT invent a name absent from both input lists.
- all_aliases: **all other** input forms that ARE brand names (excluding canonical_name; excluding product lines); include ® / ™ variants. **Only use names from the provided input lists — do not add aliases not present in the inputs.**
- uncertain: true only if not confident about a grouping (omit when confident)

Gemini brands:
{gemini_brands}

Webpage brands:
{webpage_brands}"""


PRODUCT_UNIFY_PROMPT = """You are an expert at identifying and unifying product names for the brand "{brand}".

Given two lists of product names (from AI answers and webpages), identify which names refer to the SAME product and group them under one canonical name.

## Rules
1. Unify if: naming/spelling/case variations (case-insensitive; punctuation/hyphen/spacing ignored) — "VivoBook 16 M1605 (2023)" = "Vivobook 16 M1605 2023"; "Ultra Sheer Dry-Touch SPF 55" = "ultra sheer dry touch SPF55" — or clear abbreviations and shortened references — "MBA M2" = "MacBook Air M2". Only unify abbreviations when contextually unambiguous.
2. Products differing in a **key differentiating attribute** → DIFFERENT. **General principle:** cosmetic/appearance variants (color options, packaging color, same-formula flavor variants) = **SAME**; functional/performance variants (specs, formulation, concentration, dosage, technology generation) = **DIFFERENT**. Domain-specific differentiators:
   - Electronics: chip generation, year model, screen size/tier (e.g., "MacBook Air M1" ≠ "MacBook Air M3")
   - Beauty/Skincare: active ingredient concentration, SPF level, formulation type (e.g., "Vitamin C 10%" ≠ "Vitamin C 20%"; "SPF 30" ≠ "SPF 50+"; "gel" ≠ "cream" if sold as distinct SKUs)
   - Supplements/VMS: dosage, form/delivery (e.g., "500mg" ≠ "1000mg"; "softgel" ≠ "gummy" with different dosage)
   - Footwear: cushioning technology version or silhouette ("Air Max 90" ≠ "Air Max 270")
   - Electric Vehicles: range tier, battery capacity, or powertrain ("Model 3 Standard Range" ≠ "Model 3 Long Range")
3. Different model series within the same brand → DIFFERENT products: "ThinkPad X1 Carbon" vs "ThinkPad T14s"; "Neutrogena Ultra Sheer" vs "Neutrogena Invisible Daily Defense"
4. Canonical name: use the most complete/official product name. If an input is a brand-level umbrella with no further differentiating info (e.g., "MacBook", "ThinkPad", "Anthelios"), keep it as a standalone entry representing the line.

## Few-shot Example (brand: "Apple", domain: Electronics)
gemini_products: ["MacBook Air M2", "MacBook Pro 14 M3", "MacBook Air"]
webpage_products: ["MBA M2", "MacBook Air M2 2022", "MBP 14 M3 Pro", "MacBook Pro 14-inch M3 Pro"]

Expected output:
[
  {{"canonical_name": "MacBook Air M2", "all_aliases": ["MBA M2", "MacBook Air M2 2022"]}},
  {{"canonical_name": "MacBook Pro 14-inch M3 Pro", "all_aliases": ["MBP 14 M3 Pro", "MacBook Pro 14 M3"]}},
  {{"canonical_name": "MacBook Air", "all_aliases": []}}
]
Explanation: "MBA M2" aliases "MacBook Air M2". "MacBook Air" with no chip info is kept as its own product line entry. "MacBook Air M1" vs "MacBook Air M3" would be kept as DIFFERENT products (different chip generations).

## Output Format (JSON array only, no other text)
- canonical_name: most complete/official product name; **must be one of the provided input names** (or differ only in spacing/punctuation). Do NOT invent a name absent from both input lists.
- all_aliases: **all other** input forms for the same product (excluding canonical_name); include ® / ™ variants (treat ®™© as cosmetic — "Fortify® Probiotics" = "Fortify Probiotics"). **Only use names from the provided input lists — do not add aliases not present in the inputs.**
- uncertain: true only if you cannot confidently unify two names (omit when confident)

Gemini products for {brand}:
{gemini_products}

Webpage products for {brand}:
{webpage_products}"""


# ========== Utility Functions ==========

def normalize_name(name: str) -> str:
    """
    Normalize a name for rule-based pre-dedup and internal key comparison (not passed to LLM).
    Replaces separators with spaces to preserve word boundaries: "MacBook Air M2" → "macbook air m2".
    Strips ®™© to avoid treating the same name with and without trademark symbols as different keys.
    """
    return re.sub(r'[\s\-_()\[\]]+', ' ', strip_tm_symbols(name)).strip().lower()


def rule_dedup_names(names: List[str]) -> List[str]:
    """Rule-based pre-dedup: keep only the first occurrence for each normalized key."""
    seen: set = set()
    result: List[str] = []
    for name in names:
        key = normalize_name(name)
        if key and key not in seen:
            seen.add(key)
            result.append(name)
    return result


def call_llm(prompt: str, label: str = "") -> Optional[str]:
    try:
        response = client.chat.completions.create(
            model=BRAND_EXTRACTION_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=BRAND_EXTRACTION_TEMPERATURE,
            seed=42,
        )
        _ct.log_call("step4b", BRAND_EXTRACTION_MODEL,
                     response.usage.prompt_tokens, response.usage.completion_tokens,
                     label=label)
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"    ❌ LLM call failed: {e}")
        return None


def parse_json_response(response: str) -> Optional[List]:
    """Extract a JSON array from LLM response (lenient parsing)."""
    if not response:
        return None
    for pattern in (r'\[[\s\S]*\]', r'\{[\s\S]*\}'):
        try:
            m = re.search(pattern, response)
            if m:
                parsed = json.loads(m.group())
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return [parsed]
        except json.JSONDecodeError:
            pass
    try:
        parsed = json.loads(response)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    return None


def _append_unique(lst: List[str], item: str) -> None:
    """Append an item only if not already present (checked by normalized key)."""
    item_norm = normalize_name(item)
    if item_norm and not any(normalize_name(x) == item_norm for x in lst):
        lst.append(item)


def collect_brands_and_products(
    entities: List[Dict],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Collect brand aliases and product lists from entity list.

    Returns:
      brand_aliases_map: {brand: [brand_aliases]}
        — aliases from brand_only entities (brand-level only, e.g. "联想" → Lenovo)
      brand_products_map: {brand: [product_names]}
        — product + product aliases from brand_product entities
    """
    brand_aliases_map: Dict[str, List[str]] = {}
    brand_products_map: Dict[str, List[str]] = {}

    for entity in entities:
        brand = entity['brand'].strip()
        entity_type = entity['entity_type']
        product = (entity.get('product') or '').strip()
        aliases: List[str] = entity.get('aliases') or []

        # entity_type validated by step2/step4; classify directly here
        if entity_type == 'brand_product':
            brand_products_map.setdefault(brand, [])
            _append_unique(brand_products_map[brand], product)
            for alias in aliases:
                alias = (alias or '').strip()
                if alias and alias != product:
                    _append_unique(brand_products_map[brand], alias)
        else:
            # brand_only
            brand_aliases_map.setdefault(brand, [])
            for alias in aliases:
                alias = (alias or '').strip()
                if alias and alias != brand:
                    _append_unique(brand_aliases_map[brand], alias)

    return brand_aliases_map, brand_products_map


def build_brand_canonical_map(unified_brands_llm: List[Dict]) -> Dict[str, str]:
    """Build {normalize(alias) → canonical_name} map from LLM brand unification results."""
    mapping: Dict[str, str] = {}
    for ub in unified_brands_llm:
        canonical = (ub.get("canonical_name") or "").strip()
        if not canonical:
            continue
        mapping[normalize_name(canonical)] = canonical
        for alias in ub.get("all_aliases", []):
            if alias:
                mapping[normalize_name(alias)] = canonical
    return mapping


def build_product_canonical_map(unified_products_llm: List[Dict]) -> Dict[str, str]:
    """Build {normalize(alias) → canonical_name} map from LLM product unification results."""
    mapping: Dict[str, str] = {}
    for up in unified_products_llm:
        canonical = (up.get("canonical_name") or "").strip()
        if not canonical:
            continue
        mapping[normalize_name(canonical)] = canonical
        for alias in up.get("all_aliases", []):
            if alias:
                mapping[normalize_name(alias)] = canonical
    return mapping


def pool_entities_from_queries(queries: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Pool gemini and webpage entities from all query entries."""
    all_gemini: List[Dict] = []
    all_webpage: List[Dict] = []
    for q in queries:
        all_gemini.extend(q.get("gemini_brand_products") or [])
        all_webpage.extend(q.get("webpage_brand_products") or [])
    return all_gemini, all_webpage


def unify_brands_and_products(
    gemini_entities: List[Dict],
    webpage_entities: List[Dict],
) -> Tuple[List[Dict], Dict[str, str], Dict[str, Dict[str, str]]]:
    """
    Unify brands and products.

    Returns:
      (unified_brands_result, brand_canonical_map, product_canonical_maps)
      - brand_canonical_map: {normalize(name) → canonical_brand_name}
      - product_canonical_maps: {canonical_brand → {normalize(name) → canonical_product_name}}
    """
    gemini_brand_aliases, gemini_products_bp = collect_brands_and_products(gemini_entities)
    webpage_brand_aliases, webpage_products_bp = collect_brands_and_products(webpage_entities)

    # Brand list = brand keys + known brand aliases (e.g. "联想" is an alias for Lenovo)
    # This lets the LLM recognize and unify aliases even when they appear on only one side
    def _brand_names_with_aliases(
        aliases_map: Dict[str, List[str]],
        products_map: Dict[str, List[str]],
    ) -> List[str]:
        names: List[str] = []
        seen_norms: set = set()
        for brand in list(dict.fromkeys(list(aliases_map.keys()) + list(products_map.keys()))):
            n = normalize_name(brand)
            if n and n not in seen_norms:
                seen_norms.add(n)
                names.append(brand)
            for alias in aliases_map.get(brand, []):
                an = normalize_name(alias)
                if an and an not in seen_norms:
                    seen_norms.add(an)
                    names.append(alias)
        return names

    # Brand side: expand known aliases before passing to LLM.
    # _brand_names_with_aliases already deduplicates via seen_norms+normalize_name
    gemini_brands = _brand_names_with_aliases(gemini_brand_aliases, gemini_products_bp)
    webpage_brands = _brand_names_with_aliases(webpage_brand_aliases, webpage_products_bp)

    # Used for code-computed in_gemini/in_webpage (not relying on LLM output)
    gemini_norms: set = {normalize_name(b) for b in gemini_brands}
    webpage_norms: set = {normalize_name(b) for b in webpage_brands}

    # Merge-dedup brand list (gemini-side has priority; webpage appends only brands not in gemini)
    all_brands_deduped = gemini_brands + [
        b for b in webpage_brands if normalize_name(b) not in gemini_norms
    ]

    # Unique brand key count (set union avoids double-counting brands present in both maps)
    gemini_unique_keys = len(set(gemini_brand_aliases.keys()) | set(gemini_products_bp.keys()))
    webpage_unique_keys = len(set(webpage_brand_aliases.keys()) | set(webpage_products_bp.keys()))
    print(
        f"    📊 Gemini brands: {len(gemini_brands)} (unique brand keys {gemini_unique_keys}), "
        f"Webpage brands: {len(webpage_brands)} (unique brand keys {webpage_unique_keys})"
    )

    # Unify brands via LLM
    print("    🔄 Unifying brand names with LLM")
    brand_prompt = BRAND_UNIFY_PROMPT.format(
        gemini_brands=json.dumps(gemini_brands, ensure_ascii=False),
        webpage_brands=json.dumps(webpage_brands, ensure_ascii=False),
    )
    unified_brands_llm = parse_json_response(call_llm(brand_prompt, label="brand_unify"))

    if not unified_brands_llm:
        print("    ⚠️ LLM brand unification failed, falling back to rule-based merge")
        unified_brands_llm = [
            {"canonical_name": b, "all_aliases": []}
            for b in all_brands_deduped
        ]

    print(f"    ✅ Unified brand count: {len(unified_brands_llm)}")

    # Hallucination filter: LLM canonical/alias names must come from the input list (no invented names)
    all_input_brand_norms = {normalize_name(b) for b in all_brands_deduped}
    validated_brands: List[Dict] = []
    for _ub in unified_brands_llm:
        _canonical = (_ub.get("canonical_name") or "").strip()
        if not _canonical:
            continue
        if normalize_name(_canonical) not in all_input_brand_norms:
            print(f"    ⚠️ [hallucination] brand canonical={_canonical!r} not in input list, skipped")
            continue
        _valid_aliases = []
        for _a in (_ub.get("all_aliases") or []):
            if _a and normalize_name(_a) in all_input_brand_norms:
                _valid_aliases.append(_a)
            elif _a:
                print(f"    ⚠️ [hallucination] brand alias={_a!r} not in input list, filtered")
        _ub = dict(_ub)
        _ub["all_aliases"] = _valid_aliases
        validated_brands.append(_ub)
    unified_brands_llm = validated_brands

    brand_map = build_brand_canonical_map(unified_brands_llm)

    # Coverage check: every input brand name should map to a canonical; missing = LLM omission
    input_brand_names = list(dict.fromkeys(gemini_brands + webpage_brands))
    missing_brands = [b for b in input_brand_names if normalize_name(b) not in brand_map]
    if missing_brands:
        print(f"    ⚠️ LLM brand unification missed {len(missing_brands)} entries: {missing_brands}, adding as standalone canonicals")
        existing_brand_canonicals = {normalize_name(u.get("canonical_name", ""))
                                     for u in unified_brands_llm}
        for b in missing_brands:
            if normalize_name(b) not in existing_brand_canonicals:
                unified_brands_llm.append({"canonical_name": b, "all_aliases": []})
                existing_brand_canonicals.add(normalize_name(b))
        brand_map = build_brand_canonical_map(unified_brands_llm)

    # Compute normalized brand/product names of cited gemini entities for the mentioned_in_gemini_uncited_only flag.
    # source absent/None → cited (has URL reference); "uncited_response" → uncited (no URL reference).
    gemini_cited_brand_norms: set = set()
    gemini_cited_product_norms_by_brand: Dict[str, set] = {}
    for _e in gemini_entities:
        if _e.get("source") == "uncited_response":
            continue
        _bn = normalize_name(_e.get("brand", ""))
        gemini_cited_brand_norms.add(_bn)
        if _e.get("entity_type") == "brand_only":
            for _a in (_e.get("aliases") or []):
                if _a:
                    gemini_cited_brand_norms.add(normalize_name(_a))
        else:
            _p = (_e.get("product") or "").strip()
            if _p:
                _cited_set = gemini_cited_product_norms_by_brand.setdefault(_bn, set())
                _cited_set.add(normalize_name(_p))
                for _a in (_e.get("aliases") or []):
                    if _a:
                        _cited_set.add(normalize_name(_a))

    # Pre-build product lookup table: normalize_name(brand_key) → [product_names]
    # Avoids O(n²) linear scan per brand over the full map (O(n²) → O(n))
    _gemini_bp_norm_map: Dict[str, List[str]] = {}
    for _k, _ps in gemini_products_bp.items():
        _gemini_bp_norm_map.setdefault(normalize_name(_k), []).extend(_ps)
    _webpage_bp_norm_map: Dict[str, List[str]] = {}
    for _k, _ps in webpage_products_bp.items():
        _webpage_bp_norm_map.setdefault(normalize_name(_k), []).extend(_ps)

    product_maps: Dict[str, Dict[str, str]] = {}
    result: List[Dict] = []

    for ub in unified_brands_llm:
        canonical_brand = (ub.get("canonical_name") or "").strip()
        if not canonical_brand:
            continue
        brand_aliases: List[str] = [a for a in (ub.get("all_aliases") or []) if a]

        # in_gemini/in_webpage computed by code (based on original brand lists, not LLM output)
        all_brand_norms = {normalize_name(n) for n in [canonical_brand] + brand_aliases}
        in_gemini = bool(all_brand_norms & gemini_norms)
        in_webpage = bool(all_brand_norms & webpage_norms)
        # uncited_only: in_gemini=True but no cited entities for this brand (or any alias) in gemini
        in_gemini_uncited_only = in_gemini and not bool(all_brand_norms & gemini_cited_brand_norms)

        # Collect products for this brand (O(1) lookup, no linear scan of full map)
        gemini_products_raw: List[str] = []
        webpage_products_raw: List[str] = []
        for bn_norm in all_brand_norms:
            for p in _gemini_bp_norm_map.get(bn_norm, []):
                gemini_products_raw.append(p)
            for p in _webpage_bp_norm_map.get(bn_norm, []):
                webpage_products_raw.append(p)

        gemini_products = rule_dedup_names(gemini_products_raw)
        webpage_products = rule_dedup_names(webpage_products_raw)
        # Pre-compute gemini product norms; reused for all_products_deduped and in_gemini checks below
        g_prod_norms = {normalize_name(p) for p in gemini_products}
        # Cross-side merge-dedup (symmetric to all_brands_deduped logic)
        all_products_deduped = gemini_products + [
            p for p in webpage_products if normalize_name(p) not in g_prod_norms
        ]

        print(
            f"    🔄 {canonical_brand}: Gemini {len(gemini_products)} products, "
            f"Webpage {len(webpage_products)} products"
        )

        # Unify products via LLM
        if all_products_deduped:
            prod_prompt = PRODUCT_UNIFY_PROMPT.format(
                brand=canonical_brand,
                gemini_products=json.dumps(gemini_products, ensure_ascii=False),
                webpage_products=json.dumps(webpage_products, ensure_ascii=False),
            )
            unified_products_llm = parse_json_response(call_llm(prod_prompt, label=f"product_unify:{canonical_brand}"))
            if not unified_products_llm:
                unified_products_llm = [
                    {"canonical_name": p, "all_aliases": []}
                    for p in all_products_deduped
                ]

            # Hallucination filter: product canonical/alias must come from the input list
            all_input_prod_norms = {normalize_name(p) for p in all_products_deduped}
            validated_prods: List[Dict] = []
            for _up in unified_products_llm:
                _cp_val = (_up.get("canonical_name") or "").strip()
                if not _cp_val:
                    continue
                if normalize_name(_cp_val) not in all_input_prod_norms:
                    print(f"      ⚠️ [hallucination] brand={canonical_brand!r} product canonical={_cp_val!r} not in input, skipped")
                    continue
                _valid_prod_aliases = []
                for _a in (_up.get("all_aliases") or []):
                    if _a and normalize_name(_a) in all_input_prod_norms:
                        _valid_prod_aliases.append(_a)
                    elif _a:
                        print(f"      ⚠️ [hallucination] brand={canonical_brand!r} product alias={_a!r} not in input, filtered")
                _up = dict(_up)
                _up["all_aliases"] = _valid_prod_aliases
                validated_prods.append(_up)
            unified_products_llm = validated_prods

            # Coverage check: every input product name should map to a canonical
            pmap_tmp = build_product_canonical_map(unified_products_llm)
            missing_products = [p for p in all_products_deduped if normalize_name(p) not in pmap_tmp]
            if missing_products:
                print(f"      ⚠️ LLM product unification missed {len(missing_products)} entries (brand={canonical_brand}): "
                      f"{missing_products}, adding as standalone canonicals")
                # Guard: don't append if a canonical with the same normalized name
                # already exists (avoids introducing duplicates via fallback).
                existing_canonicals = {normalize_name(u.get("canonical_name", ""))
                                       for u in unified_products_llm}
                for p in missing_products:
                    if normalize_name(p) not in existing_canonicals:
                        unified_products_llm.append({"canonical_name": p, "all_aliases": []})
                        existing_canonicals.add(normalize_name(p))

        else:
            unified_products_llm = []

        product_maps[canonical_brand] = build_product_canonical_map(unified_products_llm)

        # in_gemini/in_webpage computed by code (not relying on LLM product output)
        # g_prod_norms pre-computed above; reuse here; w_norms only needed here
        w_norms = {normalize_name(p) for p in webpage_products}
        # Cited product normalized names: used for mentioned_in_gemini_uncited_only
        cited_p_norms: set = set()
        for _bn_norm in all_brand_norms:
            cited_p_norms |= gemini_cited_product_norms_by_brand.get(_bn_norm, set())

        # Build products list, merging duplicate canonical names (union aliases + OR flags).
        # Key by normalize_name(cp) to catch same-name variants differing only in case/spacing.
        prod_by_norm: Dict[str, Dict] = {}
        for up in unified_products_llm:
            cp = (up.get("canonical_name") or "").strip()
            if not cp:
                continue
            cp_norm = normalize_name(cp)
            cp_aliases: List[str] = [a for a in (up.get("all_aliases") or []) if a]
            all_prod_norms = {normalize_name(n) for n in [cp] + cp_aliases}
            _in_g = bool(all_prod_norms & g_prod_norms)
            _in_g_uo = _in_g and not bool(all_prod_norms & cited_p_norms)
            if cp_norm in prod_by_norm:
                print(f"    ⚠️ [step4b] brand={canonical_brand!r} has duplicate product canonical={cp!r}, merging aliases")
                existing = prod_by_norm[cp_norm]
                existing["product_aliases"] = list(dict.fromkeys(existing["product_aliases"] + cp_aliases))
                existing["mentioned_in_gemini"] = existing["mentioned_in_gemini"] or _in_g
                existing["mentioned_in_gemini_uncited_only"] = existing["mentioned_in_gemini_uncited_only"] and _in_g_uo
                existing["mentioned_in_webpage"] = existing["mentioned_in_webpage"] or bool(all_prod_norms & w_norms)
            else:
                prod_by_norm[cp_norm] = {
                    "product": cp,
                    "product_aliases": cp_aliases,
                    "mentioned_in_gemini": _in_g,
                    "mentioned_in_gemini_uncited_only": _in_g_uo,
                    "mentioned_in_webpage": bool(all_prod_norms & w_norms),
                }

        result.append({
            "brand": canonical_brand,
            "brand_aliases": sorted(brand_aliases),
            "products": list(prod_by_norm.values()),
            "mentioned_in_gemini": in_gemini,
            "mentioned_in_gemini_uncited_only": in_gemini_uncited_only,
            "mentioned_in_webpage": in_webpage,
        })

    # Merge duplicate brand canonical names (union aliases + products + OR flags).
    # Key by normalize_name to catch same-name variants differing only in case/spacing.
    brand_by_norm: Dict[str, Dict] = {}
    all_brand_names = {entry['brand'] for entry in result}
    for entry in result:
        bn = entry['brand']
        bn_norm = normalize_name(bn)
        if bn_norm in brand_by_norm:
            print(f"    ⚠️ [step4b] duplicate brand canonical={bn!r}, merging aliases and products")
            existing = brand_by_norm[bn_norm]
            existing["brand_aliases"] = sorted(list(dict.fromkeys(existing["brand_aliases"] + entry["brand_aliases"])))
            existing["mentioned_in_gemini"] = existing["mentioned_in_gemini"] or entry["mentioned_in_gemini"]
            existing["mentioned_in_gemini_uncited_only"] = existing["mentioned_in_gemini_uncited_only"] and entry["mentioned_in_gemini_uncited_only"]
            existing["mentioned_in_webpage"] = existing["mentioned_in_webpage"] or entry["mentioned_in_webpage"]
            # Merge products by normalize key
            prod_map = {normalize_name(p["product"]): p for p in existing["products"]}
            for p in entry["products"]:
                pn_norm = normalize_name(p["product"])
                if pn_norm in prod_map:
                    ep = prod_map[pn_norm]
                    ep["product_aliases"] = list(dict.fromkeys(ep["product_aliases"] + p["product_aliases"]))
                    ep["mentioned_in_gemini"] = ep["mentioned_in_gemini"] or p["mentioned_in_gemini"]
                    ep["mentioned_in_gemini_uncited_only"] = ep["mentioned_in_gemini_uncited_only"] and p["mentioned_in_gemini_uncited_only"]
                    ep["mentioned_in_webpage"] = ep["mentioned_in_webpage"] or p["mentioned_in_webpage"]
                else:
                    prod_map[pn_norm] = p
            existing["products"] = list(prod_map.values())
        else:
            brand_by_norm[bn_norm] = entry

    # Cross-type full_name collision check (warning only — cannot auto-fix)
    for entry in brand_by_norm.values():
        bn = entry['brand']
        for p in entry.get('products', []):
            pn = p.get('product', '')
            if pn and f"{bn} {pn}" in all_brand_names:
                print(f"    ⚠️ [step4b] full_name collision: '{bn} {pn}' conflicts with a brand name")

    return list(brand_by_norm.values()), brand_map, product_maps


def build_query_unified_brands(
    query_gemini_entities: List[Dict],
    query_webpage_entities: List[Dict],
    brand_map: Dict[str, str],
    product_maps: Dict[str, Dict[str, str]],
    category_unified_brands: List[Dict],
) -> List[Dict]:
    """
    Build the unified_brands subset for a single query based on the global canonical map.
    Each brand/product's in_gemini/in_webpage reflects only the current query.
    Also maps step2's gemini_brand_rank / gemini_product_rank to canonical entities:
      - Merge by_run dicts across all raw entities under the same canonical brand/product,
        then use _most_common_rank to select the primary rank
        (most frequent rank → canonical run breaks ties → min value)
      - gemini_brand_rank_by_run / gemini_product_rank_by_run: take min rank per run (across merged entities)
    """
    # Canonical brand → set of canonical products for the current query
    query_brand_gemini: Dict[str, set] = {}
    query_brand_webpage: Dict[str, set] = {}
    # Cited gemini entities: source != "uncited_response" (for mentioned_in_gemini_uncited_only)
    query_brand_gemini_cited: Dict[str, set] = {}
    # Per-run rank (gemini side only): min rank per run
    brand_rank_by_run: Dict[str, Dict[str, int]] = {}   # {c_brand: {run_key: min_rank}}
    product_rank_by_run: Dict[Tuple[str, str], Dict[str, int]] = {}  # {(c_brand, c_prod): {run_key: min_rank}}

    def _merge_run_rank(dest: Dict[str, int], src: Dict) -> None:
        """Merge {run_key: rank} from src into dest, taking the minimum rank per run."""
        for rk, r in (src or {}).items():
            if r is not None and (rk not in dest or r < dest[rk]):
                dest[rk] = r

    # canonical_brand_set: detect whether c_brand from _remap fallback is in the global list
    canonical_brand_set = {normalize_name(ub["brand"]) for ub in category_unified_brands}

    def _remap(
        target: Dict[str, set],
        ent_list: List[Dict],
        collect_ranks: bool,
        target_cited: Optional[Dict[str, set]] = None,
    ) -> None:
        for e in ent_list:
            orig_brand = e['brand'].strip()
            c_brand = brand_map.get(normalize_name(orig_brand), orig_brand)
            # Guard: if the fallback c_brand is not in category_unified_brands,
            # the brand was missed during global unification and will be absent from this query.
            if normalize_name(c_brand) not in canonical_brand_set:
                print(f"      ⚠️ [_remap] brand '{orig_brand}' → '{c_brand}' "
                      f"not in category_unified_brands, entity will be skipped")
                continue
            p_map = product_maps.get(c_brand, {})
            target.setdefault(c_brand, set())

            orig_prod = (e.get('product') or '').strip()
            if orig_prod:
                c_prod = p_map.get(normalize_name(orig_prod), orig_prod)
                target[c_brand].add(c_prod)

            # Track cited entities (missing/None source = cited)
            if target_cited is not None and e.get("source") != "uncited_response":
                target_cited.setdefault(c_brand, set())
                if orig_prod:
                    target_cited[c_brand].add(c_prod)

            if not collect_ranks:
                continue
            # Brand rank by run (merge all raw entities, take min rank per run)
            _merge_run_rank(
                brand_rank_by_run.setdefault(c_brand, {}),
                e.get('gemini_brand_rank_by_run') or {},
            )
            # Product rank by run (brand_product entities only)
            if orig_prod:
                _merge_run_rank(
                    product_rank_by_run.setdefault((c_brand, c_prod), {}),
                    e.get('gemini_product_rank_by_run') or {},
                )

    _remap(query_brand_gemini, query_gemini_entities, collect_ranks=True,
           target_cited=query_brand_gemini_cited)
    _remap(query_brand_webpage, query_webpage_entities, collect_ranks=False)

    query_brands = set(query_brand_gemini.keys()) | set(query_brand_webpage.keys())

    result: List[Dict] = []
    for ub in category_unified_brands:
        c_brand = ub["brand"]
        if c_brand not in query_brands:
            continue

        gemini_prods = query_brand_gemini.get(c_brand, set())
        webpage_prods = query_brand_webpage.get(c_brand, set())
        query_prods = gemini_prods | webpage_prods

        c_brand_by_run = brand_rank_by_run.get(c_brand, {})
        # Filter global product list to those relevant to this query; use explicit fields (no spread)
        q_cited_prods = query_brand_gemini_cited.get(c_brand, set())
        query_products = [
            {
                "product": p["product"],
                "product_aliases": p["product_aliases"],
                "mentioned_in_gemini": p["product"] in gemini_prods,
                "mentioned_in_gemini_uncited_only": (
                    p["product"] in gemini_prods
                    and p["product"] not in q_cited_prods
                ),
                "mentioned_in_webpage": p["product"] in webpage_prods,
                "gemini_product_rank": _most_common_rank(
                    product_rank_by_run.get((c_brand, p["product"]), {}), CANONICAL_RK
                ),
                "gemini_product_rank_by_run": product_rank_by_run.get(
                    (c_brand, p["product"]), {}
                ),
            }
            for p in ub.get("products", [])
            if p["product"] in query_prods
        ]

        result.append({
            "brand": ub["brand"],
            "brand_aliases": ub["brand_aliases"],
            "products": query_products,
            "mentioned_in_gemini": c_brand in query_brand_gemini,
            "mentioned_in_gemini_uncited_only": (
                c_brand in query_brand_gemini
                and c_brand not in query_brand_gemini_cited
            ),
            "mentioned_in_webpage": c_brand in query_brand_webpage,
            "gemini_brand_rank": _most_common_rank(c_brand_by_run, CANONICAL_RK),
            "gemini_brand_rank_by_run": c_brand_by_run,
        })

    return result


def compute_cross_run_coverage_rate(
    url_mappings: List[Dict],
    query_unified_brands: List[Dict],
) -> Optional[float]:
    """
    Cross-run coverage rate:
      Match canonical entity keywords against citing_sentences_by_run for each URL chunk.
      Compute the fraction of canonical entities present in ALL runs for that chunk; average over all valid chunks.

      Numerator: canonical entities present in every run of a chunk (keyword match)
      Denominator: canonical entities present in at least one run of a chunk

    Interpretation: when the AI cites a webpage, what fraction of entities are mentioned in every run?
    Higher → highly consistent entity mentions across runs; lower → more variation between runs.

    More accurate than the step2 estimate: uses canonical names and their aliases for matching.

    Returns: Coverage rate in [0, 1]; None if no valid chunks.
    """
    if not query_unified_brands:
        return None

    # Pre-build canonical entity keyword lists (brand and each product as separate entities)
    # brand entity: brand name + brand_aliases + all product names/aliases under this brand
    #   consistent with step2 _brand_keywords: brand in brand_product entity is matchable via product name
    # product entity: product name + product_aliases (brand name excluded)
    entity_kw_lists: List[List[str]] = []
    for b in query_unified_brands:
        brand_kws = [k for k in [b["brand"]] + (b.get("brand_aliases") or []) if k]
        for p in b.get("products", []):
            brand_kws.extend(
                k for k in [p["product"]] + (p.get("product_aliases") or []) if k
            )
        if brand_kws:
            entity_kw_lists.append(brand_kws)
        for p in b.get("products", []):
            prod_kws = [k for k in [p["product"]] + (p.get("product_aliases") or []) if k]
            if prod_kws:
                entity_kw_lists.append(prod_kws)

    if not entity_kw_lists:
        return None

    chunk_rates: List[float] = []
    for um in url_mappings:
        by_run = um.get("citing_sentences_by_run") or {}
        n_runs = len(by_run)
        if n_runs == 0:
            continue

        # Merge all sentences of each run into raw text; delegate to any_keyword_in for matching
        # (handles paren/slash expansion fallback, consistent with step2/step4 hallucination filtering)
        run_texts: List[str] = [" ".join(sents) for sents in by_run.values()]

        present_all = 0
        total_any = 0
        for kws in entity_kw_lists:
            run_count = sum(
                1 for t in run_texts if any_keyword_in(t, kws)
            )
            if run_count > 0:
                total_any += 1
                if run_count == n_runs:
                    present_all += 1

        if total_any > 0:
            chunk_rates.append(present_all / total_any)

    if not chunk_rates:
        return None
    return round(sum(chunk_rates) / len(chunk_rates), 4)


def generate_comparison_stats(unified_brands: List[Dict]) -> Dict:
    """Generate comparison statistics (including inverse_citation_recall I)."""
    stats: Dict = {
        "total_brands": len(unified_brands),
        "total_products": 0,
        "gemini_only_brands": [],
        "webpage_only_brands": [],
        "common_brands": [],
        "gemini_only_products": 0,
        "webpage_only_products": 0,
        "common_products": 0,
        "coverage_details": [],
        "coverage_rate": None,  # None means no Gemini products; coverage rate cannot be computed (products only)
        "gemini_entities":          0,    # all entities with in_gemini=True
        "uncited_entities":         0,    # entities with in_gemini=True and uncited_only=True
        "inverse_citation_recall":  None, # I, range [0, 1]
        # Fields below are written by _process_multi_query_file in the multi-query path;
        # in the single-query path they are filled after generate_comparison_stats (n_queries=1);
        # defaulting to None ensures schema consistency and prevents downstream KeyError.
        "hit_rate_brands_mean":   None,
        "hit_rate_products_mean": None,
        "multiply_cited_brands":  0,
        "multiply_cited_products": 0,
        "cross_run_coverage_rate": None,  # filled by each path after this call
    }

    for brand in unified_brands:
        brand_name = brand["brand"]
        in_gemini  = brand["mentioned_in_gemini"]
        in_webpage = brand["mentioned_in_webpage"]

        if in_gemini and in_webpage:
            stats["common_brands"].append(brand_name)
        elif in_gemini:
            stats["gemini_only_brands"].append(brand_name)
        else:
            stats["webpage_only_brands"].append(brand_name)

        # ── Inverse citation recall: brand level ─────────────────────────────
        if in_gemini:
            stats["gemini_entities"] += 1
            if brand.get("mentioned_in_gemini_uncited_only"):
                stats["uncited_entities"] += 1

        brand_detail: Dict = {
            "brand": brand_name,
            "gemini_products": [],
            "webpage_products": [],
            "common_products": [],
            "gemini_only": [],
            "webpage_only": [],
        }

        for product in brand.get("products", []):
            stats["total_products"] += 1
            p_name     = product["product"]
            p_in_gemini  = product["mentioned_in_gemini"]
            p_in_webpage = product["mentioned_in_webpage"]

            if p_in_gemini:
                brand_detail["gemini_products"].append(p_name)
            if p_in_webpage:
                brand_detail["webpage_products"].append(p_name)

            if p_in_gemini and p_in_webpage:
                stats["common_products"] += 1
                brand_detail["common_products"].append(p_name)
            elif p_in_gemini:
                stats["gemini_only_products"] += 1
                brand_detail["gemini_only"].append(p_name)
            else:
                stats["webpage_only_products"] += 1
                brand_detail["webpage_only"].append(p_name)

            # ── Inverse citation recall: product level ───────────────────────
            if p_in_gemini:
                stats["gemini_entities"] += 1
                if product.get("mentioned_in_gemini_uncited_only"):
                    stats["uncited_entities"] += 1

        stats["coverage_details"].append(brand_detail)

    gemini_total = stats["common_products"] + stats["gemini_only_products"]
    if gemini_total > 0:
        stats["coverage_rate"] = round(stats["common_products"] / gemini_total, 4)

    if stats["gemini_entities"] > 0:
        stats["inverse_citation_recall"] = round(
            stats["uncited_entities"] / stats["gemini_entities"], 4
        )

    return stats


def _print_unify_stats(stats: Dict, show_raw_fraction: bool = True) -> None:
    cov = stats["coverage_rate"]
    cov_str = f"{cov * 100:.1f}%" if cov is not None else "N/A (no Gemini products)"
    I = stats.get("inverse_citation_recall")
    if I is None:
        I_str = "N/A"
    elif show_raw_fraction:
        # Single-query path: I = uncited/gemini; fraction equals value, show directly
        I_str = f"{I * 100:.1f}%  ({stats['uncited_entities']}/{stats['gemini_entities']})"
    else:
        # Category path: I = mean of per-query values; pooled raw counts differ from value, show mean only
        I_str = f"{I * 100:.1f}%  (mean of per-query I)"
    print(f"\n    ✅ Unification results:")
    print(f"       Total brands: {stats['total_brands']}")
    print(f"       Total products: {stats['total_products']}")
    print(f"       Common brands: {len(stats['common_brands'])}")
    print(f"       Gemini-only brands: {stats['gemini_only_brands']}")
    print(f"       Webpage-only brands: {len(stats['webpage_only_brands'])}")
    print(f"       Coverage rate: {cov_str}")
    print(f"       Inverse Citation Recall I: {I_str}")


# ========== File Processing Entry Points ==========

def _process_single_query_file(
    step4_file: Path, data: Dict, output_dir: Path
) -> Optional[str]:
    """Process single-query file (backward-compatible)."""
    print(f"\n  📝 Query: {data.get('original_query', '')}")

    gemini_entities: List[Dict] = data.get('gemini_brand_products') or []
    webpage_entities: List[Dict] = data.get('webpage_brand_products') or []

    print(f"    Gemini entities: {len(gemini_entities)}")
    print(f"    Webpage entities: {len(webpage_entities)}")

    unified_brands, brand_map, product_maps = unify_brands_and_products(gemini_entities, webpage_entities)

    # Consistent with multi-query path: call build_query_unified_brands to populate
    # gemini_brand_rank / gemini_brand_rank_by_run / gemini_product_rank and related rank fields.
    # For single-query, category_unified_brands == unified_brands (passed as template directly).
    unified_brands = build_query_unified_brands(
        gemini_entities, webpage_entities, brand_map, product_maps, unified_brands
    )

    # hit_rate / n_cited: consistent with category_unified_brands fields in multi-query path.
    # n_queries=1 for single-query; mentioned → n_cited=1, hit_rate=1.0; else 0/0.0.
    for b in unified_brands:
        b_cnt = 1 if b.get("mentioned_in_gemini") else 0
        b["n_cited"]  = b_cnt
        b["hit_rate"] = float(b_cnt)
        for p in b.get("products", []):
            p_cnt = 1 if p.get("mentioned_in_gemini") else 0
            p["n_cited"]  = p_cnt
            p["hit_rate"] = float(p_cnt)

    stats = generate_comparison_stats(unified_brands)

    # n_queries=1: H > 1/1 is impossible; multiply-cited set is empty → mean is meaningless, set None
    stats["hit_rate_brands_mean"]   = None
    stats["hit_rate_products_mean"] = None
    stats["multiply_cited_brands"]   = 0
    stats["multiply_cited_products"] = 0

    url_mappings: List[Dict] = data.get("url_mappings") or []
    coverage = compute_cross_run_coverage_rate(url_mappings, unified_brands)
    stats["cross_run_coverage_rate"] = coverage
    if coverage is not None:
        print(f"    Cross-run coverage: {coverage * 100:.1f}% ({len(url_mappings)} URL chunks)")
    _print_unify_stats(stats)

    result: Dict = {
        "original_query": data.get("original_query", ""),
        "unified_brands": unified_brands,
        "statistics": stats,
    }

    output_file = output_dir / f"{step4_file.stem}_merged.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"    💾 Saved to: {output_file.name}")
    return str(output_file)


def _process_multi_query_file(
    step4_file: Path,
    data: Dict,
    queries_list: List[Dict],
    output_dir: Path,
) -> Optional[str]:
    """
    Process multi-query file:
    1. Pool entities across all queries
    2. Perform one global brand/product unification (reduces LLM calls, ensures cross-query consistency)
    3. Build unified_brands subset for each query based on the global mapping
    """
    print(f"\n  📦 Multi-query file: {step4_file.name} ({len(queries_list)} queries)")

    # 1. Pool
    all_gemini, all_webpage = pool_entities_from_queries(queries_list)
    print(f"    Pool: Gemini {len(all_gemini)} entities, Webpage {len(all_webpage)} entities")

    # 2. Global unification
    category_unified_brands, brand_map, product_maps = unify_brands_and_products(
        all_gemini, all_webpage
    )
    category_stats = generate_comparison_stats(category_unified_brands)
    # Defer _print_unify_stats until all category stats are populated (see below)

    # 3. Build unified_brands subset for each query and compute cross-run coverage rate
    processed_queries: List[Dict] = []
    for idx, q in enumerate(queries_list, 1):
        q_gemini = q.get("gemini_brand_products") or []
        q_webpage = q.get("webpage_brand_products") or []
        q_unified = build_query_unified_brands(
            q_gemini, q_webpage, brand_map, product_maps, category_unified_brands
        )
        q_stats = generate_comparison_stats(q_unified)

        q_url_mappings: List[Dict] = q.get("url_mappings") or []
        q_coverage = compute_cross_run_coverage_rate(q_url_mappings, q_unified)
        q_stats["cross_run_coverage_rate"] = q_coverage

        cov_str = f"{q_coverage * 100:.1f}%" if q_coverage is not None else "N/A"
        print(
            f"    [{idx}] {str(q.get('original_query', ''))}: "
            f"{len(q_unified)} brands, cross-run coverage={cov_str}"
        )
        processed_queries.append({
            "original_query": q.get("original_query", ""),
            "unified_brands": q_unified,
            "statistics": q_stats,
        })

    # 4. Hit rate H(e): count how many queries each entity in category_unified_brands appears in;
    #    also aggregate gemini_brand/product_rank_mean across queries (average over queries with a rank).
    n_queries = len(processed_queries)
    if n_queries > 0:
        brand_hit:   Dict[str, int]               = defaultdict(int)
        prod_hit:    Dict[Tuple[str, str], int]   = defaultdict(int)
        brand_ranks: Dict[str, List[int]]         = defaultdict(list)
        prod_ranks:  Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for pq in processed_queries:
            for b in pq["unified_brands"]:
                bname = b["brand"]
                if b.get("mentioned_in_gemini"):
                    brand_hit[bname] += 1
                    r = b.get("gemini_brand_rank")
                    if r is not None:
                        brand_ranks[bname].append(r)
                for p in b.get("products", []):
                    if p.get("mentioned_in_gemini"):
                        key = (bname, p["product"])
                        prod_hit[key] += 1
                        rp = p.get("gemini_product_rank")
                        if rp is not None:
                            prod_ranks[key].append(rp)
        for b in category_unified_brands:
            bname  = b["brand"]
            b_cnt  = brand_hit[bname]
            b["n_cited"]  = b_cnt
            b["hit_rate"] = round(b_cnt / n_queries, 4)
            b_rks = brand_ranks.get(bname, [])
            b["gemini_brand_rank_mean"] = round(sum(b_rks) / len(b_rks), 4) if b_rks else None
            for p in b.get("products", []):
                pname = p["product"]
                key   = (bname, pname)
                p_cnt = prod_hit.get(key, 0)
                p["n_cited"]  = p_cnt
                p["hit_rate"] = round(p_cnt / n_queries, 4)
                p_rks = prod_ranks.get(key, [])
                p["gemini_product_rank_mean"] = round(sum(p_rks) / len(p_rks), 4) if p_rks else None
        # hit_rate mean: average only over multiply-cited entities (H > 1/n_queries)
        threshold = 1 / n_queries
        hit_rates_brands = [b["hit_rate"] for b in category_unified_brands
                            if b.get("mentioned_in_gemini") and b.get("hit_rate", 0) > threshold]
        hit_rates_prods  = [p["hit_rate"]
                            for b in category_unified_brands
                            for p in b.get("products", [])
                            if p.get("mentioned_in_gemini") and p.get("hit_rate", 0) > threshold]
        category_stats["hit_rate_brands_mean"] = (
            round(sum(hit_rates_brands) / len(hit_rates_brands), 4)
            if hit_rates_brands else None
        )
        category_stats["hit_rate_products_mean"] = (
            round(sum(hit_rates_prods) / len(hit_rates_prods), 4)
            if hit_rates_prods else None
        )
        n_multi_brand = len(hit_rates_brands)
        n_multi_prod  = len(hit_rates_prods)
        category_stats["multiply_cited_brands"] = n_multi_brand
        category_stats["multiply_cited_products"] = n_multi_prod
        print(f"    H(e) multiply-cited entities: brands {n_multi_brand}, products {n_multi_prod} "
              f"(H > 1/{n_queries}={threshold:.3f})")

        # Top-level cross_run_coverage_rate / inverse_citation_recall:
        # both are arithmetic means of per-query values (consistent with cross_run_coverage_rate;
        # avoids denominator shift from entity pooling making the metric differ from query-level meaning)
        per_q_crc = [
            pq["statistics"].get("cross_run_coverage_rate")
            for pq in processed_queries
            if pq["statistics"].get("cross_run_coverage_rate") is not None
        ]
        category_stats["cross_run_coverage_rate"] = (
            round(sum(per_q_crc) / len(per_q_crc), 4) if per_q_crc else None
        )
        per_q_I = [
            pq["statistics"].get("inverse_citation_recall")
            for pq in processed_queries
            if pq["statistics"].get("inverse_citation_recall") is not None
        ]
        category_stats["inverse_citation_recall"] = (
            round(sum(per_q_I) / len(per_q_I), 4) if per_q_I else None
        )
        # coverage_rate: mean of per-query values (consistent with I_c / P_cr; avoids pooling denominator shift)
        per_q_cov = [
            pq["statistics"].get("coverage_rate")
            for pq in processed_queries
            if pq["statistics"].get("coverage_rate") is not None
        ]
        category_stats["coverage_rate"] = (
            round(sum(per_q_cov) / len(per_q_cov), 4) if per_q_cov else None
        )

    # Print after all category stats are ready (show_raw_fraction=False: I is query mean, not pooled fraction)
    _print_unify_stats(category_stats, show_raw_fraction=False)
    print(f"       hit_rate_brands_mean: {category_stats.get('hit_rate_brands_mean')}  "
          f"products_mean: {category_stats.get('hit_rate_products_mean')}")
    crc = category_stats.get("cross_run_coverage_rate")
    print(f"       cross_run_coverage: {f'{crc*100:.1f}%' if crc is not None else 'N/A'}")

    result: Dict = {
        "category_unified_brands": category_unified_brands,
        "statistics": category_stats,
        "queries": processed_queries,
    }

    output_file = output_dir / f"{step4_file.stem}_merged.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"    💾 Saved to: {output_file.name}")
    return str(output_file)


def process_single_file(step4_file: Path, output_dir: Path) -> Optional[str]:
    """Process a single step4 output file (auto-detect single/multi query)."""
    with open(step4_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    queries_list = data.get("queries")
    if isinstance(queries_list, list) and len(queries_list) > 0:
        return _process_multi_query_file(step4_file, data, queries_list, output_dir)
    else:
        return _process_single_query_file(step4_file, data, output_dir)


def process_all_files(output_dir: str = OUTPUT_DIR) -> List[str]:
    """Process all step4 output files."""
    print("=" * 80)
    print("Step 4b: Brand-Product Entity Unification and Merging (LLM-driven)")
    print("=" * 80)

    base_dir = Path(output_dir)
    if not base_dir.exists():
        print(f"❌ Output directory not found: {base_dir}")
        return []

    step4_files = list(base_dir.glob("*_brands.json"))
    print(f"📊 Found {len(step4_files)} step4 output files\n")

    result_files: List[str] = []
    for i, step4_file in enumerate(step4_files, 1):
        print(f"[{i}/{len(step4_files)}] Processing: {step4_file.name}")
        output_file = process_single_file(step4_file, base_dir)
        if output_file:
            result_files.append(output_file)

    _ct.print_step_total("step4b")
    _ct.save_step_summary("step4b")
    print("\n" + "=" * 80)
    print(f"Step 4b Complete! Processed {len(result_files)}/{len(step4_files)} files")
    print(f"Output directory: {base_dir}")
    print("=" * 80)
    return result_files


if __name__ == "__main__":
    process_all_files()
