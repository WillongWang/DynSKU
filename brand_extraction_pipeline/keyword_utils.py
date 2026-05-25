"""
Unified keyword-matching utilities + brand entity filter:
- All steps involving keyword substring matching (step2/3/4/4b/5/6) should use this module
  to avoid whitespace-mismatch issues.
- step5 uses regex \b word-boundary as primary match; any_keyword_in with slash/paren expansion
  serves as fallback (complementary).
- Example: "MacBook Pro" matches in "macbook  pro" (double space), "macbook\npro" (newline),
  "macbook\tpro" (tab).
- Brand entity filter constants and validation functions are defined here, shared by step2/step4
  to avoid duplicate maintenance.

Core idea:
  Normalize whitespace in both keyword and text (any whitespace sequence → single space),
  then do lowercase substring match.
  This is not regex matching — it preprocesses both strings to avoid the overhead of building
  a regex each time.
"""

import re
from typing import List, Optional

_WS_RE = re.compile(r'\s+')
# Strip trademark symbols (®™©) before is_generic_entity comparisons — avoids maintaining multiple versions
_TM_RE = re.compile(r'[®™©]')
# Parenthesized form "PREFIX (A/B/C) [trailing]": parentheses as natural delimiters; no word-count limit on prefix or trailing
_PAREN_SLASH_RE = re.compile(r'(\w+(?:\s+\w+)*)\s*\(([^)]+/[^)]+)\)((?:\s+\w+)*)')
# Bare-slash form "PREFIX WORD/WORD [trailing]" (no parentheses): prefix and suffix capped at 0-3 words to prevent greedy consumption
_BARE_SLASH_RE = re.compile(r'(\w+(?:\s+\w+){0,3})\s+(\w+(?:/\w+)+)((?:\s+\w+){0,3})')

# ---------------------------------------------------------------------------
# Brand entity filter: shared constants + validation (used by step2 / step4; avoid redefining in each step)
# ---------------------------------------------------------------------------
# Single English word — can never be a standalone brand name.
# Rule: list singular/base form only; plurals handled automatically by _check_word_set().
# Exceptions: fixed abbreviations (ev/pc/tv/vms/spf etc.), uncountable nouns, invariant words.
GENERIC_BRAND_SINGLE_WORDS: frozenset = frozenset({
    # Generic object/system nouns
    'device', 'product', 'model', 'system', 'gadget',
    'unit', 'item', 'thing', 'tool', 'brand', 'choice',
    'software', 'hardware', 'platform', 'service', 'solution',
    # Webpage / Markdown section-heading single-word artifacts
    'feature', 'spec', 'specification', 'highlight',
    'verdict', 'summary', 'conclusion', 'rating',
    # Product-category abbreviations
    'ev', 'pc', 'tv', 'vms',
    # Product category nouns — only include terms that are unambiguous generics as standalone brands.
    # Footwear nouns (shoe/sneaker/boot) intentionally excluded from SINGLE_WORDS: "Boots" is a real pharmacy brand.
    # 'sneaker' and 'boot' remain in TAIL_WORDS; 'shoe' removed from TAIL_WORDS — "Xero Shoes" is a real brand.
    'laptop', 'notebook', 'phone', 'smartphone', 'tablet', 'computer',
    'camera', 'earphone', 'earbud', 'headphone', 'headset',
    'watch', 'smartwatch', 'wearable',
    'sunscreen', 'supplement', 'vitamin', 'mineral', 'probiotic',
    'vehicle', 'car', 'monitor',
    # VMS / health ingredient nouns (uncountable — no plural needed)
    'omega', 'collagen', 'biotin', 'melatonin', 'multivitamin', 'coq10', 'spf', 'formula',
    # Shoe feature descriptors occasionally extracted as brands
    'traction', 'durability', 'cushioning', 'stability', 'grip',
    # Descriptive / participial words
    'formulated', 'fortified', 'enhanced', 'advanced', 'optimized',
    # Generic sport / activity noun
    'sport',
    # Sensor/accessory type
    'optical',
    # Wireless / connectivity technology standards
    'bluetooth', 'wifi', 'nfc', 'usb',
    # Network generation standards
    '5g', '4g', 'lte',
    # Navigation standard
    'gps',
    # Display panel technologies
    'oled', 'amoled', 'qled', 'lcd', 'hdr',
    # Operating systems / software platforms
    'android', 'ios', 'windows', 'macos', 'linux', 'chromeos',
    # Audio codec / audio processing standards (not earphone/speaker brands)
    'aptx',
    # Charging protocol technology names (not phone brands)
    'supervooc', 'airvooc', 'vooc', 'hyperos',
    # Qualcomm chip platform (Snapdragon Sound / model variants are in GENERIC_FULL_NAME_EXACT)
    'snapdragon',
    # Camera-specific technology type descriptors (not brands)
    'mirrorless', 'dslr', 'slr', 'chromebook',
    # Beauty / skincare product category nouns (brightening essence / sunscreen domains)
    # Note: 'essence' intentionally excluded — "Essence" is a real cosmetics brand;
    # its multi-word forms (e.g. "Brightening Essence") are caught via TAIL_WORDS.
    'serum', 'toner', 'moisturizer', 'lotion', 'cream', 'cleanser', 'primer', 'mask',
    # Standalone certification / dietary-label adjectives (multi-word forms already in TAIL_WORDS)
    'certified', 'approved', 'tested', 'verified', 'compliant',
    'halal', 'kosher', 'vegan', 'organic',
    # Wearable / smartwatch OS names (analogous to 'android'/'ios')
    'wearos', 'watchos', 'tizen',
})

# If the last word of a multi-word brand name is in this set, treat it as a category/section heading, not a real brand.
# Rule: list singular/base form only; plurals handled automatically by _check_word_set().
# Exceptions: 'series' (same singular/plural form), prepositions/adverbs (for/if/now), uncountable nouns.
GENERIC_BRAND_TAIL_WORDS: frozenset = frozenset({
    # Product category nouns
    'laptop', 'notebook', 'phone', 'smartphone', 'tablet', 'computer',
    'camera', 'earphone', 'earbud', 'headphone', 'headset',
    'watch', 'smartwatch', 'wearable',
    'sneaker', 'boot',
    # Note: 'shoe' removed from TAIL_WORDS — "Xero Shoes" is a real brand; standalone "Shoe/Shoes" is uncommon as brand.
    'sunscreen', 'vitamin', 'probiotic',
    # Note: 'supplement' removed from TAIL_WORDS — "Bulk Supplements"/"Ancestral Supplements" are real brands.
    # Standalone "Supplement" is still filtered via SINGLE_WORDS.
    # Note: 'mineral' intentionally excluded from TAIL_WORDS —
    # "Bare Minerals" (bareMinerals) and "Trace Minerals" are real brands.
    # Standalone "Mineral" is still filtered via SINGLE_WORDS.
    'vehicle', 'car', 'ev', 'tv', 'monitor',
    # Generic list / collection nouns
    # Note: 'choice' removed from TAIL_WORDS — "Paula's Choice"/"Physician's Choice" are real brands; standalone "Choice" still in SINGLE_WORDS.
    # "Jordan Brand"/"Curry Brand" → "Jordan"/"Curry" are extracted as canonical forms, so 'brand' stays to also block "Top Brand"/"Budget Brand" etc.
    'brand', 'product', 'option', 'pick', 'recommendation',
    # Structure / market nouns
    'market', 'industry', 'segment', 'tier', 'category', 'type', 'class',
    'series',  # same singular and plural form
    'overview', 'comparison', 'guide', 'section', 'list',
    # Section-heading tail words (webpage / Markdown artifacts)
    # Note: 'sport' removed from TAIL_WORDS — "NOW Sports" is a real supplement sub-brand;
    # "Informed Sport" and "NSF Certified for Sport" are handled via GENERIC_FULL_NAME_EXACT.
    'for', 'if', 'now', 'bestseller',
    'feature', 'spec', 'specification', 'highlight',
    'takeaway', 'difference', 'verdict', 'review', 'rating',
    # Domain-specific tail words observed in practice
    'line', 'scenario', 'habit', 'infrastructure', 'mode', 'strap',
    'factor', 'usage', 'value', 'overall', 'budget', 'premium',
    # Product variant / type descriptors
    # Note: 'formula' removed — "Amazing Formulas" is a real supplement brand; standalone "Formula" still in SINGLE_WORDS.
    'edition',
    # Certification-status adjectives (no plural form)
    'certified', 'approved', 'tested', 'verified', 'compliant',
    # Beauty / skincare product category nouns
    # ('essence' included here for multi-word tail; excluded from SINGLE_WORDS — Essence is a real brand)
    'serum', 'essence', 'toner', 'moisturizer', 'lotion', 'cream', 'cleanser', 'primer', 'mask', 'oil',
    # Camera / computing technology type terms
    'mirrorless', 'dslr', 'slr', 'chromebook',
    # Generic descriptors also useful at tail position
    'model', 'item', 'pc', 'organic',
    # EV / vehicle body types and fitness-tracker terms
    'suv', 'sedan', 'truck', 'crossover', 'range', 'tracker',
})

# Certification / regulatory body abbreviations — LLM sometimes extracts these as brand entities from health/supplement content.
KNOWN_CERT_ABBREVS: frozenset = frozenset({
    'NSF', 'FDA', 'USP', 'GMP', 'EPA', 'FCC', 'CE', 'UL', 'ISO',
    'EFSA', 'USDA', 'EWG', 'PETA', 'COSMOS', 'ECOCERT',
    'CPSC', 'WHO', 'CDC', 'NIH', 'OSHA', 'REACH',
    'TGA',   # Australia Therapeutic Goods Administration
    'WADA',  # World Anti-Doping Agency (sports supplement domain)
    'ASTM',  # American Society for Testing and Materials
    'ANSI',  # American National Standards Institute
})

# Exact-match domain-specific phrases (all lowercase; ®™© stripped before comparison).
# Principle: only include phrases not already covered by TAIL_WORDS / SINGLE_WORDS / KNOWN_CERT_ABBREVS.
# Common section headings ("Key Features", "Our Picks" etc.) are already intercepted by TAIL_WORDS.
GENERIC_FULL_NAME_EXACT: frozenset = frozenset({
    # Section headings whose tail word is NOT already in TAIL_WORDS
    # (phrases whose tail IS in TAIL_WORDS are already caught before this check and need not be listed)
    "don't buy",
    # VMS certification full names not covered by KNOWN_CERT_ABBREVS
    # (now that 'sport' is no longer in TAIL_WORDS, these must be listed explicitly)
    'nsf international',
    'informed choice',
    'informed sport',
    'nsf certified for sport',
    'therapeutic goods administration',  # 'tga' abbreviated form already in KNOWN_CERT_ABBREVS
    # VMS / health ingredient compound names
    # ('fish oil' removed: tail word 'oil' is already in TAIL_WORDS)
    'omega-3', 'omega-3s', 'omega 3', 'omega 3s',
    'vitamin d', 'vitamin d3', 'vitamin c', 'vitamin b12', 'vitamin k',
    'vitamin e', 'vitamin a', 'vitamin b', 'vitamin b6',
    'coenzyme q10', 'hyaluronic acid', 'folic acid',
    # VMS product-line names that LLM sometimes extracts as standalone brands
    # (correct form: brand="Garden of Life", product="Vitamin Code")
    'vitamin code', 'vitamin code raw',
    # Chemical formula / compound names that are not brands
    'nad+', 'nad',
    # Sunscreen active ingredient / chemical filter names
    'zinc oxide', 'titanium dioxide', 'avobenzone', 'homosalate',
    'octisalate', 'octocrylene', 'oxybenzone', 'octinoxate',
    'tinosorb s', 'tinosorb m', 'mexoryl sx', 'mexoryl xl',
    # Sunscreen descriptor (not a brand)
    'broad spectrum',
    # Cultural/origin labels
    'k-beauty', 'j-beauty', 'indie beauty', 'clean beauty', 'luxury beauty',
    # Camera sensor type / standard (not brands)
    'micro four thirds', 'full frame', 'aps-c', 'aps c',
    # Earphone feature descriptors (not brands)
    'noise cancelling', 'noise canceling', 'active noise cancellation',
    # Chipset model descriptors (not brands, unless text is primarily about Qualcomm)
    'snapdragon 8 elite', 'snapdragon 8 gen 3', 'snapdragon 8 gen 2',
    # Audio / visual processing technologies that appear as brand_only extractions
    'dolby atmos', 'dolby vision', 'dolby audio',
    'snapdragon sound',
    # aptX codec variants (aptX alone is in SINGLE_WORDS; multi-word variants listed here)
    'aptx adaptive', 'aptx hd', 'aptx ll', 'aptx lossless',
    # Resale / marketplace names that LLM sometimes extracts as shoe brands
    'stockx', 'goat',
    # Review / test websites that LLM sometimes extracts as shoe brands from uncited citations
    'runrepeat', 'weartesters', 'the hoops geek',
})


def _check_word_set(word: str, word_set: frozenset) -> bool:
    """Check set membership, automatically handling common English plural forms (set only needs singular/base form).

    Check order (avoids mis-stemming 'classes' → 'classe'):
    1. Direct match
    2. Strip 'ies' + add 'y': categories → category
    3. Strip 'es': watches → watch, classes → class
    4. Strip 's': laptops → laptop, reviews → review
    """
    if word in word_set:
        return True
    if word.endswith('ies') and len(word) > 3 and (word[:-3] + 'y') in word_set:
        return True
    if word.endswith('es') and len(word) > 2 and word[:-2] in word_set:
        return True
    if word.endswith('s') and len(word) > 1 and word[:-1] in word_set:
        return True
    return False


def strip_tm_symbols(s: str) -> str:
    """Strip ®™© trademark symbols (for normalization and keyword matching, not for display)."""
    if not s:
        return s
    return _TM_RE.sub('', s)


def strip_entity_quotes(s: str) -> str:
    """Strip ASCII / Unicode quote characters that LLM occasionally adds around entity strings."""
    if not s:
        return s
    return s.replace('"', '').replace('\u201c', '').replace('\u201d', '').strip()


def is_generic_entity(brand: str, product: str = '') -> bool:
    """
    Determine whether a brand (+ optional product) should be filtered out.
    Returns True if it should be filtered; False if it is a valid entity.

    Filter rules (in priority order):
    1. Single-character brand name (e.g. vitamin letter "A"/"D")
    2. Certification body abbreviation (e.g. NSF, FDA, USP)
    3. Generic single-word brand (e.g. "device", "ev")
    4. Multi-word brand whose last word is a category noun (e.g. "Mainstream Laptops", "NSF Certified")
    5. Exact section-heading phrase (e.g. "Key Features", "Best for")

    Note: ®™© trademark symbols are stripped before comparison to handle "Vitamin Code®" == "Vitamin Code".
    """
    # Strip trademark symbols + normalize whitespace before comparison (avoids double-space from "Brand ® Name")
    brand_clean = _WS_RE.sub(' ', _TM_RE.sub('', brand)).strip()
    if not brand_clean:
        return True
    if len(brand_clean) == 1:
        return True
    if brand_clean.upper() in KNOWN_CERT_ABBREVS:
        return True
    if _check_word_set(brand_clean.lower(), GENERIC_BRAND_SINGLE_WORDS):
        return True
    brand_words = brand_clean.split()
    if len(brand_words) > 1 and _check_word_set(brand_words[-1].lower(), GENERIC_BRAND_TAIL_WORDS):
        return True
    product_clean = _WS_RE.sub(' ', _TM_RE.sub('', product)).strip() if product else ''
    full_candidate = (f"{brand_clean} {product_clean}".strip() if product_clean else brand_clean).lower()
    if full_candidate in GENERIC_FULL_NAME_EXACT or brand_clean.lower() in GENERIC_FULL_NAME_EXACT:
        return True
    return False


def normalize_text(text: str) -> str:
    """Lowercase + normalize whitespace + strip ®™© (consecutive whitespace → single space; no leading/trailing strip)."""
    if not text:
        return ""
    return _WS_RE.sub(' ', _TM_RE.sub('', text)).lower()


def normalize_keyword(keyword: str) -> str:
    """Lowercase + normalize whitespace + strip leading/trailing whitespace + strip ®™©."""
    if not keyword:
        return ""
    return _WS_RE.sub(' ', _TM_RE.sub('', keyword)).lower().strip()


def contains_keyword(text: str, keyword: str) -> bool:
    """Whitespace-tolerant case-insensitive substring check."""
    kw = normalize_keyword(keyword)
    if not kw:
        return False
    return kw in normalize_text(text)


def _expand_slash_parts(prefix: str, slash_content: str, trailing: str = '') -> str:
    """Split slash_content by '/' and prepend prefix to each segment.

    Suffix propagation (two levels, no word-count limit):
    · Inner suffix: if the last segment contains multiple words, its trailing words are appended
      to single-word segments
      ('a7/a9/a1 series' → 'series' comes from the last inner segment 'a1 series')
    · Outer suffix: words following the closing parenthesis (trailing) are appended to all segments
      ('(a7/a9/a1) series' → 'series' comes from outside the parenthesis)

    Both forms produce the same result:
      prefix='Alpha', slash_content='a7/a9/a1 series', trailing=''
        → 'Alpha a7 series Alpha a9 series Alpha a1 series'
      prefix='Alpha', slash_content='a7/a9/a1', trailing='series'
        → 'Alpha a7 series Alpha a9 series Alpha a1 series'
    """
    parts = [p.strip() for p in slash_content.split('/') if p.strip()]
    if len(parts) <= 1:
        result = f"{prefix} {slash_content}".strip() if prefix else slash_content
        return f"{result} {trailing}".strip() if trailing else result
    last_tokens = parts[-1].split(None, 1)
    inner_suffix = (' ' + last_tokens[1]) if len(last_tokens) > 1 else ''
    outer_suffix = (' ' + trailing) if trailing else ''
    normalized = [
        (p + inner_suffix + outer_suffix) if len(p.split()) == 1 else (p + outer_suffix)
        for p in parts
    ]
    return ' '.join(f"{prefix} {p}".strip() for p in normalized)


def _expand_paren_slash(text: str) -> str:
    """Expand parenthesized and bare-slash variants in text.

    Pass 1 — parenthesized form 'PREFIX (A/B/C)':
      No word-count limit on prefix (parentheses as natural delimiters); includes suffix propagation.
    Pass 2 — bare-slash form 'PREFIX WORD/WORD' (no parentheses):
      Prefix capped at 1-4 words; handles patterns like 'Canon EOS R5/R6', 'Galaxy Z Fold/Flip'.

    Solves the problem where LLM splits slash-combined model names and hallucination detection
    fails to find the substring in the original text due to '/' and parentheses as delimiters.

    Examples:
      "Alpha (a7/a9/a1 series)"  → "Alpha a7 series Alpha a9 series Alpha a1 series"
      "Alpha (a7/a9/a1) series"  → "Alpha a7 series Alpha a9 series Alpha a1 series"  (same)
      "Galaxy Z (Fold/Flip)"     → "Galaxy Z Fold Galaxy Z Flip"
      "Canon EOS R5/R6"          → "Canon EOS R5 Canon EOS R6"
    """
    text = _PAREN_SLASH_RE.sub(
        lambda m: _expand_slash_parts(m.group(1), m.group(2), m.group(3).strip()), text
    )
    text = _BARE_SLASH_RE.sub(
        lambda m: _expand_slash_parts(m.group(1), m.group(2), m.group(3).strip()), text
    )
    return text


def any_keyword_in(text: str, keywords: List[str]) -> bool:
    """Check if any keyword (whitespace-tolerant) appears in text. text is normalized only once.

    To handle different text format variations, four text variants are checked in order:
    - Fallback 1 (text_sep):      '/' and parentheses replaced by spaces — "Galaxy Z (Fold/Flip)" → "galaxy z fold flip"
    - Fallback 2 (text_no_paren): parenthesized groups fully removed — "G.T. (Greater Than) Series" → "g.t. series"
    - Fallback 3 (text_expanded): expand parenthesized and bare-slash variants with suffix propagation:
                                   "Alpha (a7/a9/a1 series)" → "alpha a7 series alpha a9 series alpha a1 series"
                                   "Canon EOS R5/R6" → "canon eos r5 canon eos r6"
                                   Enables split model names (e.g. "Alpha a9 series", "Canon EOS R6") to match correctly.
    """
    text_norm = normalize_text(text)
    text_sep = _WS_RE.sub(' ', re.sub(r'[/()\[\]]', ' ', text_norm))
    text_no_paren = _WS_RE.sub(' ', re.sub(r'\s*\([^)]*\)', '', text_norm))
    text_expanded = _WS_RE.sub(' ', _expand_paren_slash(text_norm))
    for kw in keywords:
        kw_norm = normalize_keyword(kw)
        if kw_norm and (kw_norm in text_norm or kw_norm in text_sep
                        or kw_norm in text_no_paren or kw_norm in text_expanded):
            return True
    return False


def count_matched_keywords(text: str, keywords: List[str]) -> int:
    """Count how many (deduplicated) keywords appear in text, for match-rate calculation.

    Consistent with any_keyword_in: checks both text_norm and text_expanded:
    - text_expanded handles cases where "Canon EOS R6" keyword can't match "Canon EOS R5/R6" in the original text.
    - Slash keywords (e.g. "R5/R6"): if the whole doesn't match, split by '/' and count a match if any part matches.
    """
    text_norm = normalize_text(text)
    text_expanded = _WS_RE.sub(' ', _expand_paren_slash(text_norm))
    matched: set = set()
    for kw in keywords:
        kw_norm = normalize_keyword(kw)
        if not kw_norm or kw_norm in matched:
            continue
        if kw_norm in text_norm or kw_norm in text_expanded:
            matched.add(kw_norm)
        elif '/' in kw_norm:
            parts = [normalize_keyword(p) for p in kw.split('/')]
            if any(p and p in text_norm for p in parts):
                matched.add(kw_norm)
    return len(matched)


def find_first_pos(text: str, keywords: List[str]) -> Optional[int]:
    """Find the earliest character position of any keyword in text (whitespace-tolerant).

    Searches text_norm first; if not found, lazily computes text_expanded and searches there
    (handles the case where keyword 'Canon EOS R6' can't be found in 'Canon EOS R5/R6').

    The returned position is for relative ordering only — does not correspond to exact offsets
    in the original text. Returns None if not found.
    """
    if not text:
        return None
    text_norm = normalize_text(text)
    text_expanded: Optional[str] = None  # lazily computed only when text_norm misses
    best: Optional[int] = None
    for kw in keywords:
        kw_norm = normalize_keyword(kw)
        if not kw_norm:
            continue
        pos = text_norm.find(kw_norm)
        if pos == -1:
            if text_expanded is None:
                text_expanded = _WS_RE.sub(' ', _expand_paren_slash(text_norm))
            pos = text_expanded.find(kw_norm)
        if pos != -1 and (best is None or pos < best):
            best = pos
    return best
