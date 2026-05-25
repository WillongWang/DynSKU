"""
Webpage NLP preprocessing for Step 4

Two interchangeable entry points — same input/output contract, same stats keys:

  preprocess_webpage_text(webpage_data, ...)
      Stopword-based keyword-soup filter.  No external NLP dependencies.
      Pipeline: sentence segmentation → stopword removal → deduplication.

  preprocess_webpage_text_ner(webpage_data, backend=..., ...)
      NER-based sentence filter.  Keeps only sentences that contain a named
      entity (ORG, PRODUCT, GPE…).  Requires spaCy and/or NLTK.
      backend options:
        'spacy'  — fast, batch-capable; needs: pip install spacy
                   python -m spacy download en_core_web_sm
        'nltk'   — pure-Python, slower (~10×); needs: pip install nltk
        'both'   — union of both (spaCy first, NLTK fills the gaps)
      Non-Latin (CJK / Kana / Hangul) sentences bypass English NER and are
      always kept.

Both functions can be called from step4_extract_brands.py without any other
code changes — just swap the function name.

Length statistics use non-whitespace character counts throughout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import re

# ---------------------------------------------------------------------------
# Stopwords — loaded once at module import time
# ---------------------------------------------------------------------------
_STOPWORDS_FILE = Path(__file__).parent / "stopwords_full.txt"
_STOPWORDS: set = set()
if _STOPWORDS_FILE.exists():
    with open(_STOPWORDS_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip().lower()
            if word:
                _STOPWORDS.add(word)
print(f"[Preprocess] Loaded {len(_STOPWORDS)} stopwords from stopwords_full.txt")


# ---------------------------------------------------------------------------
# Tokenization helpers — pre-compiled at module level for efficiency
#
# Design principle:
#   Latin-script languages (English, French, German, …; including hyphens/apostrophes) use spaces to separate words, so split() already
#   gives correct token boundaries.  No special-character enumeration needed:
#   C#, C++, .NET, AT&T, $100, Wi-Fi, node.js, Pokémon, 苹果ID, R&B — whatever
#   appears between two spaces is kept as one token.
#
#   CJK scripts (Chinese / Japanese / Korean) do NOT use spaces, so a regex
#   splits a CJK-containing token into alternating CJK runs and non-CJK runs.
#   The non-CJK sub-tokens are then cleaned with the same rules as the Latin path.
#   No specific special characters are enumerated — any character that is neither CJK nor whitespace is part of the non-CJK run.
#
# Punctuation cleaning (applied to every non-CJK token):
#   _WRAP_CHARS  — structural wrappers stripped from BOTH ends
#   _TAIL_CHARS  — sentence terminators stripped from the RIGHT end only
#   Internal characters are NEVER touched, so .NET, C#, AT&T, node.js, …
#   are all preserved regardless of the specific special chars they use.
# ---------------------------------------------------------------------------

# Detects whether a raw space-split token contains any CJK character
_CJK_RE = re.compile(r'[\u3040-\u30ff\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af]')

# Splits a CJK-containing token into CJK runs and non-CJK/non-whitespace runs
_CJK_SPLIT_RE = re.compile(
    r'[\u3040-\u30ff\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af]+'      # CJK run
    r'|[^\u3040-\u30ff\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af\s]+'  # non-CJK run
)

# Detects whether a string contains at least one Latin letter
# (used to decide whether a non-CJK run is "significant content" vs pure symbols)
_ALNUM_RE = re.compile(r'[A-Za-z\u00c0-\u024f]')

# Characters stripped from BOTH ends of a token (structural wrappers).
# Includes ASCII and their CJK / fullwidth equivalents so that
# 【联想】→ 联想,  （Apple）→ Apple,  "苹果"→ 苹果,  『Sony』→ Sony etc.
_WRAP_CHARS = (
    '()[]{}"\''             # ASCII brackets + straight quotes
    '\u3010\u3011'          # 【】
    '\u3014\u3015'          # 〔〕
    '\u300a\u300b'          # 《》
    '\u3008\u3009'          # 〈〉
    '\u300c\u300d'          # 「」
    '\u300e\u300f'          # 『』
    '\uff08\uff09'          # （） fullwidth parentheses
    '\uff3b\uff3d'          # ［］ fullwidth square brackets
    '\u201c\u201d'          # "" curly double quotes
    '\u2018\u2019'          # '' curly single quotes
    '\u300d\u300c'          # already above, harmless duplicate guard
)

# Characters stripped from the RIGHT end only (sentence / clause terminators).
# Includes ASCII and CJK fullwidth equivalents so that
# 苹果。→ 苹果,  联想，→ 联想,  C#！→ C# etc.
_TAIL_CHARS = (
    '.,;:!?'                # ASCII terminators
    '\u3002'                # 。 ideographic full stop
    '\uff0c'                # ，fullwidth comma
    '\uff1b'                # ；fullwidth semicolon
    '\uff1a'                # ：fullwidth colon
    '\uff01'                # ！fullwidth exclamation
    '\uff1f'                # ？fullwidth question mark
    '\u30fb'                # ・ katakana middle dot (list separator)
)


def _char_count(text: str) -> int:
    """Count non-whitespace characters (spaces / newlines / tabs excluded)."""
    return sum(1 for c in text if not c.isspace())


def _split_sentences(text: str) -> List[str]:
    """
    Sentence segmentation supporting English and Chinese text.

    Strategy:
      1. Split on paragraph breaks (blank lines) first.
      2. Within each block, split on line breaks.
      3. Within each line, split on sentence-ending punctuation:
         - Chinese: 。！？  (split directly after the character)
         - English: .!?    (split only when followed by whitespace, so
                            "3.5GHz", "U.S.A.", "e.g." are NOT mis-split)
    """
    result = []
    for block in re.split(r'\n\s*\n+', text):
        for line in re.split(r'\n+', block):
            line = line.strip()
            if not line:
                continue
            parts = re.split(r'(?<=[。！？])|(?<=[.!?])(?=\s)', line)
            for part in parts:
                part = part.strip()
                if part:
                    result.append(part)
    return result


def _tokenize(text: str) -> List[str]:
    """
    Two-path tokenization — no special-character enumeration.

    Latin path (common case):
        Whitespace already separates every word in Latin-script text, so
        split() is the only boundary logic needed.  Structural wrappers and
        sentence-terminal chars are stripped from the ends; everything internal
        is preserved as-is (C#, .NET, AT&T, $TSLA, R&B, node.js …).

    CJK path (Chinese / Japanese / Korean):
        CJK scripts have no word-separating spaces.

        Step 1 — clean the whole token's ends.

        Step 2 — split into alternating CJK / non-CJK sub-runs, then check
        whether any non-CJK run contains actual letters:

        • If YES  (e.g. "iPhone苹果手机", "(C#)苹果"):
            genuine bilingual token → extract CJK and non-CJK sub-tokens
            separately, clean each sub-token's ends.

        • If NO   (e.g. "#奶茶", "奶茶+", "苹果®"):
            the non-CJK chars are symbols that belong to the CJK name →
            keep the whole cleaned token as one unit.
    """
    result = []
    for raw in text.split():
        if not _CJK_RE.search(raw):
            # ── Latin path ──────────────────────────────────────────────────
            token = raw.strip(_WRAP_CHARS).rstrip(_TAIL_CHARS).strip(_WRAP_CHARS)
            if token:
                result.append(token)
        else:
            # ── CJK path ────────────────────────────────────────────────────
            # Step 1: clean the ends of the whole raw token
            cleaned = raw.strip(_WRAP_CHARS).rstrip(_TAIL_CHARS).strip(_WRAP_CHARS)
            if not cleaned:
                continue

            # Step 2: decide whether to sub-split
            parts = _CJK_SPLIT_RE.findall(cleaned)
            has_latin = any(
                not _CJK_RE.search(p) and bool(_ALNUM_RE.search(p))
                for p in parts
            )

            if has_latin:
                # Bilingual token: extract each sub-run separately
                for part in parts:
                    if _CJK_RE.search(part):
                        result.append(part)
                    else:
                        sub = part.strip(_WRAP_CHARS).rstrip(_TAIL_CHARS).strip(_WRAP_CHARS)
                        if sub:
                            result.append(sub)
            else:
                # Symbol-only non-CJK runs — no letters.
                # Symbols that are purely _WRAP_CHARS / _TAIL_CHARS are discarded
                # Other symbols (#, +, ®, @, …) are glued to the adjacent CJK run:
                #   - symbol comes AFTER CJK (suffix position) → attach to left
                #   - symbol comes BEFORE CJK (prefix position) → attach to right
                pending = ''   # symbol waiting to be attached as a prefix
                for i, part in enumerate(parts):
                    if _CJK_RE.search(part):
                        result.append(pending + part)
                        pending = ''
                    else:
                        sym = part.strip(_WRAP_CHARS).rstrip(_TAIL_CHARS)
                        if not sym:
                            pass   # pure wrapper/terminator → discard
                        elif i > 0 and _CJK_RE.search(parts[i - 1]) and result:
                            result[-1] += sym   # suffix → attach to previous CJK
                        else:
                            pending = sym       # prefix → defer to next CJK
                if pending:
                    result.append(pending)   # trailing symbol with no following CJK
    return result


def preprocess_webpage_text(
    webpage_data: Dict[str, Any],
    verbose: bool = False,
    require_validated: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """
    Preprocess webpage content for brand extraction (step4).

    Pipeline:
    1) Sentence segmentation
    2) Remove stopwords (stopwords_full.txt)
       — covers function words, pronouns, Chinese function words
       — tokens with any uppercase letter OR any digit are always kept
         (protects brand names, model numbers, product codes)
    3) Deduplicate at sentence level (order-insensitive bag-of-words)

    Args:
        webpage_data:      dict with 'crawled_contents' list (step3 output)
        verbose:           print step-by-step statistics when True
        require_validated: when True (default), only include items whose
                           content_validated==True; items missing the field
                           are treated as validated (backward compatibility)

    Returns:
        filtered_text: preprocessed keyword-soup text for LLM brand extraction
        stats:         step-by-step statistics (lengths = non-whitespace chars)
    """
    crawled = webpage_data.get("crawled_contents", [])

    # Collect content, optionally gating on content_validated
    original_chunks: List[str] = []
    for item in crawled:
        if item.get("success") and item.get("content"):
            if not require_validated or item.get("content_validated", True):
                original_chunks.append(item["content"])

    original_length = sum(_char_count(c) for c in original_chunks)

    if verbose:
        print(f"\n{'='*60}")
        print(f"[Step 0] Original text")
        print(f"  Chunks collected: {len(original_chunks)}")
        print(f"  Non-whitespace chars: {original_length:,}")
        print(f"{'='*60}")

    # ========== Step 1: Sentence segmentation ==========
    all_sentences: List[str] = []
    for chunk in original_chunks:
        all_sentences.extend(_split_sentences(chunk))

    step1_length = sum(_char_count(s) for s in all_sentences)

    if verbose:
        print(f"\n[Step 1] Sentence segmentation")
        print(f"  Sentences: {len(all_sentences)}")
        print(f"  Non-whitespace chars: {step1_length:,}")
        if original_length > 0:
            saved = original_length - step1_length
            print(f"  Saved: {saved:,} ({saved / original_length * 100:.1f}%)")

    # ========== Step 2: Remove stopwords ==========
    # _STOPWORDS includes English pronouns (it, its, this, they...), function words,
    # and Chinese function words (的、了、是...).
    # Tokens with uppercase or digits are always kept regardless of stopword list.
    step2_sentences: List[str] = []
    for sentence in all_sentences:
        tokens = _tokenize(sentence)
        filtered = [
            t for t in tokens
            if any(c.isupper() for c in t)
            or any(c.isdigit() for c in t)
            or t.lower() not in _STOPWORDS
        ]
        if filtered:
            step2_sentences.append(" ".join(filtered))

    step2_length = sum(_char_count(s) for s in step2_sentences)

    if verbose:
        print(f"\n[Step 2] Remove stopwords (stopwords_full.txt, {len(_STOPWORDS)} entries)")
        print(f"  Sentences with content: {len(step2_sentences)}")
        print(f"  Non-whitespace chars: {step2_length:,}")
        if step1_length > 0:
            saved = step1_length - step2_length
            print(f"  Saved from Step 1: {saved:,} ({saved / step1_length * 100:.1f}%)")
        if original_length > 0:
            saved = original_length - step2_length
            print(f"  Total saved: {saved:,} ({saved / original_length * 100:.1f}%)")

    # ========== Step 3: Deduplicate at sentence level ==========
    seen: set = set()
    step4_sentences: List[str] = []
    for sentence in step2_sentences:
        # Bag-of-words normalisation: lowercase + sort → order-insensitive dedup
        normalized = " ".join(sorted(sentence.lower().split()))
        if normalized not in seen:
            seen.add(normalized)
            step4_sentences.append(sentence)

    step4_text = "\n".join(step4_sentences)
    step4_length = sum(_char_count(s) for s in step4_sentences)

    if verbose:
        print(f"\n[Step 3] Deduplicate at sentence level")
        print(f"  Unique sentences: {len(step4_sentences)}")
        print(f"  Non-whitespace chars: {step4_length:,}")
        if step2_length > 0:
            saved = step2_length - step4_length
            print(f"  Saved from Step 2: {saved:,} ({saved / step2_length * 100:.1f}%)")
        if original_length > 0:
            saved = original_length - step4_length
            print(f"  Total saved: {saved:,} ({saved / original_length * 100:.1f}%)")

    stats: Dict[str, Any] = {
        "original_length": original_length,
        "filtered_length": step4_length,       # accessed by step4_extract_brands.py
        "original_sentences": len(all_sentences),
        "filtered_sentences": len(step4_sentences),  # accessed by step4_extract_brands.py
        "step1_length": step1_length,
        "step2_length": step2_length,
        "step2_sentences": len(step2_sentences),
        "total_saved_chars": original_length - step4_length,
        "total_saved_percent": (
            round((original_length - step4_length) / original_length * 100, 2)
            if original_length > 0 else 0
        ),
    }

    return step4_text, stats


### ？fastcoref
# ---------------------------------------------------------------------------
# NER-based pre-filter (optional, does NOT modify existing functions)
#
# Two independent backends — pick one or use 'both' (union):
#
#   'spacy'  Fast (C extension), batch-capable, high-quality NER.
#            Requires:  pip install spacy
#                       python -m spacy download en_core_web_sm
#            Entity types used by default: ORG PRODUCT GPE NORP WORK_OF_ART
#
#   'nltk'   Pure-Python, no model download needed (auto-fetches ~20 MB).
#            Requires:  pip install nltk
#            Slower (~10× vs spaCy for large texts).
#            Entity types used by default: ORGANIZATION GPE FACILITY
#
#   'both'   Keep any sentence flagged by either backend (union).
#            spaCy is tried first; NLTK is skipped for sentences that
#            spaCy already accepted — minimises NLTK overhead.
#
# Non-Latin (CJK / Hangul / Kana) sentences bypass English NER entirely
# and are always kept, because English NER cannot detect Chinese / Korean / Japanese brand names.
# ---------------------------------------------------------------------------

# Lazy-loaded backend singletons
_spacy_nlp  = None   # spaCy Language object
_nltk_ready = False  # True once NLTK corpora are downloaded

# Default entity label sets
_SPACY_ENTITY_TYPES: Set[str] = {'ORG', 'PRODUCT', 'GPE', 'NORP', 'WORK_OF_ART'}
_NLTK_ENTITY_TYPES:  Set[str] = {'ORGANIZATION', 'GPE', 'FACILITY'}


def _load_spacy(model: str = 'en_core_web_sm'):
    """Load (and cache) a spaCy model, downloading it if absent."""
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp
    try:
        import spacy
        try:
            _spacy_nlp = spacy.load(model)
        except OSError:
            print(f"[NER] spaCy model '{model}' not found — downloading…")
            from spacy.cli import download as spacy_download
            spacy_download(model)
            _spacy_nlp = spacy.load(model)
        print(f"[NER] spaCy model '{model}' loaded")
    except ImportError:
        print("[NER] spaCy not installed.  Run: pip install spacy && python -m spacy download en_core_web_sm")
    return _spacy_nlp


def _load_nltk_ner() -> bool:
    """Download (and cache) NLTK NER corpora.  Returns True on success."""
    global _nltk_ready
    if _nltk_ready:
        return True
    try:
        import nltk
        for res in ('punkt_tab', 'averaged_perceptron_tagger_eng',
                    'maxent_ne_chunker_tab', 'words'):
            nltk.download(res, quiet=True)
        _nltk_ready = True
        print("[NER] NLTK NER corpora loaded")
    except ImportError:
        print("[NER] NLTK not installed.  Run: pip install nltk")
    return _nltk_ready


def _has_enough_latin(text: str, min_chars: int = 5) -> bool: ###
    """True if the sentence contains at least min_chars ASCII-alpha characters.

    Sentences with fewer Latin chars are considered non-English (CJK / Hangul…)
    and are kept without running the English NER pipeline.
    """
    return sum(1 for c in text if c.isascii() and c.isalpha()) >= min_chars


def _ner_spacy(doc, entity_types: Set[str]) -> bool:
    """True if the spaCy Doc contains at least one entity of the target types."""
    return any(ent.label_ in entity_types for ent in doc.ents)


def _ner_nltk(sentence: str, entity_types: Set[str]) -> bool:
    """True if NLTK NE chunker finds at least one entity of the target types."""
    import nltk
    tokens = nltk.word_tokenize(sentence)
    tagged = nltk.pos_tag(tokens)
    tree   = nltk.ne_chunk(tagged, binary=False)
    return any(
        hasattr(sub, 'label') and sub.label() in entity_types
        for sub in tree
    )


def preprocess_webpage_text_ner( ###
    webpage_data: Dict[str, Any],
    backend: str = 'spacy',
    spacy_model: str = 'en_core_web_sm',
    spacy_entity_types: Optional[List[str]] = None,
    nltk_entity_types:  Optional[List[str]] = None,
    spacy_batch_size: int = 64,
    verbose: bool = False,
    require_validated: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """
    NER-based sentence pre-filter for LLM brand extraction.

    Uses Named Entity Recognition to keep only sentences that mention at least
    one named entity of a relevant type (ORG, PRODUCT, GPE…), discarding
    sentences that are pure boilerplate with no entity signal.

    Drop-in companion to preprocess_webpage_text(): same input/output contract,
    same stats keys — swap them freely in step4_extract_brands.py.

    Args:
        webpage_data:        step3 output dict with 'crawled_contents'
        backend:             'spacy' | 'nltk' | 'both'
        spacy_model:         spaCy model name (default 'en_core_web_sm')
        spacy_entity_types:  override default spaCy label set
        nltk_entity_types:   override default NLTK label set
        spacy_batch_size:    sentences per spaCy pipe() batch
        verbose:             print step-by-step statistics
        require_validated:   only include content_validated items (see
                             preprocess_webpage_text for semantics)

    Returns:
        filtered_text:  entity-containing sentences joined by '\\n'
        stats:          same keys as preprocess_webpage_text() stats dict
                        plus 'backend' and 'ner_kept_sentences'
    """
    backend = backend.lower()
    if backend not in ('spacy', 'nltk', 'both'):
        raise ValueError(f"backend must be 'spacy', 'nltk', or 'both', got {backend!r}")

    spacy_types: Set[str] = set(spacy_entity_types) if spacy_entity_types else _SPACY_ENTITY_TYPES
    nltk_types:  Set[str] = set(nltk_entity_types)  if nltk_entity_types  else _NLTK_ENTITY_TYPES

    use_spacy = backend in ('spacy', 'both')
    use_nltk  = backend in ('nltk',  'both')

    # ── Load backends ──────────────────────────────────────────────────────
    spacy_nlp = _load_spacy(spacy_model) if use_spacy else None
    nltk_ok   = _load_nltk_ner()         if use_nltk  else False

    if use_spacy and spacy_nlp is None:
        raise RuntimeError("spaCy backend requested but the model could not be loaded")
    if use_nltk and not nltk_ok:
        raise RuntimeError("NLTK backend requested but corpora could not be loaded")

    # ── Collect chunks ─────────────────────────────────────────────────────
    crawled = webpage_data.get("crawled_contents", [])
    original_chunks: List[str] = []
    for item in crawled:
        if item.get("success") and item.get("content"):
            if not require_validated or item.get("content_validated", True):
                original_chunks.append(item["content"])

    original_length = sum(_char_count(c) for c in original_chunks)

    if verbose:
        print(f"\n{'='*60}")
        print(f"[NER Pre-filter]  backend={backend!r}  chunks={len(original_chunks)}")
        print(f"  Non-whitespace chars : {original_length:,}")
        if use_spacy:
            print(f"  spaCy entity types   : {sorted(spacy_types)}")
        if use_nltk:
            print(f"  NLTK  entity types   : {sorted(nltk_types)}")
        print(f"{'='*60}")

    # ── Step 1: sentence segmentation (reuses existing helper) ─────────────
    all_sentences: List[str] = []
    for chunk in original_chunks:
        all_sentences.extend(_split_sentences(chunk))

    step1_length = sum(_char_count(s) for s in all_sentences)

    if verbose:
        print(f"\n[Step 1] Sentence segmentation")
        print(f"  Sentences : {len(all_sentences)}")
        print(f"  Non-whitespace chars : {step1_length:,}")

    # ── Step 2: NER entity filter ──────────────────────────────────────────
    # Partition sentences into "has enough Latin for English NER" vs "bypass"
    latin_sentences:  List[str] = []
    bypass_sentences: List[str] = []   # non-Latin (CJK…) — kept unconditionally

    for sent in all_sentences:
        if _has_enough_latin(sent):
            latin_sentences.append(sent)
        else:
            bypass_sentences.append(sent)

    ner_kept: List[str] = []

    if use_spacy:
        # Disable heavyweight components not needed for NER
        disable = [c for c in ('parser', 'senter', 'tagger',
                               'lemmatizer', 'attribute_ruler')
                   if c in spacy_nlp.pipe_names]
        docs = list(spacy_nlp.pipe(latin_sentences,
                                   batch_size=spacy_batch_size,
                                   disable=disable))

        if use_nltk:
            # 'both': spaCy first; run NLTK only for sentences spaCy missed
            for sent, doc in zip(latin_sentences, docs):
                if _ner_spacy(doc, spacy_types) or _ner_nltk(sent, nltk_types):
                    ner_kept.append(sent)
        else:
            ner_kept = [s for s, doc in zip(latin_sentences, docs)
                        if _ner_spacy(doc, spacy_types)]
    else:
        # 'nltk' only
        ner_kept = [s for s in latin_sentences if _ner_nltk(s, nltk_types)]

    kept_sentences = ner_kept + bypass_sentences  # order: NER-accepted then bypass
    step2_length = sum(_char_count(s) for s in kept_sentences)

    if verbose:
        print(f"\n[Step 2] NER entity filter")
        print(f"  Bypassed (non-Latin) : {len(bypass_sentences)}")
        print(f"  Processed by NER     : {len(latin_sentences)}")
        print(f"  NER-accepted         : {len(ner_kept)}  "
              f"({len(ner_kept)/len(latin_sentences)*100:.1f}%)"
              if latin_sentences else "")
        print(f"  Total kept           : {len(kept_sentences)}")
        print(f"  Non-whitespace chars : {step2_length:,}")
        if step1_length > 0:
            saved = step1_length - step2_length
            print(f"  Reduced              : {saved:,} ({saved/step1_length*100:.1f}%)")

    # ── Step 3: Deduplicate (same bag-of-words scheme as original) ──────────
    seen: set = set()
    dedup_sentences: List[str] = []
    for sent in kept_sentences:
        norm = " ".join(sorted(sent.lower().split()))
        if norm not in seen:
            seen.add(norm)
            dedup_sentences.append(sent)

    filtered_text  = "\n".join(dedup_sentences)
    final_length   = sum(_char_count(s) for s in dedup_sentences)

    if verbose:
        print(f"\n[Step 3] Deduplicate")
        print(f"  Unique sentences     : {len(dedup_sentences)}")
        print(f"  Non-whitespace chars : {final_length:,}")
        print(f"\n{'='*60}")
        print(f"[Summary]")
        print(f"  Original : {original_length:,}  →  Final : {final_length:,} non-ws chars")
        if original_length > 0:
            saved = original_length - final_length
            print(f"  Reduced  : {saved:,} ({saved/original_length*100:.1f}%)")
        print(f"{'='*60}")

    stats: Dict[str, Any] = {
        "backend":              backend,
        "original_length":      original_length,
        "filtered_length":      final_length,       # same key as preprocess_webpage_text
        "original_sentences":   len(all_sentences),
        "ner_kept_sentences":   len(ner_kept),
        "bypass_sentences":     len(bypass_sentences),
        "filtered_sentences":   len(dedup_sentences),  # same key as preprocess_webpage_text
        "step1_length":         step1_length,
        "step2_length":         step2_length,
        "total_saved_chars":    original_length - final_length,
        "total_saved_percent":  (
            round((original_length - final_length) / original_length * 100, 2)
            if original_length > 0 else 0
        ),
    }

    return filtered_text, stats


# ---------------------------------------------------------------------------
# Quick smoke-test / debugging entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json

    test_file = Path(
        "Budget-conscious_Student_What_are_the_best_laptop_brands_for_a_college_student_on_a_budget_webpages.json"
    )  ###

    if test_file.exists():
        with open(test_file, 'r', encoding='utf-8') as f:
            webpage_data = json.load(f)

        print(f"[Preprocess] Stopwords loaded: {len(_STOPWORDS)}")

        filtered_text, stats = preprocess_webpage_text(webpage_data, verbose=True)

        preview_lines = [
            "[Preview] First 500 chars of filtered text:",
            "-" * 60,
            filtered_text[:500],
            "-" * 60,
        ]
        with open("preprocess_test_result.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(preview_lines))

        with open("preprocess_test_stats.json", "w", encoding="utf-8") as f:
            json.dump({**stats, "stopwords_count": len(_STOPWORDS)}, f, indent=2)
    else:
        with open("preprocess_test_result.txt", "w", encoding="utf-8") as f:
            f.write(f"Test file not found: {test_file}")
