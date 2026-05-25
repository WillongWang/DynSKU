"""
Step 1: Call Gemini/GPT to generate answers from prompts in the test dataset.
Supports:
  - n_completions: call each query N times (mitigates sampling randomness)
  - paraphrases: provide semantically equivalent rewrites, each called separately (mitigates grounding randomness)
  - stable_sources: filter sources cited by a majority of runs

Recommended config (cost control): n_completions=1, paraphrases=2 (2 calls/query total)

URL mapping extraction + redirect resolution logic from the original step2_extract_citations.py
has been merged into this file; a separate step2 file is no longer needed.

Output filename prefix matches --model: gemini_ (gemini) or gpt_ (gpt5), e.g. gemini_laptop_bootstrap.json.
See config.GEMINI_GENERATE_MODEL_ID / GPT_RESPONSES_MODEL_ID for specific model IDs.
"""

import argparse
import re
import requests
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from config import (
    GEMINI_API_KEY, GEMINI_BASE_URL,
    GEMINI_GENERATE_MODEL_ID,
    OPENAI_API_KEY, OPENAI_BASE_URL,
    GPT_RESPONSES_MODEL_ID,
    OUTPUT_DIR, CATEGORY_BOOTSTRAP_GLOB, CATEGORY_DIR, SEARCH_MODEL,
)
from url_normalize import normalize_http_url
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct


def _search_output_file_prefix(model: str) -> str:
    """Output filename prefix matching --model: gemini_ or gpt_."""
    m = (model or "").strip().lower()
    return "gemini_" if m == "gemini" else "gpt_"


def call_gemini_with_search(question, api_key=GEMINI_API_KEY, base_url=GEMINI_BASE_URL):
    """
    Single Gemini API call with web search (returns 1 candidate).

    Note: Gemini does not officially support candidateCount>1 when google_search tool is enabled,
    so multiple samples require external loop calls to this function (see call_model_multi_runs).

    Args:
        question (str): question to search
        api_key (str): API key
        base_url (str): API base URL

    Returns:
        dict: API response (native Gemini format)
    """
    url = f"{base_url}/models/{GEMINI_GENERATE_MODEL_ID}:generateContent"

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    payload = {
        "contents": [{"parts": [{"text": question}]}],
        "tools": [{"google_search": {}}],
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ Request error: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ JSON parse error: {e}")
        return None


def call_gpt5_with_search(question, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL):
    """
    GPT-5 API call with web search (via Responses API).

    Args:
        question (str): question to search
        api_key (str): API key
        base_url (str): API base URL

    Returns:
        dict: response converted to Gemini format
    """
    url = f"{base_url}/responses"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": GPT_RESPONSES_MODEL_ID,
        "tools": [{"type": "web_search"}],
        "input": question,
        "include": ["web_search_call.action.sources"],
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        gpt_result = response.json()

        print(f"  📊 GPT-5 response status: {gpt_result.get('status', 'unknown')}")
        print(f"  📊 Output item count: {len(gpt_result.get('output', []))}")
        
        # Convert to Gemini format
        converted_result = convert_gpt5_to_gemini_format(gpt_result, question)
        return converted_result
        
    except requests.exceptions.RequestException as e:
        print(f"❌ GPT-5 request error: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ JSON parse error: {e}")
        return None
    except Exception as e:
        print(f"❌ Unknown error: {e}")
        import traceback
        traceback.print_exc()
        return None


def call_model_multi_runs(questions, model="gemini", n_completions=2):
    """
    Call each query variant (original + paraphrases) n_completions times,
    returning a list of all runs.

    Recommended config (cost control):
      - len(questions)=2 (1 original + 1 paraphrase), n_completions=1  → 2 calls
      - len(questions)=2, n_completions=2                               → 4 calls (double cost)

    Args:
        questions (list[str]): query variants; index 0 is the original query
        model (str): "gemini" or "gpt5"
        n_completions (int): repeat call count per query

    Returns:
        list[dict]: each element is {query, completion_idx, response}
    """
    _MAX_RETRIES = 3
    _RETRY_DELAYS = [3, 8, 20]  # seconds between retries (escalating)
    _RETRYABLE = ("ssl", "eof", "timeout", "connection", "max retries", "reset by peer",
                  "503", "service unavailable", "502", "bad gateway", "overloaded")

    runs = []
    for q_idx, question in enumerate(questions):
        label = "original" if q_idx == 0 else f"paraphrase_{q_idx}"
        for c_idx in range(n_completions):
            print(f"  🔄 {label} | completion {c_idx + 1}/{n_completions}: {question}")
            response = None
            for attempt in range(_MAX_RETRIES):
                try:
                    if model.lower() == "gpt5":
                        response = call_gpt5_with_search(question)
                    else:
                        response = call_gemini_with_search(question)
                    break  # success
                except Exception as exc:
                    err_lower = str(exc).lower()
                    if any(k in err_lower for k in _RETRYABLE) and attempt < _MAX_RETRIES - 1:
                        wait = _RETRY_DELAYS[attempt]
                        print(f"  ↩️  Network error, retrying in {wait}s ({attempt + 1}/{_MAX_RETRIES - 1}): {exc}")
                        time.sleep(wait)
                    else:
                        print(f"  ❌ Request error: {exc}")
                        break
            if response:
                # Log cost for this call (both models unified to Gemini usageMetadata format)
                _usage = response.get("usageMetadata", {})
                _model_id = GPT_RESPONSES_MODEL_ID if model.lower() == "gpt5" else GEMINI_GENERATE_MODEL_ID
                _ct.log_call(
                    "step1", _model_id,
                    _usage.get("promptTokenCount", 0),
                    _usage.get("candidatesTokenCount", 0),
                    label=f"{label}_c{c_idx}",
                )
                # Extract URL mappings (with redirect resolution)
                url_mappings = extract_url_mappings_from_response(response, resolve_urls=True)
                runs.append({
                    "query": question,
                    "query_label": label,
                    "completion_idx": c_idx,
                    "response": response,
                    "url_mappings": url_mappings,
                })
            else:
                print(f"  ❌ Call failed: {label} completion {c_idx + 1}")
            # Avoid rate limiting
            time.sleep(1)
    return runs


def resolve_redirect_url(redirect_url, timeout=30, max_vertex_hops=3):
    """
    Follow HTTP redirects and return the final landing URL.

    Vertex grounding links may still land on vertexaisearch after a single GET; up to max_vertex_hops
    additional GET requests are attempted (each using the URL from the previous response).
    If still on vertexaisearch, a warning is printed and the best current URL is returned.
    Non-Vertex URLs use HEAD; falls back to GET on 405.
    """
    if not redirect_url or not redirect_url.startswith("http"):
        return redirect_url
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }

    def _is_vertex(u: str) -> bool:
        return bool(u and "vertexaisearch.cloud.google.com" in u)

    try:
        url = redirect_url.strip()
        if _is_vertex(url):
            for hop in range(max_vertex_hops):
                resp = requests.get(
                    url,
                    allow_redirects=True,
                    timeout=timeout,
                    headers=headers,
                    stream=True,
                )
                final = resp.url
                resp.close()
                if not _is_vertex(final):
                    return final
                if final == url:
                    print(
                        f"  ⚠️ resolve_redirect_url: hop {hop + 1}/{max_vertex_hops} "
                        f"URL unchanged and still a Vertex redirect: {url}"
                    )
                    break
                url = final
            print(
                f"  ⚠️ resolve_redirect_url: {max_vertex_hops} GET attempts exhausted, "
                f"could not resolve to non-Vertex URL"
            )
            return url

        resp = requests.head(
            url,
            allow_redirects=True,
            timeout=timeout,
            headers=headers,
        )
        real = resp.url
        if resp.status_code == 405:
            resp = requests.get(
                url,
                allow_redirects=True,
                timeout=timeout,
                headers=headers,
                stream=True,
            )
            real = resp.url
            resp.close()
        return real
    except Exception as e:
        print(f"  ⚠️ resolve_redirect_url: exception, returning original URL ({e})")
        return redirect_url


def extract_url_mappings_from_response(response, resolve_urls=True):
    """
    Extract URL mappings from a single run's Gemini-format response.

    Args:
        response (dict): Gemini-format response (containing groundingMetadata)
        resolve_urls (bool): whether to follow redirects to resolve real URLs

    Returns:
        list[dict]: per-chunk {chunk_index, redirect_url, real_url,
                    domain, citing_sentences}
        None: if response format is unexpected
    """
    try:
        grounding = response["candidates"][0]["groundingMetadata"]
        chunks = grounding.get("groundingChunks", [])
        supports = grounding.get("groundingSupports", [])
    except (KeyError, IndexError):
        return None

    mappings = {}
    for i, chunk in enumerate(chunks):
        web = chunk.get("web", {})
        redirect_url = web.get("uri", "")
        # Prefer explicit domain field (already filled with real domain in GPT converted format);
        # fall back to title (no domain field in native Gemini format).
        domain = web.get("domain") or web.get("title", "")
        raw_real = (
            resolve_redirect_url(redirect_url)
            if (resolve_urls and redirect_url)
            else (redirect_url or "")
        )
        real_url = normalize_http_url(raw_real) if raw_real else ""
        mappings[i] = {
            "chunk_index": i,
            "redirect_url": redirect_url,
            "real_url": real_url,
            "domain": domain,
            "citing_sentences": [],
        }

    for support in supports:
        text = support.get("segment", {}).get("text", "")
        for idx in support.get("groundingChunkIndices", []):
            if idx in mappings:
                mappings[idx]["citing_sentences"].append(text)

    return list(mappings.values())


def compute_stable_sources(runs, min_run_count=2):
    """
    Count occurrences of each real URL across all runs (URL-level, more precise than domain),
    returning sources that meet the min_run_count threshold.

    "Occurrence" definition: a run's url_mappings contains at least one record with that real_url.

    Args:
        runs (list[dict]): return value of call_model_multi_runs;
                           each run already contains url_mappings field
        min_run_count (int): minimum run count required to be considered "stable"

    Returns:
        dict: {
            "stable_urls": [...],
            "all_url_counts": {"url": N, ...},
            "stable_domains": [...],   # deduplicated domains of stable URLs
            "all_domain_counts": {"domain": N, ...},
            "total_runs": N,
            "min_run_count": N
        }
    """
    url_counter = Counter()
    domain_counter = Counter()
    total_runs = len(runs)

    for run in runs:
        seen_urls = set()
        seen_domains = set()
        for mapping in run.get("url_mappings") or []:
            real_url = mapping.get("real_url") or mapping.get("redirect_url", "")
            domain = mapping.get("domain", "")
            # Skip unresolved vertex redirects (unique hash cannot be matched across runs)
            if real_url and "vertexaisearch" not in real_url:
                seen_urls.add(real_url)
            if domain:
                seen_domains.add(domain)
        url_counter.update(seen_urls)
        domain_counter.update(seen_domains)

    stable_urls = [u for u, cnt in url_counter.items() if cnt >= min_run_count]
    stable_domains = list({
        urlparse(u).netloc for u in stable_urls if urlparse(u).netloc
    })

    return {
        "stable_urls": sorted(stable_urls),
        "all_url_counts": dict(url_counter),
        "stable_domains": sorted(stable_domains),
        "all_domain_counts": dict(domain_counter),
        "total_runs": total_runs,
        "min_run_count": min_run_count,
    }


def convert_gpt5_to_gemini_format(gpt_response, question):
    """
    Convert a GPT-5 response to Gemini format.

    Args:
        gpt_response (dict): raw GPT-5 response
        question (str): original question

    Returns:
        dict: Gemini-format response
    """
    # Extract output text and citations
    output_text = ""
    annotations = []
    web_search_queries = []
    web_search_sources = []
    
    # Iterate over output array
    output_items = gpt_response.get('output', [])
    if not output_items:
        print("⚠️  Warning: GPT-5 response has no output field")
    
    for item in output_items:
        item_type = item.get('type', '')
        
        if item_type == 'message':
            # Extract message content
            for content in item.get('content', []):
                if content.get('type') == 'output_text':
                    output_text = content.get('text', '')
                    annotations = content.get('annotations', [])
                    
        elif item_type == 'web_search_call':
            # Extract search queries and sources
            action = item.get('action', {})
            if action:
                # Extract search queries
                if action.get('type') == 'search':
                    queries = action.get('queries', [])
                    web_search_queries.extend(queries)
                
                # Extract search sources (if any)
                sources = action.get('sources', [])
                web_search_sources.extend(sources)
    
    # Build grounding chunks (extracted from annotations)
    grounding_chunks = []
    grounding_supports = []
    
    # If annotations exist, extract citation info from them
    if annotations:
        for idx, annotation in enumerate(annotations):
            if annotation.get('type') == 'url_citation':
                url = annotation.get('url', '')
                title = annotation.get('title', '')
                start_index = annotation.get('start_index', 0)
                end_index = annotation.get('end_index', 0)
                
                # Add to grounding_chunks
                grounding_chunks.append({
                    "web": {
                        "uri": url,
                        "title": title,
                        "domain": extract_domain(url)
                    }
                })
                
                # GPT Responses API url_citation annotations: start:end points to the inline citation marker
                # "([domain.com](URL))", not the actual cited sentence.
                #
                # Two typical patterns:
                #   A. Citation in the middle/end of a sentence, with real words before it:
                #      "Nike is the best brand ([nike.com](url)) for performance."
                #      → use that sentence (sentence_start → sentence_end)
                #   B. Citation immediately after sentence-ending punctuation as a standalone link (~86% of GPT output):
                #      "Jordan is usually the safest bet. ([nike.com](url))"
                #      "...basketball-rooted.) ([highsnobiety.com](url))"
                #      "...over \"flashy tech.\" ([runrepeat.com](url))"
                #      → sentence_start falls before the citation marker with no real words → fall back to line start
                #        to capture the actual sentence text of the whole line
                #
                # Sentence-ending delimiter set (period/question/exclamation + space/quote/paren/newline)
                _SEPS = ('. ', '? ', '! ', '.\n', '?\n', '!\n',
                         '." ', '?" ', '!" ', '.) ', '?) ', '!) ')
                if start_index < len(output_text) and end_index <= len(output_text):
                    text_before = output_text[:start_index]
                    # Find nearest sentence-ending delimiter before the citation marker
                    sentence_start = 0
                    for sep in _SEPS:
                        pos = text_before.rfind(sep)
                        if pos >= 0:
                            candidate = pos + len(sep)
                            if candidate > sentence_start:
                                sentence_start = candidate
                    # Check whether there are real words between sentence_start and start_index.
                    # If not (Pattern B), citation directly follows sentence-ending punctuation.
                    # Use _SEPS to find the previous sentence-ending delimiter in text_before[:sentence_start-1],
                    # locating the start of the sentence before the citation; fall back to line start if not found.
                    text_between = output_text[sentence_start:start_index]
                    if not re.search(
                        r'[A-Za-z\u00c0-\u024f\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]',
                        text_between,
                    ):
                        text_look = text_before[:max(0, sentence_start - 1)]
                        prev_start = 0
                        for sep in _SEPS:
                            pos2 = text_look.rfind(sep)
                            if pos2 >= 0:
                                candidate2 = pos2 + len(sep)
                                if candidate2 > prev_start:
                                    prev_start = candidate2
                        nl_pos = text_look.rfind('\n')
                        if nl_pos >= 0 and nl_pos + 1 > prev_start:
                            prev_start = nl_pos + 1
                        sentence_start = prev_start
                    # Find sentence-ending boundary (after citation marker to next delimiter or newline)
                    text_after = output_text[end_index:]
                    sentence_end = end_index + len(text_after)  # default to end of text
                    for sep in _SEPS + ('\n',):
                        pos = text_after.find(sep)
                        if pos >= 0:
                            candidate = end_index + pos + len(sep)
                            if candidate < sentence_end:
                                sentence_end = candidate
                    cited_text = output_text[sentence_start:sentence_end].strip()
                else:
                    cited_text = ""
                grounding_supports.append({
                    "segment": {
                        "startIndex": start_index,
                        "endIndex": end_index,
                        "text": cited_text
                    },
                    "groundingChunkIndices": [idx]
                })
    
    # If web_search_sources exist but no inline citation annotations (annotations empty):
    # GPT searched web pages but did not insert inline citation markers in the body (used only as background sources).
    # Retain grounding_chunks (for source_stability counting); do not fabricate grounding_supports.
    # These URLs will have empty citing_sentences; entities are captured via the uncited_response path in step2.
    elif web_search_sources:
        for idx, source in enumerate(web_search_sources):
            url = source.get('url', '')
            title = source.get('title', '')
            grounding_chunks.append({
                "web": {
                    "uri": url,
                    "title": title,
                    "domain": extract_domain(url)
                }
            })
    
    # Extract usage info from gpt_response (if available)
    usage = gpt_response.get('usage', {})

    # Build Gemini-format response
    gemini_format = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": output_text
                        }
                    ]
                },
                "finishReason": "STOP",
                "groundingMetadata": {
                    "webSearchQueries": web_search_queries,
                    "groundingChunks": grounding_chunks,
                    "groundingSupports": grounding_supports
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": usage.get('input_tokens', len(question.split())),
            "candidatesTokenCount": usage.get('output_tokens', len(output_text.split())),
            "totalTokenCount": usage.get('total_tokens', len(question.split()) + len(output_text.split()))
        },
        "modelVersion": "gpt-5"
    }
    
    return gemini_format


def extract_domain(url):
    """Extract domain from URL."""
    try:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        return parsed.netloc
    except:
        return ""


def _single_query_output_dict(
    original_prompt: str,
    kind: str,
    paraphrases: list,
    n_completions: int,
    runs: list,
    stable_source_threshold: int,
    stage: str = "",
):
    """step1 output structure for a single query (consistent with step2 single-file format)."""
    if not runs:
        return None
    threshold = stable_source_threshold if stable_source_threshold > 0 else max(1, len(runs) // 2)
    source_stability = compute_stable_sources(runs, min_run_count=threshold)
    out = {
        "original_query": original_prompt,
        "kind": kind,
        "paraphrases": paraphrases,
        "n_completions": n_completions,
        "runs": runs,
        "source_stability": source_stability,
    }
    if stage:
        out["stage"] = stage
    return out


def _resolve_test_data_paths(test_data_file):
    """
    Resolve the list of test JSON paths to process.
    If test_data_file is None: scan CATEGORY_DIR for files matching CATEGORY_BOOTSTRAP_GLOB (sorted).
    Otherwise: treat test_data_file as an absolute path or a path relative to CATEGORY_DIR.
    Returns [(Path, stem), ...]; returns [] if no valid files found.
    """
    category_dir = Path(CATEGORY_DIR)
    if test_data_file:
        p = Path(test_data_file) if Path(test_data_file).is_absolute() else category_dir / test_data_file
        return [(p, p.stem)] if p.is_file() else []
    paths = sorted(category_dir.glob(CATEGORY_BOOTSTRAP_GLOB))
    return [(p, p.stem) for p in paths if p.is_file()]


def process_test_data(
    test_data_file=None,
    output_dir=OUTPUT_DIR,
    model=SEARCH_MODEL,
    n_completions=2,
    stable_source_threshold=2,
    limit=None,
    skip_bootstrap=False,
):
    """
    Process test data files with paraphrases + n_completions multi-calls,
    and compute stable citation sources per query.

    query_item supported fields:
      - prompt (str): original query (required)
      - paraphrases (list[str]): semantic paraphrase list (optional, generated by query_generation stage)

    Cost control recommendations:
      - paraphrases=1 + n_completions=1 → 2 API calls per query
      - paraphrases=1 + n_completions=2 → 4 calls (use only when explicitly needed)
      - stable_source_threshold: recommend setting to ceil(total_runs / 2)

    Args:
        test_data_file: test data file path (relative to this script's directory); if None, process all
            ``category_bootstrap*.json`` in this directory (see config.CATEGORY_BOOTSTRAP_GLOB)
        output_dir: output directory
        model: model to use ("gemini" or "gpt5")
        n_completions: repeat call count per query variant (1 or 2)
        stable_source_threshold: minimum run count for a domain to be considered stable
        limit: if positive integer, process only first N queries (in JSON expansion order)

    Returns:
        list: list of generated result file paths
    """
    print("=" * 80)
    print(f"Step 1: Answer generation (model={model.upper()}, n_completions={n_completions})")
    print("=" * 80)

    step1_output_dir = Path(output_dir)
    step1_output_dir.mkdir(parents=True, exist_ok=True)

    resolved = _resolve_test_data_paths(test_data_file)
    if not resolved:
        if test_data_file:
            print(f"❌ Test data file not found: {test_data_file}")
        else:
            print(
                f"❌ No JSON matching {CATEGORY_BOOTSTRAP_GLOB} found in {CATEGORY_DIR}."
                f" Please run the query_generation pipeline first to generate category_*.json files."
            )
        return []

    print(f"📂 Input files ({len(resolved)}): {', '.join(p.name for p, _ in resolved)}\n")

    all_queries = []
    for test_data_path, _ in resolved:
        with open(test_data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        category = data.get("category", test_data_path.stem.replace("category_", ""))
        brand_monitoring = data.get("brand_monitoring_queries", {})
        for stage, queries in brand_monitoring.items():
            for query_item in queries:
                all_queries.append({
                    "stage": stage,
                    "category": category,
                    "prompt": query_item.get("prompt", ""),
                    "paraphrases": query_item.get("paraphrases", []),
                    "kind": query_item.get("kind", ""),
                })

    if limit is not None and limit > 0:
        all_queries = all_queries[:limit]
        print(f"📌 limit={limit}, processing first {len(all_queries)} queries only\n")

    print(f"📊 Total queries to process: {len(all_queries)}\n")

    # Group by (category, stage), preserving order
    stage_groups: dict = {}
    for q in all_queries:
        stage_groups.setdefault((q["category"], q["stage"]), []).append(q)

    result_files = []

    file_prefix = _search_output_file_prefix(model)

    # If skip_bootstrap=True and the category has non-bootstrap stages, skip stage_0
    categories_with_other_stages: set = {
        cat for (cat, stg) in stage_groups if stg != "stage_0_category_bootstrap"
    }

    for (category, stage), group in stage_groups.items():
        is_bootstrap = (stage == "stage_0_category_bootstrap")

        if skip_bootstrap and is_bootstrap and category in categories_with_other_stages:
            print(f"⏭️  [{category}] Skipping stage_0_category_bootstrap (--skip-bootstrap)\n")
            continue

        if is_bootstrap:
            # ── Bootstrap stage: one query → one file, named {gemini_|gpt_}{category}_bootstrap.json ──
            for i, query_info in enumerate(group, 1):
                original_prompt = query_info["prompt"]
                paraphrases = query_info["paraphrases"]
                kind = query_info["kind"]

                filename = f"{file_prefix}{category}_bootstrap.json"
                filepath = step1_output_dir / filename
                # Also check bootstrap/ subdirectory (files may have been moved there)
                filepath_sub = step1_output_dir / "bootstrap" / filename

                if filepath.exists() or filepath_sub.exists():
                    found = filepath if filepath.exists() else filepath_sub
                    print(f"⏭️  Skipping [{stage}] {kind or 'bootstrap'} — output already exists: {found.relative_to(step1_output_dir.parent)}\n")
                    result_files.append(str(found))
                    continue

                all_variants = [original_prompt] + paraphrases
                print(f"[{stage}] {kind or 'bootstrap'} | {len(all_variants)}×{n_completions} calls")
                print(f"  Original query: {original_prompt}")

                runs = call_model_multi_runs(all_variants, model=model, n_completions=n_completions)
                if not runs:
                    print(f"  ❌ All calls failed\n")
                    continue

                output_data = _single_query_output_dict(
                    original_prompt, kind, paraphrases, n_completions,
                    runs, stable_source_threshold,
                )
                print(f"  📌 Stable sources: {output_data['source_stability']['stable_domains']}")
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(output_data, f, indent=2, ensure_ascii=False)
                print(f"  ✅ Result saved: {filename}\n")
                result_files.append(str(filepath))

        else:
            # ── Non-bootstrap stage: entire stage merged into one file, named {gemini_|gpt_}{category}.json ──
            filename = f"{file_prefix}{category}.json"
            filepath = step1_output_dir / filename

            # Per-query resume: load existing results so failed queries can be retried.
            existing_blocks: list = []
            done_prompts: set = set()
            if filepath.exists():
                try:
                    with open(filepath, "r", encoding="utf-8") as _f:
                        _existing = json.load(_f)
                    existing_blocks = _existing.get("queries", [])
                    done_prompts = {
                        b["original_query"] for b in existing_blocks
                        if len(b.get("runs", [])) >= (1 + len(b.get("paraphrases", []))) * n_completions
                    }
                except Exception:
                    existing_blocks = []
                    done_prompts = set()

            pending = [q for q in group if q["prompt"] not in done_prompts]
            if not pending:
                print(f"⏭️  Skipping [{stage}] ({len(group)} queries all completed) — {filename}\n")
                result_files.append(str(filepath))
                continue

            if done_prompts:
                print(f"[{stage}] {len(group)} total, {len(done_prompts)} done, {len(pending)} pending: {filename}")
            else:
                print(f"[{stage}] {len(group)} queries, merging into single file: {filename}")

            query_blocks = list(existing_blocks)  # preserve already-done results
            new_count = 0
            for j, query_info in enumerate(pending, 1):
                original_prompt = query_info["prompt"]
                paraphrases = query_info["paraphrases"]
                kind = query_info["kind"]

                all_variants = [original_prompt] + paraphrases
                print(f"  [{j}/{len(pending)}] {kind} | {len(all_variants)}×{n_completions} calls")
                print(f"    Original query: {original_prompt}")

                runs = call_model_multi_runs(all_variants, model=model, n_completions=n_completions)
                if not runs:
                    print(f"    ❌ All calls failed, skipping this query\n")
                    continue
                block = _single_query_output_dict(
                    original_prompt, kind, paraphrases, n_completions,
                    runs, stable_source_threshold, stage="",
                )
                if block:
                    print(f"    📌 Stable sources: {block['source_stability']['stable_domains']}")
                    query_blocks.append(block)
                    new_count += 1
                    # Incremental save: write after every successful query so progress
                    # is not lost if the process crashes or the network drops mid-run.
                    with open(filepath, "w", encoding="utf-8") as _f:
                        json.dump({"queries": query_blocks}, _f, indent=2, ensure_ascii=False)

            if not query_blocks:
                print(f"  ❌ All calls failed for {stage}, skipping file write\n")
                continue

            if new_count == 0:
                print(f"  ⚠️  No new results (all failed), keeping original {len(existing_blocks)} entries\n")
            else:
                print(f"  ✅ Merged file saved ({new_count} new entries): {filename}\n")
            result_files.append(str(filepath))

    _ct.print_step_total("step1")
    _ct.save_step_summary("step1")
    print("=" * 80)
    print(f"Step 1 complete! {len(result_files)} file(s) written")
    print(f"Output directory: {output_dir}")

    # ── Integrity check: derive expected filenames from CATEGORY_DIR, grouped by model ──────────────
    # Use f"{prefix}{category}.json" positive matching, consistent with naming logic at lines 724/756
    _categories = sorted(
        Path(p).stem[len("category_"):]
        for p in Path(CATEGORY_DIR).glob(CATEGORY_BOOTSTRAP_GLOB)
    )
    for _ml, _mk in (("Gemini", "gemini"), ("GPT", "gpt5")):
        _prefix = _search_output_file_prefix(_mk)
        _files = [
            str(Path(output_dir) / f"{_prefix}{cat}.json")
            for cat in _categories
            if (Path(output_dir) / f"{_prefix}{cat}.json").exists()
        ]
        if _files:
            check_output_integrity(_files, n_completions=n_completions, model_label=_ml)

    # Check for unresolved vertex redirects and prompt user to run fix script
    vertex_count = 0
    for fp in result_files:
        try:
            data = json.loads(Path(fp).read_text(encoding="utf-8"))
            for q in data.get("queries", [data]):
                for run in (q.get("runs") or []):
                    for um in (run.get("url_mappings") or []):
                        if "vertexaisearch" in (um.get("real_url") or ""):
                            vertex_count += 1
        except Exception:
            pass
    if vertex_count:
        print(f"\n⚠️  {vertex_count} vertex redirect(s) could not be resolved to real URLs (real_url still points to vertex).")
        print("   This causes incomplete stable_sources statistics. Run:")
        print("   python brand_extraction_pipeline/fix_redirects.py")
        print("   (Can be run repeatedly until no unresolved redirects remain, or fix real_url manually in step1 output files)")
    print("=" * 80)
    



def check_output_integrity(result_files: list, n_completions: int = 2,
                           model_label: str = "") -> None:
    """
    Run three integrity checks on written step1 output files and print a summary report.
    model_label: optional label (e.g. "Gemini" / "GPT") to distinguish reports when called multiple times.

    A) Missing runs (physically absent)
       Run object does not exist in JSON — indicates the API failed entirely (network timeout / rate limit);
       all retries were exhausted at the time and the run was skipped.
       Impact: when step1 is re-run, that query is excluded by done_prompts (insufficient run count),
       causing the missing run to be automatically retried.

    B) Run exists but groundingMetadata is completely empty (no webSearchQueries, no groundingChunks)
       API returned a valid HTTP 200 and the model produced output, but the search tool was never triggered;
       response passed the ``if response:`` check and was saved normally.
       Impact: this run has no citation URLs and cannot be used for stable_sources / downstream search crawling.

    C) Run has groundingChunks (citation URLs) but groundingSupports missing or empty
       The model called the search tool and returned source URL list, but did not attribute specific text
       segments in the answer to those sources (segment→chunkIndices mapping missing).
       Impact: sources exist but cannot be traced to which sentence in the answer cited them,
       somewhat reducing precision of source_stability analysis.
    """
    if not result_files:
        return

    total_a = total_b = total_c = 0
    file_issues: list = []

    for fp in result_files:
        try:
            data = json.loads(Path(fp).read_text(encoding="utf-8"))
        except Exception:
            continue

        name    = Path(fp).name
        queries = data.get("queries", [data])  # bootstrap file is a single block directly

        a_missing: list = []
        b_empty:   list = []
        c_partial: list = []

        for q in queries:
            orig = q.get("original_query", "?")
            runs = q.get("runs", [])

            # ── A: physically missing runs (expected label set derived dynamically from paraphrases field) ──
            para_count   = len(q.get("paraphrases", []))
            expect_labels = ["original"] + [f"paraphrase_{i}" for i in range(1, para_count + 1)]
            present = {
                (r.get("query_label", "?"), r.get("completion_idx", "?"))
                for r in runs
            }
            expected_keys = {
                (lb, ci)
                for lb in expect_labels
                for ci in range(n_completions)
            }
            for lb, ci in sorted(expected_keys - present):
                a_missing.append(f"{lb}[{ci}]: {orig}")

            # ── B / C: per-run grounding checks ─────────────────────────────
            for run in runs:
                cands = run.get("response", {}).get("candidates", [])
                if not cands:
                    continue
                gm  = cands[0].get("groundingMetadata", {})
                wsq = gm.get("webSearchQueries", [])
                gc  = gm.get("groundingChunks", [])
                gs  = gm.get("groundingSupports", [])
                tag = f"{run.get('query_label','?')}[{run.get('completion_idx','?')}]"

                if not gc:
                    # No groundingChunks = no actual citations, two sub-cases:
                    #   - wsq also empty: model never triggered search tool
                    #   - wsq non-empty: search triggered but no citable results returned
                    reason = "no search" if not wsq else "searched, no chunks"
                    b_empty.append(f"{tag} [{reason}]: {orig}")
                elif gc and not gs:
                    c_partial.append(f"{tag} [no supports, {len(gc)} chunks]: {orig}")
                elif gc and gs:
                    cited = {
                        idx
                        for sup in gs
                        for idx in sup.get("groundingChunkIndices", [])
                    }
                    uncited = set(range(len(gc))) - cited
                    if uncited:
                        c_partial.append(
                            f"{tag} [uncited {len(uncited)}/{len(gc)} chunks]: {orig}"
                        )

        total_a += len(a_missing)
        total_b += len(b_empty)
        total_c += len(c_partial)
        if a_missing or b_empty or c_partial:
            file_issues.append((name, a_missing, b_empty, c_partial))

    # ── Print report ──────────────────────────────────────────────────────────
    label_str = f" — {model_label}" if model_label else ""
    print("\n" + "=" * 70)
    print(f"  📊 Step1 Output Integrity Check{label_str}  ({len(result_files)} files)")
    print("  A=missing runs  B=empty grounding (no search)  C=chunks present but incomplete supports")
    print("=" * 70)

    if not file_issues:
        print("  ✅ All files complete — all runs have valid grounding!")
    else:
        for name, a_missing, b_empty, c_partial in file_issues:
            parts = []
            if a_missing: parts.append(f"A:{len(a_missing)}")
            if b_empty:   parts.append(f"B:{len(b_empty)}")
            if c_partial: parts.append(f"C:{len(c_partial)}")
            print(f"\n  ⚠️  {name}  [{', '.join(parts)}]")
            for item in a_missing:
                print(f"     [A] {item}")
            for item in b_empty:
                print(f"     [B] {item}")
            for item in c_partial:
                print(f"     [C] {item}")

    print(f"\n  Summary: A={total_a} run(s) physically missing, "
          f"B={total_b} run(s) with empty grounding, "
          f"C={total_c} run(s) with incomplete supports")
    if total_a:
        print("  💡 A: Re-run step1; the fixed done_prompts check will auto-retry missing runs")
    if total_b:
        print("  💡 B: Model behavior; delete the query block and re-run to attempt triggering search")
    if total_c:
        print("  💡 C: Incomplete grounding data; stable_sources may undercount citation coverage")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step1: Gemini/GPT answer generation with search"
                                     "  |  --check-integrity runs integrity check only")
    parser.add_argument(
        "--test-file",
        default=None,
        metavar="PATH",
        help=(
            f"Test JSON path (absolute or relative to {CATEGORY_DIR})."
            f" Omit to process all {CATEGORY_BOOTSTRAP_GLOB} in {CATEGORY_DIR}"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N queries (default: all)",
    )
    parser.add_argument(
        "--model",
        choices=("gemini", "gpt5"),
        default=SEARCH_MODEL,
        help="Search model",
    )
    parser.add_argument(
        "--n-completions",
        type=int,
        default=2,
        metavar="K",
        help="Repeat call count per query variant",
    )
    parser.add_argument(
        "--skip-bootstrap",
        action="store_true",
        default=False,
        help="Skip stage_0_category_bootstrap if category has stage_1+ (no bootstrap file generated)",
    )
    parser.add_argument(
        "--check-integrity",
        action="store_true",
        default=False,
        help="Run integrity check only on all step1 files in outputs/ (grouped by gemini/gpt), no generation",
    )
    args = parser.parse_args()

    if args.check_integrity:
        # ── Standalone integrity check mode ──────────────────────────────────────────
        _categories = sorted(
            Path(p).stem[len("category_"):]
            for p in Path(CATEGORY_DIR).glob(CATEGORY_BOOTSTRAP_GLOB)
        )
        found_any = False
        for _ml, _mk in (("Gemini", "gemini"), ("GPT", "gpt5")):
            _prefix = _search_output_file_prefix(_mk)
            _files = [
                str(Path(OUTPUT_DIR) / f"{_prefix}{cat}.json")
                for cat in _categories
                if (Path(OUTPUT_DIR) / f"{_prefix}{cat}.json").exists()
            ]
            if _files:
                found_any = True
                check_output_integrity(_files, n_completions=args.n_completions,
                                       model_label=_ml)
        if not found_any:
            print(f"⚠️  No step1 output files found in {OUTPUT_DIR}")
    else:
        process_test_data(
            test_data_file=args.test_file,
            model=args.model,
            n_completions=args.n_completions,
            limit=args.limit,
            skip_bootstrap=args.skip_bootstrap,
        )
