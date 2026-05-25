"""
Step 3: Crawl referenced webpages with initial text cleaning (enhanced anti-bot version)

Anti-bot fallback strategy (tried in order):
  1. SeleniumBase UC+CDP Mode — bypasses Cloudflare / Turnstile / hCaptcha, strongest method
     page_load_strategy=none avoids renderer timeout; manually waits for content to appear
  2. curl_cffi               — TLS fingerprint spoofing, rotates through multiple browser fingerprints

Text extraction strategy (pure BeautifulSoup):
  _remove_invisible removes only absolutely invisible tags (script/style/iframe etc.) to maximize body coverage;
  extracts all potentially content-bearing nodes from <body>: heading/p/li/td/leaf div etc.;
  _locate_main_content is only used for precise structural targeting in clueweb22 schema;
  preserves [H1]/[H2] hierarchy markers and table/list structure.

Input: step2 ``*_keywords.json`` (containing ``url_mappings``, each with ``keywords``,
  ``citing_sentences``/``citing_sentences_by_run``, etc.).

Output JSON structure:
  - **Single query**: top-level is a single record with fields:
    - ``original_query``, ``paraphrases``, ``kind``, ``n_completions``: passed through from step2 for traceability
    - ``web_search_queries_by_variant``: passed through from step2
    - ``total_chunks``: equals the number of ``url_mappings`` entries (actual chunks crawled)
    - ``source_stability``: passed through from step2
    - ``successful_crawls`` / ``validated_crawls``: success count, content-validation-passed count
    - ``crawled_contents``: list, each item contains ``chunk_index``, ``real_url``,
      optional ``redirect_url``, optional ``final_url``,
      and ``domain``, ``citing_sentences``, ``keywords``,
      ``content`` (structured plain text with [H1]/[H2] hierarchy markers, [P] paragraphs,
        [LIST]/[TABLE]/[BLOCKQUOTE] prefixes, and anchor[→url] inline link markers, for step4-6),
      ``content_length``, ``success``, ``extract_method``,
      ``content_validated``, ``validation_info``, ``error``,
      ``webpage_schema`` (ClueWeb22-style structural schema with the following fields):
        - ``title``       : <title> tag content (HTML Title)
        - ``language``    : ISO 639-1 primary language code (Language Tag)
        - ``semantic_annotations``: list of semantic structure annotations (Semantic Annotations)
            each item has a type field, possible values:
              "heading"   → {type, level(1-6), text, content_char_start}
              "paragraph" → {type, text, content_char_start}
              "list"      → {type, items:[str], content_char_start}
              "table"     → {type, caption?, headers?:[str], rows:[[str]], content_char_start}
        - ``outlinks``    : anchor text + URL list (Anchor Text & Outlink)
            each item contains {text, url}; links in content also have content_char_start
  - **Multiple queries**: top-level ``{"queries": [<above objects>, ...]}``

ClueWeb22 schema reference: Overwijk et al. (2022) https://arxiv.org/abs/2211.15848 §3 Table 2
  Implemented fields: Clean Text ✓ | Semantic Annotations ✓ | Anchor Text & Outlink ✓ | Language Tag ✓
  Unimplemented fields: Raw HTML (too large) | VDOM Features (requires browser rendering infrastructure) |
             Rendered Visual Page (same) | Anchor Text & Inlink (requires cross-document processing) |
             Topic Tag (requires neural classifier)

Failure handling and incremental re-crawl: by default, if a ``*_webpages.json`` with the same name
already exists, runs incrementally; ``--no-resume`` forces full re-crawl.
"""

from curl_cffi import requests as curl_requests
from bs4 import BeautifulSoup, NavigableString
import time
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from urllib.parse import urljoin
from config import OUTPUT_DIR, REQUEST_DELAY
from url_normalize import normalize_http_url
from keyword_utils import count_matched_keywords

# ── langdetect (optional): used for webpage_schema.language detection ─────────
try:
    from langdetect import detect as _langdetect_detect
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    print("⚠️  langdetect not installed; language detection will rely solely on the <html lang> attribute (pip install langdetect)")


# ──────────────────────────────────────────────
# SeleniumBase (UC + CDP Mode, strongest anti-bot)
# ──────────────────────────────────────────────
try:
    from seleniumbase import Driver as SBDriver
    SELENIUMBASE_AVAILABLE = True
except ImportError:
    SELENIUMBASE_AVAILABLE = False
    print("⚠️  SeleniumBase not installed; UC/CDP Mode will be skipped")

# Real system Chrome paths (preferred for Cloudflare Turnstile interactive mode — more authentic fingerprint) ###
_REAL_CHROME_PATHS = [ 
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",  # macOS
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",         # Windows
    "/usr/bin/google-chrome",                                          # Linux
    "/usr/bin/google-chrome-stable",
]
_REAL_CHROME_BIN: Optional[str] = next(
    (p for p in _REAL_CHROME_PATHS if Path(p).exists()), None
)

# Persistent SeleniumBase profile: retains Cloudflare cookies across runs to accumulate trust score
_SB_PROFILE_DIR = Path.home() / ".seleniumbase_crawl_profile"
_SB_PROFILE_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
# Legacy Selenium (kept for compatibility, not primary)
# ──────────────────────────────────────────────
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False

# Pre-compiled regex
RE_WHITESPACE = re.compile(r'\s+')

# ──────────────────────────────────────────────
# User-Agent pool (covers Win/Mac/Linux × Chrome/Edge/Firefox)
# ──────────────────────────────────────────────
USER_AGENTS = [
    # Chrome 13x on Windows (latest, preferred)
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Chrome 13x on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Edge
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36 Edg/136.0.0.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
    # Firefox
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:136.0) Gecko/20100101 Firefox/136.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14.7; rv:134.0) Gecko/20100101 Firefox/134.0",
    # Safari
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Safari/605.1.15",
]

# curl_cffi fingerprint list (newest to oldest, higher versions preferred)
BROWSER_IMPERSONATES = [
    "chrome131",
    "chrome124",
    "chrome120",
    "chrome119",
    "chrome116",
    "chrome110",
    "edge101",
    "safari15_5",
    # "safari17_2" removed: curl_cffi does not support this impersonation target
]


def _metadata_from_step2_keywords(data: Dict[str, Any], total_chunks: int) -> Dict[str, Any]:
    """Pass through top-level fields from step2 ``*_keywords.json`` for experiment traceability (single query)."""
    return {
        "original_query": data.get("original_query", ""),
        "paraphrases": data.get("paraphrases") or [],
        "kind": data.get("kind", ""),
        "n_completions": data.get("n_completions"),
        "web_search_queries_by_variant": data.get("web_search_queries_by_variant"),
        "total_chunks": total_chunks,
        "source_stability": data.get("source_stability"),
    }


def _needs_fresh_crawl(old: Optional[Dict[str, Any]], mapping: Dict[str, Any]) -> bool:
    """Return True if a fresh crawl is needed. Conditions:
    - No cached result
    - Previous crawl failed (success=False or has error)
    - Previous content validation failed (content_validated=False) — crawled but quality insufficient
    - URL differs from current step2 mapping
    """
    if old is None:
        return True
    if not old.get("success") or (old.get("error") or "").strip():
        return True
    # Re-crawl if content was retrieved but failed quality validation
    if old.get("content_validated") is False:
        return True
    if (old.get("real_url") or "").strip() != (mapping.get("real_url") or "").strip():
        return True
    if not (mapping.get("real_url") or "").strip():
        if (old.get("redirect_url") or "").strip() != (mapping.get("redirect_url") or "").strip():
            return True
    return False


def _fetch_url_from_mapping(m: Dict[str, Any]) -> str:
    return (m.get("real_url") or "").strip() or (m.get("redirect_url") or "").strip()


def _compute_url_hit_rates(queries_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute URL / domain hit rates across queries.

    Returns a dict with three fields:

    ``url_hit_rates``
        High-quality (success=True and content_validated=True) URLs cited by at least 2 queries,
        sorted by hit_rate descending. H(u) = n_cited / n_queries.

    ``url_hit_rates_low_quality``
        URLs cited multiple times (≥2) by the AI but below quality threshold
        (success=False or content_validated=False) — pages repeatedly recommended by AI
        that could never be successfully crawled or pass content validation.
        Field ``quality``: ``failed_crawl`` or ``failed_validation``.

    ``domain_hit_rates``
        Per-domain hit rate: fraction of queries in which the domain has at least one
        high-quality cited URL. Only includes domains cited in at least two queries
        (multiply cited, consistent with url_hit_rates), sorted by hit_rate descending.
    """
    n_queries = len(queries_results)
    if n_queries < 2:
        return {"url_hit_rates": [], "url_hit_rates_low_quality": [], "domain_hit_rates": []}

    # url → {domain, n_hq (high-quality), n_fail_crawl, n_fail_valid}
    url_hq: Dict[str, Dict[str, Any]] = {}
    url_lq: Dict[str, Dict[str, Any]] = {}
    domain_queries: Dict[str, set] = {}

    for q_idx, q_result in enumerate(queries_results):
        seen_hq: set = set()
        seen_lq: set = set()
        seen_dom: set = set()
        for item in q_result.get("crawled_contents") or []:
            url = (item.get("real_url") or item.get("redirect_url") or "").strip()
            if not url:
                continue
            domain = item.get("domain", "")
            success = bool(item.get("success"))
            validated = bool(item.get("content_validated"))

            if success and validated:
                # High-quality
                if url not in seen_hq:
                    seen_hq.add(url)
                    if url not in url_hq:
                        url_hq[url] = {"url": url, "domain": domain, "n_cited": 1}
                    else:
                        url_hq[url]["n_cited"] += 1
                if domain and domain not in seen_dom:
                    seen_dom.add(domain)
                    domain_queries.setdefault(domain, set()).add(q_idx)
            else:
                # Low-quality: crawl failed or content validation failed
                quality = "failed_crawl" if not success else "failed_validation"
                if url not in seen_lq:
                    seen_lq.add(url)
                    if url not in url_lq:
                        url_lq[url] = {"url": url, "domain": domain,
                                       "n_cited": 1, "quality": quality}
                    else:
                        url_lq[url]["n_cited"] += 1

    def _to_list_hq(d: Dict) -> List[Dict]:
        rows = [
            {"url": v["url"], "domain": v["domain"],
             "hit_rate": round(v["n_cited"] / n_queries, 4), "n_cited": v["n_cited"]}
            for v in d.values() if v["n_cited"] >= 2
        ]
        rows.sort(key=lambda x: (-x["hit_rate"], x["url"]))
        return rows

    def _to_list_lq(d: Dict) -> List[Dict]:
        rows = [
            {"url": v["url"], "domain": v["domain"],
             "hit_rate": round(v["n_cited"] / n_queries, 4), "n_cited": v["n_cited"], "quality": v["quality"]}
            for v in d.values() if v["n_cited"] >= 2
        ]
        rows.sort(key=lambda x: (-x["hit_rate"], x["url"]))
        return rows

    domain_rows = [
        {"domain": dom,
         "hit_rate": round(len(qs) / n_queries, 4),
         "n_cited": len(qs)}
        for dom, qs in domain_queries.items()
        if len(qs) >= 2          # multiply cited: at least two queries, consistent with URL threshold
    ]
    domain_rows.sort(key=lambda x: (-x["hit_rate"], x["domain"]))

    return {
        "url_hit_rates":             _to_list_hq(url_hq),
        "url_hit_rates_low_quality": _to_list_lq(url_lq),
        "domain_hit_rates":          domain_rows,
    }


def _crawl_keywords_payload(
    crawler: "WebPageCrawler",
    citation_data: Dict[str, Any],
    prev: Optional[Dict[str, Any]],
    *,
    resume: bool,
    output_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Process one keywords JSON → one webpages result (single query or ``queries`` list).

    Multi-query file: each query is atomically written to disk immediately after completion
    (query-level incremental); at most the current query's progress is lost on crash.
    After all queries complete, ``url_hit_rates`` is written at the top level, recording
    high-quality pages cited by multiple queries (H(u) descending, multiply cited / n_cited ≥ 2).
    """
    prev_use = prev if resume else None
    qlist = citation_data.get("queries")
    if not (isinstance(qlist, list) and qlist):
        # Single-query file: no mid-run disk write needed; H(u) is meaningless (only 1 query).
        # Add empty fields to keep schema consistent with multi-query output.
        result = crawler.crawl_with_keywords(citation_data, resume_from=prev_use)
        result.setdefault("url_hit_rates", [])
        result.setdefault("url_hit_rates_low_quality", [])
        result.setdefault("domain_hit_rates", [])
        return result

    pq = (prev_use or {}).get("queries") if isinstance(prev_use, dict) else None
    done_queries: List[Dict[str, Any]] = []
    n = len(qlist)
    for qi, q in enumerate(qlist):
        result = crawler.crawl_with_keywords(
            q,
            resume_from=(pq[qi] if pq and qi < len(pq) else None),
        )
        done_queries.append(result)
        # Atomically write to disk after each query (multi-query files only)
        if output_file is not None:
            _atomic_save_json_file(output_file, {"queries": done_queries})
            print(f"  💾 [{qi + 1}/{n}] query saved to disk")

    # Compute URL / domain hit rates after all queries complete, write to top level
    hit_stats = _compute_url_hit_rates(done_queries)
    hq  = hit_stats["url_hit_rates"]
    lq  = hit_stats["url_hit_rates_low_quality"]
    dom = hit_stats["domain_hit_rates"]
    if hq:
        print(f"  🔗 Multiply cited high-quality pages: {len(hq)} "
              f"(top H={hq[0]['hit_rate']:.2f} {hq[0]['url']})")
    if lq:
        print(f"  ⚠️  Multiply cited low-quality pages (below threshold): {len(lq)}")
    if dom:
        print(f"  🌐 Domain hit rate: {len(dom)} domains, "
              f"top={dom[0]['domain']} H={dom[0]['hit_rate']:.2f}")

    return {
        "queries":                   done_queries,
        "url_hit_rates":             hq,
        "url_hit_rates_low_quality": lq,
        "domain_hit_rates":          dom,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  WebPageCrawler
# ══════════════════════════════════════════════════════════════════════════════

class WebPageCrawler:
    """
    Multi-layer anti-bot fallback crawler:
      Layer 1 — SeleniumBase UC+CDP Mode (bypasses Cloudflare)
      Layer 2 — curl_cffi TLS fingerprint spoofing (rotates browser fingerprints)
    """
    
    # Content length and quality thresholds
    MIN_CONTENT_RATIO = 1.0  # content length / citing_sentences length; 1× is sufficient –
                              # some concise pages (e.g. rtings.com) are naturally short.
                              # Previously 2.0, which incorrectly rejected borderline-valid pages.
    MIN_KEYWORD_RATIO = 0.1  ### ≥10% of per-URL keywords must match; OR ≥3 absolute matches (see _validate_content)
    MIN_MEANINGFUL_TEXT_LENGTH = 10  # Min chars for extracted text to be considered non-empty

    # HTML / text length thresholds
    MIN_VALID_HTML_BYTES = 200       # Raw HTML below this byte count is treated as empty/failed
    MIN_PARA_TEXT_LEN = 25           # Min chars per paragraph/blockquote in schema annotations
                                     # (filters out short nav labels in structured annotation output)
    MIN_LEAF_DIV_LEN = 5             # Min chars for leaf-div text extraction (much lower than
                                     # MIN_PARA_TEXT_LEN: spec fields like "Type: Mirrorless"
                                     # or "Lens mount: Nikon Z" are only ~16-19 chars but are
                                     # valuable content; only skip truly empty/trivial strings)
    LANGDETECT_SAMPLE_CHARS = 3000   # Chars sampled for language detection
    MIN_JS_RENDERED_CHARS = 300      # If extracted text < this after scroll, JS is still loading;
                                     # wait extra seconds and re-fetch page source once.
    # Block-level HTML tags: if a div contains any of these, it is a container div and not extracted as a leaf.
    # Design notes:
    #   - div must be included — parent divs are iterated before children; skipping prevents
    #     double-extraction of parent merged text and child text
    #   - form is included — form divs containing label/button/input are not body content
    _BLOCK_TAGS = frozenset({
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
        'p', 'pre', 'blockquote',
        'ul', 'ol', 'dl',
        'table', 'figure',
        'form',
        'article', 'section', 'main', 'aside', 'nav', 'header', 'footer', 'div',
    })

    # SeleniumBase driver retry configuration
    _SB_MAX_ATTEMPTS = 3
    _SB_RECONNECT_TIME = 7       # wait parameter for uc_open_with_reconnect (CF verification needs more time)
    _SB_SOLVE_CAPTCHA = True     # automatically attempt to solve captcha

    def __init__(self, timeout: int = 30, use_selenium: bool = True,
                 headless: bool = True, interactive: bool = False):
        self.timeout = timeout
        self.use_selenium = use_selenium and SELENIUMBASE_AVAILABLE
        self.headless = headless
        self.interactive = interactive  # interactive mode: opens visible browser, waits for user to handle popups
        self._sb_driver = None  # SeleniumBase Driver (lazy-initialized, reused across requests)

    # ──────────────────────────────────────────────
    # Layer 1: SeleniumBase UC + CDP Mode
    # ──────────────────────────────────────────────

    # Ordered list of CSS selectors for "accept all" buttons in major CMPs
    _CONSENT_ACCEPT_SELECTORS = (
        # OneTrust (space.com, many news/publisher sites)
        "#onetrust-accept-btn-handler",
        # Cookiebot
        "#CybotCookiebotDialogBodyButtonAccept",
        # Google Funding Choices
        ".fc-cta-consent",
        # TrustArc / TRUSTe
        "#truste-consent-button",
        # Quantcast Choice
        ".qc-cmp2-summary-buttons button:first-child",
        # Generic by aria-label
        "[aria-label='Accept all cookies']",
        "[aria-label='Accept All Cookies']",
        "[aria-label='Agree and close']",
    )
    # Lowercase button texts to auto-click (exact match)
    _CONSENT_ACCEPT_TEXTS = frozenset((
        "accept all", "accept all cookies", "accept & continue",
        "allow all", "allow all cookies", "agree", "i agree",
        "i accept", "got it", "ok", "continue", "accept",
        "agree and close", "accept cookies",
    ))

    def _dismiss_consent_dialogs(self, driver) -> None:
        """Attempt to auto-dismiss GDPR / Cookie banners by clicking "accept all" buttons.

        Strategy (tried in order):
          1. Known CMP platform selectors (OneTrust / Cookiebot / Google FC / TrustArc)
          2. Generic button text matching (Accept all / Agree / Got it / …)
          Both use timeout=1s; failures are silently ignored.
        """
        # 1. Known CMP selectors
        for sel in self._CONSENT_ACCEPT_SELECTORS:
            try:
                driver.click(sel, timeout=1)
                driver.sleep(1.2)   # wait for dialog animation to finish and page to re-layout
                return
            except Exception:
                pass
        # 2. Generic button text fallback
        try:
            for btn in driver.find_elements(By.TAG_NAME, "button"):
                try:
                    txt = (btn.text or "").lower().strip()
                    if txt in self._CONSENT_ACCEPT_TEXTS:
                        driver.execute_script("arguments[0].click();", btn)
                        driver.sleep(1.2)
                        return
                except Exception:
                    continue
        except Exception:
            pass

    def _get_sb_driver(self):
        """Get or create the SeleniumBase Driver (lazy-initialized, reused across requests).

        UC Mode (uc=True): bypasses Cloudflare/Turnstile without exposing navigator.webdriver.
        headless=False opens a visible browser, more effective against sites that detect headless UA;
        headless=True uses headless2 (--headless=new), harder to fingerprint than legacy headless.
        incognito=True: each session has no cookie history, preventing cookie-based fingerprinting.
        page_load_strategy="none": does not wait for full page load, avoids timeout on heavy JS sites.
        """
        if self._sb_driver is None:
            kwargs: Dict[str, Any] = dict(
                uc=True,
                headless2=self.headless,
                page_load_strategy="none",
            )
            if self.interactive:
                # Interactive mode: use persistent profile to accumulate Cloudflare trust cookies;
                # incognito and user_data_dir are mutually exclusive — no incognito in interactive mode.
                kwargs["user_data_dir"] = str(_SB_PROFILE_DIR)
                if _REAL_CHROME_BIN:
                    # System Chrome: do not randomize agent; UA must match the binary version
                    kwargs["binary_location"] = _REAL_CHROME_BIN
                    print(f"  [+] Using system Chrome: {_REAL_CHROME_BIN}")
                print(f"  [+] Persistent profile: {_SB_PROFILE_DIR}")
            else:
                # Batch non-interactive: incognito keeps each session clean, randomize UA
                kwargs["incognito"] = True
                kwargs["agent"] = random.choice(USER_AGENTS)
            self._sb_driver = SBDriver(**kwargs)
        return self._sb_driver

    def _reset_sb_driver(self):
        """Reset the SeleniumBase Driver (rebuild after crash/timeout)."""
        if self._sb_driver is not None:
            try:
                self._sb_driver.quit()
            except Exception:
                pass
            self._sb_driver = None

    def _fetch_with_seleniumbase(self, url: str) -> Dict[str, Any]:
        """
        Crawl using SeleniumBase UC+CDP Mode, automatically bypassing Cloudflare Turnstile.

        Two-phase strategy:
          Phase 1 (UC Mode): uc_open_with_reconnect, quickly bypasses CF JS challenge;
          Phase 2 (CDP Mode): if CF block is still detected after UC, activate CDP and retry CAPTCHA.

        page_load_strategy=none is set at driver level, so no renderer timeout here;
        only wait_for_element("body") is needed to confirm content has appeared.
        """
        result: Dict[str, Any] = {
            "success": False, "original_url": url, "final_url": None,
            "status_code": None, "content_length": 0,
            "raw_html": None, "content": None, "error": None,
            "method": "seleniumbase_uc_cdp",
        }
        try:
            driver = self._get_sb_driver()

            # Phase 1: open page in UC Mode
            # Interactive mode uses uc_open (no reconnect):
            # the "reconnect" in uc_open_with_reconnect reloads the page while waiting for manual
            # checkbox interaction, causing the verification to keep refreshing and never complete;
            # only use the reconnect version in non-interactive mode.
            if self.interactive:
                driver.uc_open(url)
            else:
                driver.uc_open_with_reconnect(url, reconnect_time=self._SB_RECONNECT_TIME)

            # Wait for body to appear (still needed in non-blocking load mode)
            try:
                driver.wait_for_element("body", timeout=min(self.timeout, 15))
            except Exception:
                pass

            html = driver.get_page_source()
            final_url = driver.get_current_url()

            # Check if still blocked by CF
            _CF_MARKERS = (
                "Just a moment", "cf-browser-verification",
                "Checking your browser", "Enable JavaScript and cookies",
                "cf_chl_opt", "ray ID", "Attention Required",
                "Please complete the security check", "DDoS protection by",
            )
            cf_blocked = bool(html and any(m in html for m in _CF_MARKERS))

            if cf_blocked:
                if self.interactive:
                    # Interactive mode: skip CDP activation, let user solve manually.
                    # Once CDP protocol is activated, APIs like window.chrome.devtools are exposed;
                    # Cloudflare Turnstile specifically checks these markers → keeps rejecting no matter how many clicks.
                    # UC mode browser (without CDP) has a fingerprint closer to a real user; one manual click usually passes.
                    print(f"\n    🧑 [Interactive] Cloudflare verification page — please click the checkbox in the browser!")
                    print(f"    🧑 URL: {url}")
                    print(f"    🧑 ⚠️  Click the checkbox only once, do not click repeatedly. Press Enter to continue after completing...")
                    try:
                        input("    >>> Press Enter to continue crawling > ")
                    except EOFError:
                        pass
                    try:
                        html = driver.get_page_source()
                        final_url = driver.get_current_url()
                        cf_blocked = bool(html and any(m in html for m in _CF_MARKERS))
                    except Exception:
                        pass
                else:
                    # Non-interactive: attempt CDP + auto-click
                    try:
                        driver.activate_cdp_mode(url)
                        driver.sleep(2.5)
                        if self._SB_SOLVE_CAPTCHA:
                            driver.uc_gui_click_captcha()
                            driver.sleep(2)
                        html = driver.get_page_source()
                        final_url = driver.get_current_url()
                        cf_blocked = bool(html and any(m in html for m in _CF_MARKERS))
                    except Exception:
                        pass

            if cf_blocked:
                result["error"] = "Still blocked by Cloudflare (CDP+CAPTCHA did not pass)"
                self._reset_sb_driver()
                return result

            # Popup handling: attempt auto-dismiss first; pause in interactive mode for other popups
            self._dismiss_consent_dialogs(driver)
            if self.interactive and not cf_blocked:
                print(f"\n    🧑 [Interactive] Page loaded: {url}")
                print(f"    🧑 Handle any other popups manually, then press Enter to continue...")
                try:
                    input("    >>> Press Enter to continue crawling > ")
                except EOFError:
                    pass  # non-interactive environment (e.g. pipe), continue immediately

            # Wait for real content to appear (prefer article/main, fall back to body) and simulate scroll
            try:
                for selector in ("article", "main", "[role='main']", "p"):
                    try:
                        driver.wait_for_element(selector, timeout=5)
                        break
                    except Exception:
                        continue
                # Multi-stage progressive scroll: trigger lazy loading + reduce bot detection risk
                # Stage 1: slowly scroll to 40%
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight * 0.4);")
                driver.sleep(random.uniform(1.2, 1.8))
                # Stage 2: continue to 75% (covers more lazy-load regions)
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight * 0.75);")
                driver.sleep(random.uniform(1.5, 2.2))
                # Stage 3: scroll back to top, wait for DOM to stabilize
                driver.execute_script("window.scrollTo(0, 0);")
                driver.sleep(random.uniform(1.2, 1.8))
                html = driver.get_page_source()
                final_url = driver.get_current_url()

                # JS deferred render detection: if extracted text is too short, body not yet injected into DOM
                if len(BeautifulSoup(html, 'html.parser').get_text()) < self.MIN_JS_RENDERED_CHARS:
                    driver.sleep(4.0)
                    html = driver.get_page_source()
                    final_url = driver.get_current_url()
            except Exception:
                pass

            result["final_url"] = final_url
            result["raw_html"] = html
            result["content_length"] = len(html) if html else 0
            result["status_code"] = 200
            result["success"] = bool(html and len(html) > self.MIN_VALID_HTML_BYTES)
            if not result["success"]:
                result["error"] = "Page content is empty"
        except Exception as e:
            err_str = str(e)
            # Renderer timeout: do not rebuild driver, mark as failed and fall through to next layer
            if "Timed out receiving message from renderer" in err_str:
                result["error"] = "Renderer timeout (page too heavy, falling back)"
            else:
                result["error"] = f"SeleniumBase error: {err_str}"
                self._reset_sb_driver()

        return result

    # ──────────────────────────────────────────────
    # Layer 2: curl_cffi TLS fingerprint spoofing
    # ──────────────────────────────────────────────

    def _fetch_with_curl_cffi(self, url: str, impersonate: str) -> Dict[str, Any]:
        """Crawl URL with the specified browser fingerprint (curl_cffi TLS spoofing)."""
        result: Dict[str, Any] = {
            "success": False, "original_url": url, "final_url": None,
            "status_code": None, "content_length": 0,
            "raw_html": None, "content": None, "error": None,
            "method": f"curl_cffi/{impersonate}",
        }
        headers = {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en,*;q=0.5", ###
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Cache-Control": "max-age=0",
        }
        try:
            response = curl_requests.get(
                url,
                headers=headers,
                impersonate=impersonate,
                timeout=self.timeout,
                allow_redirects=True,
            )
            result["status_code"] = response.status_code
            result["final_url"] = str(response.url) if response.url else url
            result["content_length"] = len(response.content)

            if response.status_code == 200:
                result["raw_html"] = response.text
                result["success"] = True
            elif response.status_code == 403 and (
                "Just a moment" in response.text or "cf-browser-verification" in response.text
            ):
                result["error"] = f"Blocked by Cloudflare (403)"
            elif response.status_code == 429:
                result["error"] = "Rate limited (429)"
            elif response.status_code == 503:
                result["error"] = "Service unavailable (503)"
            else:
                result["error"] = f"HTTP {response.status_code}"
        except Exception as e:
            result["error"] = str(e)

        return result

    # ──────────────────────────────────────────────
    # Text extraction & validation
    # ──────────────────────────────────────────────

    @staticmethod
    def _detect_page_block(html: str) -> Optional[str]:
        """Detect various block/error pages; returns a description string, or None if page is normal.

        Covers three categories:
        1. Frontend / application crashes (React, Next.js, webpack errors)
        2. CDN / reverse-proxy hard blocks (Varnish 405, CF 403, Access Denied)
        3. Soft access restrictions (paywall, login wall) — returns HTTP 200 but no target content;
           no fingerprint rotation will retrieve the actual article; mark as failed immediately and skip retry.
        """
        if not html:
            return None
        snippet = html[:8000]

        # 1. Frontend / application crashes
        _app_errors = (
            "useState is not defined",
            "ReferenceError: ",
            "TypeError: Cannot read propert",
            "Application error: a client-side exception",   # Next.js
            "ChunkLoadError",                               # webpack chunk load failure
            "Oops! Something went wrong",
        )
        if any(m in snippet for m in _app_errors):
            return "Frontend crash / application error"

        # 2. CDN / reverse-proxy hard blocks
        _cdn_blocks = (
            "Varnish cache server",                         # Varnish (e.g. digidirect.com.au 405)
            "Error 405 Not allowed",
            "403 Forbidden",
            "Access Denied",
            "This site can't be reached",
            "Enable JavaScript and cookies to continue",    # Cloudflare interstitial
        )
        if any(m in snippet for m in _cdn_blocks):
            return "CDN / reverse-proxy hard block"

        # 3. Soft blocks: paywall / login wall (HTTP 200 but no article content)
        _soft_blocks = (
            "Member-only story",                            # Medium
            "This story is only for Medium members",
            "Subscribe to continue reading",
            "Sign up to read this story",
            "Get unlimited access",
            "This content is for subscribers",
            "Please sign in to read",
            "Create a free account to continue",
            "You've reached your free article limit",
            "This article is for paying members",
        )
        if any(m in snippet for m in _soft_blocks):
            return "Paywall / login wall (soft block)"

        return None

    @staticmethod
    def _remove_invisible(soup) -> None:
        """Remove only tags that absolutely cannot contain visible text, and HTML comments.

        Design principle: preserve all noise rather than risk removing any potential body content.
        nav/header/footer/aside etc. are NOT removed here — whether they are noise depends
        on the specific site and cannot be determined universally.

        Known limitation: <text> elements inside <svg> (chart axis labels, data annotations)
        are also removed. In practice these texts are usually duplicated in body p/table elements;
        this trade-off is acceptable.
        """
        for tag in soup(['script', 'style', 'noscript', 'meta', 'link',
                         'iframe', 'embed', 'object', 'canvas', 'svg',
                         'template', 'picture']):
            tag.decompose()
        from bs4 import Comment
        for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
            comment.extract()

    def _get_text_with_links(
        self, node: Any, outlinks_collector: Optional[List[Dict[str, str]]] = None,
        base_url: str = "",
    ) -> str:
        """Recursively extract text from a BS4 node, inlining <a href> tags as ``anchor[→url]`` markers.

        Also appends found links to outlinks_collector (if not None).
        Return value is whitespace-normalized.
        """
        parts: List[str] = []

        def _walk(n: Any) -> None:
            for child in n.children:
                if isinstance(child, NavigableString):
                    parts.append(str(child))
                elif child.name == 'a':
                    href = (child.get('href') or '').strip()
                    inner = RE_WHITESPACE.sub(
                        ' ', child.get_text(separator=' ', strip=True)
                    ).strip()
                    if href and not href.startswith('#') and \
                            not href.lower().startswith('javascript:'):
                        href = urljoin(base_url, href) if base_url else (
                            'https:' + href if href.startswith('//') else href)
                        parts.append(f"{inner}[→{href}]" if inner else f"[→{href}]")
                        if outlinks_collector is not None and inner:
                            outlinks_collector.append({"text": inner, "url": href})
                    elif inner:
                        parts.append(inner)
                elif child.name:
                    _walk(child)

        _walk(node)
        return RE_WHITESPACE.sub(' ', ''.join(parts)).strip()

    def _extract_page_content(self, html: str, base_url: str = "") -> Tuple[str, Dict[str, Any]]:
        """Single DOM traversal that simultaneously produces structured ``content`` and ClueWeb22-style ``webpage_schema``.

        Improvements over the old two-pass approach:
          - ``content`` includes [H1]-[H6] / [P] / [LIST] / [TABLE] / [BLOCKQUOTE] prefixes,
            and ``anchor[→url]`` inline link markers (only links inside semantic blocks).
          - ``semantic_annotations[i]`` adds a ``content_char_start`` field (char offset in content).
          - ``outlinks`` entries from within content have a ``content_char_start`` field;
            links outside content (added via full <a> scan) do not have this field.

        Returns:
            (content_str, schema_dict)
        """
        schema: Dict[str, Any] = {
            "title": "",
            "language": "unknown",
            "semantic_annotations": [],
            "outlinks": [],
        }
        content_str = ""

        try:
            soup = BeautifulSoup(html, 'html.parser')

            # ── 1. Title ──────────────────────────────────────────────────────
            title_tag = soup.find('title')
            if title_tag:
                schema["title"] = RE_WHITESPACE.sub(
                    ' ', title_tag.get_text(strip=True)
                ).strip()

            # ── 2. Language ───────────────────────────────────────────────────
            html_tag = soup.find('html')
            if html_tag and html_tag.get('lang'):
                schema["language"] = str(html_tag['lang']).split('-')[0].lower()
            elif LANGDETECT_AVAILABLE:
                try:
                    sample = soup.get_text()[:self.LANGDETECT_SAMPLE_CHARS]
                    schema["language"] = _langdetect_detect(sample)
                except Exception:
                    pass

            # ── 3. Remove invisible tags ──────────────────────────────────────
            self._remove_invisible(soup)
            main = soup.body or soup

            # ── 4. Unified DOM walk — document order ──────────────────────────
            # Single recursive pass: semantic elements AND leaf divs are emitted
            # in their actual document order so content_blocks faithfully mirrors
            # the original HTML structure.  ann_block_indices maps each
            # annotation (index into `annotations`) to its block (index into
            # `content_blocks`); these diverge whenever leaf divs appear before
            # or between semantic elements.
            content_blocks: List[str] = []          # text blocks for content join
            annotations: List[Dict[str, Any]] = []  # schema entries (semantic only)
            ann_block_indices: List[int] = []        # content_block index per annotation
            outlinks_inline: List[Dict[str, str]] = []  # links collected during walk

            def _clean(tag: Any) -> str:
                return RE_WHITESPACE.sub(
                    ' ', tag.get_text(separator=' ', strip=True)
                ).strip()

            def _linked(tag: Any) -> str:
                return self._get_text_with_links(tag, outlinks_inline, base_url=base_url)

            _SEM_NAMES: frozenset = frozenset([
                'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre',
                'ul', 'ol', 'dl', 'table', 'blockquote', 'figcaption',
            ])

            def _handle_semantic(tag: Any) -> None:
                """Process one semantic element; append block+annotation in document order."""
                name = tag.name
                block_text: Optional[str] = None
                annotation: Optional[Dict[str, Any]] = None

                if name in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
                    clean = _clean(tag)
                    if clean:
                        level = int(name[1])
                        block_text = f"[{name.upper()}] {_linked(tag)}"
                        annotation = {"type": "heading", "level": level, "text": clean}

                elif name in ('p', 'pre'):
                    clean = _clean(tag)
                    if clean and len(clean) >= self.MIN_PARA_TEXT_LEN:
                        block_text = f"[P] {_linked(tag)}"
                        annotation = {"type": "paragraph", "text": clean}

                elif name in ('ul', 'ol'):
                    items_clean: List[str] = []
                    items_linked: List[str] = []
                    for li in tag.find_all('li', recursive=False):
                        lc = _clean(li)
                        if lc:
                            items_clean.append(lc)
                            items_linked.append(
                                self._get_text_with_links(li, outlinks_inline, base_url=base_url)
                            )
                    if items_clean:
                        block_text = "[LIST]\n" + "\n".join(
                            f"• {i}" for i in items_linked
                        )
                        annotation = {"type": "list", "items": items_clean}

                elif name == 'dl':
                    items_clean = []
                    items_linked = []
                    for child in tag.find_all(['dt', 'dd'], recursive=False):
                        lc = _clean(child)
                        if lc:
                            prefix = "▸ " if child.name == 'dt' else "  "
                            items_clean.append(prefix + lc)
                            items_linked.append(
                                prefix + self._get_text_with_links(child, outlinks_inline, base_url=base_url)
                            )
                    if items_clean:
                        block_text = "[LIST]\n" + "\n".join(
                            f"• {i}" for i in items_linked
                        )
                        annotation = {"type": "list", "items": items_clean}

                elif name == 'table':
                    entry: Dict[str, Any] = {"type": "table"}
                    table_lines: List[str] = []

                    cap_tag = tag.find('caption')
                    if cap_tag:
                        cap = _clean(cap_tag)
                        if cap:
                            entry["caption"] = cap
                            cap_linked = self._get_text_with_links(cap_tag, outlinks_inline, base_url=base_url)
                            table_lines.append(f"[CAPTION] {cap_linked}")

                    thead = tag.find('thead')
                    if thead:
                        th_tags = [th for th in thead.find_all(['th', 'td'])
                                   if th.get_text(strip=True)]
                        headers = [_clean(th) for th in th_tags]
                        if headers:
                            entry["headers"] = headers
                            headers_linked = [
                                self._get_text_with_links(th, outlinks_inline, base_url=base_url)
                                for th in th_tags
                            ]
                            table_lines.append(" | ".join(headers_linked))
                    elif tag.find('th'):
                        th_tags = [th for th in tag.find_all('th')
                                   if th.get_text(strip=True)]
                        headers = [_clean(th) for th in th_tags]
                        if headers:
                            entry["headers"] = headers
                            headers_linked = [
                                self._get_text_with_links(th, outlinks_inline, base_url=base_url)
                                for th in th_tags
                            ]
                            table_lines.append(" | ".join(headers_linked))

                    tbody = tag.find('tbody') or tag
                    has_thead_fallback = (not tag.find('thead') and tag.find('th'))
                    for tr in tbody.find_all('tr'):
                        if has_thead_fallback and not tr.find('td'):
                            continue
                        td_tags = [td for td in tr.find_all(['td', 'th'])
                                   if td.get_text(strip=True)]
                        cells = [_clean(td) for td in td_tags]
                        if cells:
                            entry.setdefault("rows", []).append(cells)
                            cells_linked = [
                                self._get_text_with_links(td, outlinks_inline, base_url=base_url)
                                for td in td_tags
                            ]
                            table_lines.append(" | ".join(cells_linked))

                    if "rows" in entry or "headers" in entry:
                        block_text = "[TABLE]\n" + "\n".join(table_lines)
                        annotation = entry

                elif name in ('blockquote', 'figcaption'):
                    clean = _clean(tag)
                    if clean and len(clean) >= self.MIN_PARA_TEXT_LEN:
                        block_text = f"[BLOCKQUOTE] {_linked(tag)}"
                        annotation = {"type": "paragraph", "text": clean}

                if block_text is not None and annotation is not None:
                    ann_block_indices.append(len(content_blocks))
                    content_blocks.append(block_text)
                    annotations.append(annotation)

            def _walk_dom(node: Any) -> None:
                """Depth-first walk in document order.

                Semantic elements are handled directly without recursing into
                them (their children are extracted by the handler).  Container
                divs are recursed into; leaf divs (no block-level children) are
                captured as plain-text blocks at their correct position.  All
                other containers (section, article, etc.) are recursed into
                transparently.
                """
                for child in node.children:
                    if not hasattr(child, 'name') or not child.name:
                        continue
                    name = child.name
                    if name in _SEM_NAMES:
                        _handle_semantic(child)
                    elif name == 'div':
                        if any(child.find(bt) for bt in self._BLOCK_TAGS):
                            _walk_dom(child)
                        else:
                            cln = _clean(child)
                            if cln and len(cln) >= self.MIN_LEAF_DIV_LEN:
                                content_blocks.append(
                                    self._get_text_with_links(child, outlinks_inline, base_url=base_url)
                                )
                    else:
                        _walk_dom(child)

            # ── 5. Execute the walk ───────────────────────────────────────────
            _walk_dom(main)

            # ── 6. Build content string and track char offsets ─────────────────
            block_char_starts: List[int] = []
            char_cursor = 0
            for block in content_blocks:
                block_char_starts.append(char_cursor)
                char_cursor += len(block) + 2  # +2 for '\n\n' separator

            content_str = '\n\n'.join(content_blocks)

            # Assign content_char_start to schema annotations
            for idx, ann in enumerate(annotations):
                ann["content_char_start"] = block_char_starts[ann_block_indices[idx]]
            schema["semantic_annotations"] = annotations

            # ── 7. Outlinks: inline links first, then remaining from full pass ──
            seen_keys: set = set()
            merged_outlinks: List[Dict[str, str]] = []

            # Inline outlinks — search for their position in content_str
            for ol in outlinks_inline:
                key = (ol["text"], ol["url"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                marker = f"{ol['text']}[→{ol['url']}]"
                pos = content_str.find(marker)
                if pos >= 0:
                    ol["content_char_start"] = pos
                merged_outlinks.append(ol)

            # Full link pass to capture links outside semantic elements
            for a in main.find_all('a', href=True):
                href = (a.get('href') or '').strip()
                if not href or href.startswith('#') or \
                        href.lower().startswith('javascript:'):
                    continue
                href = urljoin(base_url, href) if base_url else (
                    'https:' + href if href.startswith('//') else href)
                anchor = RE_WHITESPACE.sub(
                    ' ', a.get_text(separator=' ', strip=True)
                ).strip()
                if anchor:
                    key = (anchor, href)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        merged_outlinks.append({"text": anchor, "url": href})

            schema["outlinks"] = merged_outlinks

        except Exception as e:
            print(f"    ⚠️ Page content extraction failed: {e}")

        return content_str, schema

    # _extract_text_with_beautifulsoup has been removed; _extract_clueweb22_schema is deprecated
    # and retained below for reference only. Both have been superseded by _extract_page_content.

    def _extract_clueweb22_schema(self, html: str) -> Dict[str, Any]:
        """Deprecated: use _extract_page_content instead. Retained for reference only; not called in main flow.
        Extracts ClueWeb22-style webpage structure schema.

        Returned fields:
          title       : <title> tag content (HTML Title)
          language    : ISO 639-1 primary language code (Language Tag)
          semantic_annotations : list of semantic structure annotations (Semantic Annotations)
            - {"type": "heading",   "level": 1-4, "text": str}
            - {"type": "paragraph", "text": str}
            - {"type": "list",      "items": [str, ...]}
            - {"type": "table",     "caption"?: str, "headers"?: [str], "rows": [[str]]}
          outlinks    : anchor text + URLs from body content (Anchor Text & Outlink), each {"text": str, "url": str}
        """
        schema: Dict[str, Any] = {
            "title": "",
            "language": "unknown",
            "semantic_annotations": [],
            "outlinks": [],
        }
        try:
            soup = BeautifulSoup(html, 'html.parser')

            # ── 1. HTML Title ──────────────────────────────────────────────────
            title_tag = soup.find('title')
            if title_tag:
                schema["title"] = RE_WHITESPACE.sub(' ', title_tag.get_text(strip=True)).strip()

            # ── 2. Language Tag ────────────────────────────────────────────────
            html_tag = soup.find('html')
            if html_tag and html_tag.get('lang'):
                schema["language"] = str(html_tag['lang']).split('-')[0].lower()
            elif LANGDETECT_AVAILABLE:
                try:
                    sample = soup.get_text()[:self.LANGDETECT_SAMPLE_CHARS]
                    schema["language"] = _langdetect_detect(sample)
                except Exception:
                    pass

            # ── 3. Remove invisible tags (maximize body coverage, same as text extraction) ──
            self._remove_invisible(soup)
            main = soup.body or soup

            # ── 4. Semantic Annotations ────────────────────────────────────────
            annotations: List[Dict[str, Any]] = []
            processed_ids: set = set()   # ids of container tags already expanded

            for tag in main.find_all(
                ['h1', 'h2', 'h3', 'h4', 'h5', 'h6',
                 'p', 'pre',
                 'ul', 'ol', 'dl', 'table',
                 'blockquote', 'figcaption']
            ):
                # find_all never returns duplicates; only parent-check is needed
                if id(tag.parent) in processed_ids:
                    continue

                name = tag.name

                if name in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
                    text = RE_WHITESPACE.sub(' ', tag.get_text(separator=' ', strip=True)).strip()
                    if text:
                        annotations.append({
                            "type": "heading",
                            "level": int(name[1]),  # name = "h1".."h6", name[1] is the digit
                            "text": text,
                        })

                elif name in ('p', 'pre'):
                    text = RE_WHITESPACE.sub(' ', tag.get_text(separator=' ', strip=True)).strip()
                    if text and len(text) >= self.MIN_PARA_TEXT_LEN:
                        annotations.append({"type": "paragraph", "text": text})

                elif name in ('ul', 'ol'):
                    processed_ids.add(id(tag))
                    items: List[str] = []
                    for li in tag.find_all('li', recursive=False):
                        li_text = RE_WHITESPACE.sub(' ', li.get_text(separator=' ', strip=True)).strip()
                        if li_text:
                            items.append(li_text)
                    if items:
                        annotations.append({"type": "list", "items": items})

                elif name == 'dl':
                    # Definition list: <dt> = term, <dd> = description
                    # ClueWeb22 §3 explicitly lists <dl> alongside <ul>/<ol> as List elements.
                    processed_ids.add(id(tag))
                    items = []
                    for child in tag.find_all(['dt', 'dd'], recursive=False):
                        child_text = RE_WHITESPACE.sub(' ', child.get_text(separator=' ', strip=True)).strip()
                        if child_text:
                            # Prefix term with "• " to distinguish from its description
                            prefix = "▸ " if child.name == 'dt' else "  "
                            items.append(prefix + child_text)
                    if items:
                        annotations.append({"type": "list", "items": items})

                elif name == 'table':
                    processed_ids.add(id(tag))
                    entry: Dict[str, Any] = {"type": "table"}

                    cap_tag = tag.find('caption')
                    if cap_tag:
                        entry["caption"] = RE_WHITESPACE.sub(
                            ' ', cap_tag.get_text(separator=' ', strip=True)
                        ).strip()

                    thead = tag.find('thead')
                    if thead:
                        entry["headers"] = [
                            RE_WHITESPACE.sub(' ', th.get_text(separator=' ', strip=True)).strip()
                            for th in thead.find_all(['th', 'td'])
                            if th.get_text(strip=True)
                        ]
                    elif tag.find('th'):
                        entry["headers"] = [
                            RE_WHITESPACE.sub(' ', th.get_text(separator=' ', strip=True)).strip()
                            for th in tag.find_all('th')
                            if th.get_text(strip=True)
                        ]

                    tbody = tag.find('tbody') or tag
                    _has_thead_fallback = (not tag.find('thead') and tag.find('th'))
                    rows: List[List[str]] = []
                    for tr in tbody.find_all('tr'):
                        if _has_thead_fallback and not tr.find('td'):
                            continue  # skip pure-header row
                        cells = [
                            RE_WHITESPACE.sub(' ', td.get_text(separator=' ', strip=True)).strip()
                            for td in tr.find_all(['td', 'th'])
                        ]
                        cells = [c for c in cells if c]
                        if cells:
                            rows.append(cells)
                    if rows:
                        entry["rows"] = rows

                    if "rows" in entry or "headers" in entry:
                        annotations.append(entry)

                elif name in ('blockquote', 'figcaption'):
                    # Mark as processed so block-level children are not re-extracted
                    processed_ids.add(id(tag))
                    text = RE_WHITESPACE.sub(' ', tag.get_text(separator=' ', strip=True)).strip()
                    if text and len(text) >= self.MIN_PARA_TEXT_LEN:
                        annotations.append({"type": "paragraph", "text": text})

            schema["semantic_annotations"] = annotations

            # ── 5. Anchor Text & Outlinks ──────────────────────────────────────
            outlinks: List[Dict[str, str]] = []
            for a in main.find_all('a', href=True):
                href = (a.get('href') or '').strip()
                if not href or href.startswith('#') or href.lower().startswith('javascript:'):
                    continue
                if href.startswith('//'):
                    href = 'https:' + href
                anchor_text = RE_WHITESPACE.sub(' ', a.get_text(separator=' ', strip=True)).strip()
                if anchor_text:
                    outlinks.append({"text": anchor_text, "url": href})
            schema["outlinks"] = outlinks

        except Exception as e:
            print(f"    ⚠️ ClueWeb22 schema extraction failed: {e}")

        return schema


    def _validate_content(self, text: str, keywords: List[str],
                          citing_sentences_length: int) -> Tuple[bool, Dict[str, Any]]:
        """Validate extracted content quality."""
        text_length = len(text) if text else 0
        validation_info = {
            'keywords_matched': 0,
            'keywords_total': len(keywords),
            'content_length': text_length,
            'citing_length': citing_sentences_length,
            'content_ratio': 0,
            'keyword_ratio': 0,
            'issues': [],
        }

        if not text or text_length < self.MIN_MEANINGFUL_TEXT_LENGTH:
            validation_info['issues'].append('content too short')
            return False, validation_info

        if keywords:
            matched = count_matched_keywords(text, keywords)
            validation_info['keywords_matched'] = matched
            validation_info['keyword_ratio'] = matched / len(keywords)
            # Pass if ratio meets threshold OR absolute match count ≥ 3.
            # When a URL accumulates many keywords (multiple entities in same chunk),
            # matching 3+ distinct keywords is sufficient evidence the page is relevant.
            ratio_ok = validation_info['keyword_ratio'] >= self.MIN_KEYWORD_RATIO
            abs_ok = matched >= 3
            if not (ratio_ok or abs_ok):
                validation_info['issues'].append(f'low keyword match ratio ({matched}/{len(keywords)})')

        if citing_sentences_length > 0:
            validation_info['content_ratio'] = text_length / citing_sentences_length
            if validation_info['content_ratio'] < self.MIN_CONTENT_RATIO:
                validation_info['issues'].append(
                    f'content too short relative to citing sentences (ratio: {validation_info["content_ratio"]:.1f} < {self.MIN_CONTENT_RATIO})'
                )

        return len(validation_info['issues']) == 0, validation_info

    def _process_fetch_result(self, result: Dict[str, Any], keywords: List[str],
                               citing_length: int) -> Dict[str, Any]:
        """Process a crawl result: extract text and validate quality."""
        if not result.get("success") or not result.get("raw_html"):
            return result

        # Raw HTML layer check: crash page / CDN block / paywall → mark immediately, skip retry
        block_reason = self._detect_page_block(result["raw_html"])
        if block_reason:
            result["success"] = False
            result["error"] = block_reason
            del result["raw_html"]
            return result

        text, webpage_schema = self._extract_page_content(
            result["raw_html"], base_url=result.get("real_url", "")
        )
        extract_method = "beautifulsoup"

        if not text:
            result["success"] = False
            result["error"] = "Text extraction returned empty"
            del result["raw_html"]
            return result

        # Text-layer second check (handles error text injected into DOM after JS render)
        block_reason = self._detect_page_block(text)
        if block_reason:
            result["success"] = False
            result["error"] = block_reason
            del result["raw_html"]
            return result

        is_valid, validation = self._validate_content(text, keywords, citing_length)
        result["content"] = text
        result["webpage_schema"] = webpage_schema
        result["extract_method"] = extract_method
        result["validation"] = validation
        result["content_validated"] = is_valid
        del result["raw_html"]
        return result

    # ──────────────────────────────────────────────
    # Main entry: multi-layer fallback crawl
    # ──────────────────────────────────────────────

    def extract_url_content(self, url: str, max_curl_retries: int = 3,
                            keywords: Optional[List[str]] = None,
                            citing_length: int = 0) -> Dict[str, Any]:
        """
        Two-layer fallback crawl:
          Layer 1: SeleniumBase UC+CDP (up to _SB_MAX_ATTEMPTS attempts)
                   page_load_strategy=none, no renderer wait, avoids timeout on heavy JS sites
          Layer 2: curl_cffi multi-fingerprint (up to max_curl_retries attempts)

        citing_length: max total char length of sentences citing this URL in a single AI run,
                       used for content_ratio validation (crawled content should be >= 2× citing_length).
                       Pre-computed from citing_sentences_by_run by the caller.
        """
        print(f"    🌐 Fetching: {url}")

        keywords = keywords or []
        if keywords:
            print(f"    📝 Validation keywords: {', '.join(keywords)}")
        last_result: Optional[Dict[str, Any]] = None
        best_result: Optional[Dict[str, Any]] = None  # best result with content but below validation threshold

        # ── Layer 1: SeleniumBase UC + CDP ──
        if self.use_selenium:
            # Interactive mode: user handles it once; retrying would not help
            sb_max = 1 if self.interactive else self._SB_MAX_ATTEMPTS
            for attempt in range(sb_max):
                print(f"    🛡️  SeleniumBase UC+CDP attempt {attempt + 1}/{self._SB_MAX_ATTEMPTS}")
                result = self._fetch_with_seleniumbase(url)
                last_result = result

                if result["success"]:
                    result = self._process_fetch_result(result, keywords, citing_length)
                    if result.get("content_validated"):
                        print(f"    ✅ SeleniumBase succeeded (layer 1)")
                        return result
                    err = result.get("error", "")
                    issues = ", ".join(result.get("validation", {}).get("issues", []))
                    if err:  # error set by _process_fetch_result → error page detected
                        print(f"    🚫 SeleniumBase blocked / error page: {err}")
                        break  # no point retrying same fingerprint against an error page
                    print(f"    ⚠️ SeleniumBase content quality insufficient ({issues})")
                    if result.get("content"):
                        cur_ratio = result.get("validation", {}).get("keyword_ratio", 0)
                        if best_result is None or cur_ratio > best_result.get("validation", {}).get("keyword_ratio", 0):
                            best_result = result
                else:
                    err = result.get("error", "")
                    print(f"    ⚠️ SeleniumBase failed: {err}")
                    if "Renderer timeout" in err:
                        break

                if attempt < self._SB_MAX_ATTEMPTS - 1:
                    time.sleep(random.uniform(1.5, 3.5))

            print(f"    🔄 SeleniumBase falling back to curl_cffi (layer 2)")

        # ── Layer 2: curl_cffi multi-fingerprint ──
        impersonates = random.sample(BROWSER_IMPERSONATES, min(max_curl_retries, len(BROWSER_IMPERSONATES)))
        for i, impersonate in enumerate(impersonates):
            print(f"    🔧 curl_cffi [{impersonate}] attempt {i + 1}/{len(impersonates)}")
            result = self._fetch_with_curl_cffi(url, impersonate)
            last_result = result

            if result["success"]:
                result = self._process_fetch_result(result, keywords, citing_length)
                if result.get("content_validated"):
                    print(f"    ✅ curl_cffi succeeded (layer 2)")
                    return result
                err = result.get("error", "")
                issues = ", ".join(result.get("validation", {}).get("issues", []))
                if err:  # error page detected after extraction
                    print(f"    🚫 curl_cffi [{impersonate}] blocked / error page: {err}")
                    break
                print(f"    ⚠️ curl_cffi [{impersonate}] content quality insufficient ({issues})")
                if result.get("content"):
                    cur_ratio = result.get("validation", {}).get("keyword_ratio", 0)
                    if best_result is None or cur_ratio > best_result.get("validation", {}).get("keyword_ratio", 0):
                        best_result = result
            else:
                err = result.get("error", "")
                # HTTP 4xx/5xx from CDN (Varnish 405, CF 403, etc.) — no point cycling
                # through more fingerprints for a server-side policy block
                is_cdn_block = any(
                    x in err for x in ("HTTP 4", "HTTP 5", "Blocked by Cloudflare", "Rate limited")
                )
                icon = "🚫" if is_cdn_block else "⚠️"
                print(f"    {icon} curl_cffi [{impersonate}]: {err}")
                if is_cdn_block:
                    break

            if i < len(impersonates) - 1:
                time.sleep(random.uniform(1.0, 2.5))

        # Return best available result even if validation not fully passed
        if best_result:
            print(f"    ⚠️ Returning best available result (quality below threshold)")
            return best_result

        print(f"    ❌ All methods failed")
        return last_result or {"success": False, "error": "All methods failed"}

    # ──────────────────────────────────────────────
    # Result construction
    # ──────────────────────────────────────────────

    def _create_crawled_item(self, url_mapping: Dict, content_result: Dict[str, Any],
                             keywords: List[str]) -> Dict[str, Any]:
        """
        Build a crawled result item.

        ``real_url`` matches step2 ``url_mappings`` (canonical resolved URL); not overwritten by browser ``final_url``.
        ``redirect_url`` is written only when step2 did not provide ``real_url``.
        ``final_url`` is written only when the final fetch URL differs from the baseline URL after normalization.
        """
        content = content_result.get("content", "")
        real = (url_mapping.get("real_url") or "").strip()
        redirect_url = (url_mapping.get("redirect_url") or "").strip()
        final = (content_result.get("final_url") or "").strip()
        base = real or redirect_url

        item: Dict[str, Any] = {
            "chunk_index": url_mapping["chunk_index"],
            "real_url": real,
            "domain": url_mapping.get("domain", ""),
            "citing_sentences": url_mapping.get("citing_sentences") or [],
            "citing_sentences_by_run": url_mapping.get("citing_sentences_by_run") or {},
            "keywords": keywords,
            "content": content,
            "webpage_schema": content_result.get("webpage_schema", {}),
            "content_length": len(content) if content else 0,
            "success": content_result.get("success", False),
            "extract_method": content_result.get("extract_method"),
            "content_validated": content_result.get("content_validated", False),
            "validation_info": content_result.get("validation", {}),
            "error": content_result.get("error"),
        }
        if not real and redirect_url:
            item["redirect_url"] = redirect_url
        if final and base and normalize_http_url(final) != normalize_http_url(base):
            item["final_url"] = final
        return item

    def crawl_with_keywords(self, data: Dict, resume_from: Optional[Dict] = None) -> Dict:
        """Crawl using pre-extracted keywords; incrementally merges by chunk if ``resume_from`` is provided."""
        url_mappings = data["url_mappings"]
        n = len(url_mappings)

        prev_by_chunk: Dict[int, Dict[str, Any]] = {}
        if resume_from:
            for c in resume_from.get("crawled_contents") or []:
                idx = c.get("chunk_index")
                if isinstance(idx, int):
                    prev_by_chunk[idx] = c

        cache_skipped = 0      # chunks reused from previous run (already good)
        no_kw_skipped = 0      # chunks with no keywords from step2 (never crawled)
        print(
            f"  📊 {n} pages"
            + (f" (incremental cache: {len(prev_by_chunk)} entries)" if resume_from else "")
        )

        crawled_contents: List[Dict[str, Any]] = []
        for i, url_mapping in enumerate(url_mappings, 1):
            chunk_index = url_mapping["chunk_index"]
            old = prev_by_chunk.get(chunk_index)

            if not _needs_fresh_crawl(old, url_mapping):
                print(f"  [{i}/{n}] chunk {chunk_index} ⏭️ skipped (cached)")
                crawled_contents.append(dict(old))
                cache_skipped += 1
                continue

            keywords = url_mapping.get("keywords", [])

            # step2 extracted no entities from this chunk's citing sentences → no keywords, skip crawl.
            # Note: on resume, such chunks have success=False and trigger _needs_fresh_crawl=True,
            # but re-evaluated here as not keywords → skipped again, no network request made.
            if not keywords:
                print(f"  [{i}/{n}] chunk {chunk_index} ⏩ no keywords, skipping crawl")
                skipped_item = self._create_crawled_item(
                    url_mapping,
                    {"success": False, "error": "step2 extracted no entities; no keywords; skipping crawl"},
                    [],
                )
                crawled_contents.append(skipped_item)
                no_kw_skipped += 1
                continue

            print(f"  [{i}/{n}] chunk {chunk_index} crawling")

            fetch_url = _fetch_url_from_mapping(url_mapping)
            # Use max citing sentence length from a single run as content_ratio baseline,
            # to avoid inflation when multiple runs are merged.
            citing_sentences_by_run: Dict[str, List[str]] = url_mapping.get("citing_sentences_by_run") or {}
            if citing_sentences_by_run:
                max_citing_length = max(
                    (sum(len(s) for s in sents) for sents in citing_sentences_by_run.values() if sents),
                    default=0,
                )
            else:
                max_citing_length = sum(len(s) for s in (url_mapping.get("citing_sentences") or []))
            content_result = self.extract_url_content(
                fetch_url,
                keywords=keywords,
                citing_length=max_citing_length,
            )

            crawled_item = self._create_crawled_item(url_mapping, content_result, keywords)
            crawled_contents.append(crawled_item)

            if i < n:
                jitter = random.uniform(REQUEST_DELAY * 0.7, REQUEST_DELAY * 1.5)
                time.sleep(jitter)

        if cache_skipped:
            print(f"  ⏭️ Cache skipped: {cache_skipped} entries")
        if no_kw_skipped:
            print(f"  ⏩ No-keywords skipped: {no_kw_skipped} entries (excluded from crawl stats)")

        # Chunks with no keywords are excluded from success/validation rate denominators
        # (uncrawlable due to step2 missing entities, not a crawl failure)
        crawlable = [c for c in crawled_contents if not (
            (c.get("error") or "").startswith("step2 extracted no entities")
        )]
        successful_count = sum(1 for c in crawlable if c["success"])
        validated_count = sum(1 for c in crawlable if c.get("content_validated", False))

        out = _metadata_from_step2_keywords(data, len(url_mappings))
        out.update({
            "successful_crawls": successful_count,
            "validated_crawls": validated_count,
            "no_keywords_skipped": no_kw_skipped,
            "crawled_contents": crawled_contents,
        })
        return out

    def __del__(self):
        if self._sb_driver is not None:
            try:
                self._sb_driver.quit()
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════════════════════
#  File I/O and main flow
# ══════════════════════════════════════════════════════════════════════════════

def _load_json_file(file_path: Path) -> Dict:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json_file(file_path: Path, data: Dict) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _atomic_save_json_file(file_path: Path, data: Dict) -> None:
    """Atomic write: write to .tmp first then rename, to avoid corrupt files on crash."""
    tmp = file_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(file_path)


def _print_crawl_statistics(crawl_result: Dict, output_file: Path) -> None:
    """Print crawl statistics (single query or aggregated ``queries`` list)."""
    subs = crawl_result.get("queries")
    if isinstance(subs, list) and subs:
        total = sum(int(s.get("total_chunks") or 0) for s in subs)
        successful = sum(int(s.get("successful_crawls") or 0) for s in subs)
        validated = sum(int(s.get("validated_crawls") or 0) for s in subs)
        no_kw = sum(int(s.get("no_keywords_skipped") or 0) for s in subs)
        print(f"  ✅ {len(subs)} queries, aggregated stats:")
    else:
        total = crawl_result.get("total_chunks", 0)
        successful = crawl_result.get("successful_crawls", 0)
        validated = crawl_result.get("validated_crawls", 0)
        no_kw = crawl_result.get("no_keywords_skipped", 0)

    crawlable = total - no_kw  # crawlable count after excluding no-keyword entries
    success_rate = (successful / crawlable * 100) if crawlable > 0 else 0
    validated_rate = (validated / crawlable * 100) if crawlable > 0 else 0

    if no_kw:
        print(f"  ⏩ No-keywords skipped: {no_kw}/{total} (excluded from denominator)")
    print(f"  ✅ Successfully crawled: {successful}/{crawlable} ({success_rate:.1f}%)")
    print(f"  ✅ Content validated: {validated}/{crawlable} ({validated_rate:.1f}%)")
    print(f"  📄 Saved to: {output_file.name}\n")


def process_all_files(output_dir: str = OUTPUT_DIR, resume: bool = True,
                      headless: bool = True,
                      only_categories: Optional[List[str]] = None,
                      interactive: Optional[bool] = None) -> List[str]:
    """
    Process all files and crawl webpages.

    ``resume`` (default True): if *_webpages.json exists, skip already-successful chunks and only retry failed/unvalidated ones.
    ``headless``: run browser in headless mode; automatically forced to False when interactive is True.
    ``interactive``: manual-assist mode, pauses and waits for user to handle popups in visible browser before pressing Enter.
        - None (default): **per-file adaptive** — enabled if webpages.json exists (resuming), disabled for first-time full crawl.
        - True / False: global override.
    ``only_categories``: only process files whose names contain the specified keywords, e.g. ["camera", "laptop"].
    """
    print("=" * 80)
    layer_info = []
    if SELENIUMBASE_AVAILABLE:
        layer_info.append("Layer 1: SeleniumBase UC+CDP")
    layer_info.append("Layer 2: curl_cffi multi-fingerprint")
    print(f"Step 3: Crawling webpage content ({' → '.join(layer_info)})")
    mode_desc = (
        "interactive=forced on" if interactive is True else
        "interactive=forced off" if interactive is False else
        "interactive=adaptive (on if resume data exists, off otherwise)"
    )
    resume_desc = "incremental (retry failed/unvalidated only)" if resume else "full re-crawl"
    print(f"Mode: {resume_desc}  {mode_desc}")
    print("=" * 80)

    step2_dir = Path(output_dir)
    if not step2_dir.exists():
        print(f"❌ Step 2 output directory not found: {step2_dir}")
        return []

    citation_files = sorted(step2_dir.glob("*_keywords.json"))
    if only_categories:
        kws = [k.lower() for k in only_categories]
        citation_files = [
            f for f in citation_files
            if any(kw in f.name.lower() for kw in kws)
        ]
        print(f"🔍 --only filter applied: {len(citation_files)} files ({', '.join(only_categories)})\n")
    else:
        print(f"📊 Found {len(citation_files)} citation mapping files\n")

    # Initialize crawler in non-interactive headless mode; switch per file as needed
    crawler = WebPageCrawler(headless=headless, interactive=False)
    result_files = []

    for i, citation_file in enumerate(citation_files, 1):
        print(f"[{i}/{len(citation_files)}] Processing: {citation_file.name}")

        base_stem = citation_file.stem.rsplit("_keywords", 1)[0]
        output_file = step2_dir / f"{base_stem}_webpages.json"

        prev_full: Optional[Dict[str, Any]] = None
        if resume and output_file.exists():
            try:
                prev_full = _load_json_file(output_file)
                print(f"  📂 Incremental mode: loaded {output_file.name}")
            except Exception as e:
                print(f"  ⚠️ Cannot read {output_file.name}, full re-crawl: {e}")

        # Determine interactive per file: explicit override applies globally; None uses adaptive logic
        if interactive is None:
            file_interactive = (prev_full is not None)
        else:
            file_interactive = interactive
        file_headless = False if file_interactive else headless

        # Switch crawler mode (reset driver if headless/interactive changed)
        if crawler.interactive != file_interactive or crawler.headless != file_headless:
            crawler.interactive = file_interactive
            crawler.headless = file_headless
            crawler._reset_sb_driver()
            mode_tag = "interactive(visible)" if file_interactive else ("visible" if not file_headless else "headless")
            print(f"  🔧 Switching crawl mode → {mode_tag}")

        citation_data = _load_json_file(citation_file)
        crawl_result = _crawl_keywords_payload(
            crawler, citation_data, prev_full,
            resume=resume, output_file=output_file,
        )

        _atomic_save_json_file(output_file, crawl_result)
        _print_crawl_statistics(crawl_result, output_file)
        result_files.append(str(output_file))

    print("=" * 80)
    print(f"Step 3 complete! Successfully processed {len(result_files)}/{len(citation_files)} files")
    print(f"Output directory: {step2_dir}")
    print("=" * 80)
    return result_files


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Step 3: Crawl referenced webpages (multi-layer anti-bot fallback)")
    ap.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directory containing step2 keywords JSON files (default: config.OUTPUT_DIR)",
    )
    ap.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable incremental mode (default reads existing *_webpages.json and only re-crawls failed chunks); forces full re-crawl",
    )
    ap.add_argument(
        "--visible",
        action="store_true",
        help="Use visible (non-headless) browser; more stealthy on sites that detect --headless; requires a display",
    )
    ap.add_argument(
        "--only",
        nargs="+",
        metavar="CATEGORY",
        help="Only process files whose names contain the given keywords, e.g. --only camera laptop",
    )
    _interactive_group = ap.add_mutually_exclusive_group()
    _interactive_group.add_argument(
        "--interactive",
        action="store_true",
        help="Manual-assist mode: pause when auto popup handling fails, wait for user to handle in visible browser then press Enter; implies --visible",
    )
    _interactive_group.add_argument(
        "--no-interactive",
        action="store_true",
        help="Force disable manual-assist mode (resume enables interactive by default; this flag overrides)",
    )
    ns = ap.parse_args()
    # interactive three-state: explicit --interactive → True; explicit --no-interactive → False; else None (decided per file based on resume)
    interactive_val: Optional[bool] = None
    if ns.interactive:
        interactive_val = True
    elif ns.no_interactive:
        interactive_val = False
    process_all_files(
        output_dir=ns.output_dir,
        resume=not ns.no_resume,
        headless=not ns.visible,
        only_categories=ns.only,
        interactive=interactive_val,
    )
