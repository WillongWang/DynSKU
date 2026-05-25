"""
fix_redirects.py — resolve unresolved vertex redirect URLs in step1 output files
and recompute source_stability for all queries.

Safe to re-run: each run only processes entries still containing vertex URLs,
until all are resolved or confirmed unresolvable.

Usage:
    python brand_extraction_pipeline/fix_redirects.py
    python brand_extraction_pipeline/fix_redirects.py --timeout 30
"""

import argparse
import json
import sys
import threading
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from url_normalize import normalize_http_url

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}
EXCLUDE_SUFFIXES = (
    "_keywords.json", "_webpages.json", "_brands.json",
    "_brands_merged.json", "_paragraphs.json", "_logical.json",
)


def _try_resolve(redirect_url: str, timeout: int) -> str | None:
    """Try multiple methods to resolve a vertex redirect URL; returns the normalized real URL or None."""
    for verify in (True, False):
        for method in ("get", "head"):
            try:
                fn = getattr(requests, method)
                kwargs = dict(
                    allow_redirects=True, timeout=timeout,
                    headers=HEADERS, verify=verify,
                )
                if method == "get":
                    kwargs["stream"] = True
                r = fn(redirect_url, **kwargs)
                final = r.url
                if method == "get":
                    r.close()
                if "vertexaisearch" not in final:
                    return normalize_http_url(final)
            except Exception:
                pass
    return None


def _compute_stable_sources(runs: list, min_run_count: int = 2) -> dict:
    url_counter: Counter = Counter()
    domain_counter: Counter = Counter()
    for run in runs:
        seen_urls: set = set()
        seen_domains: set = set()
        for m in (run.get("url_mappings") or []):
            ru = normalize_http_url(m.get("real_url") or m.get("redirect_url", ""))
            dom = m.get("domain", "")
            if ru and "vertexaisearch" not in ru:
                seen_urls.add(ru)
            if dom:
                seen_domains.add(dom)
        url_counter.update(seen_urls)
        domain_counter.update(seen_domains)

    stable_urls = sorted(u for u, c in url_counter.items() if c >= min_run_count)
    stable_domains = sorted(
        {urlparse(u).netloc for u in stable_urls if urlparse(u).netloc}
    )
    return {
        "stable_urls": stable_urls,
        "all_url_counts": dict(url_counter),
        "stable_domains": stable_domains,
        "all_domain_counts": dict(domain_counter),
        "total_runs": len(runs),
        "min_run_count": min_run_count,
    }


def run(output_dir: str, timeout: int = 15) -> int:
    """
    Scan all step1 output files in output_dir, resolve pending vertex URLs,
    recompute source_stability, and write files back.

    Returns:
        Number of vertex URLs that could not be resolved.
    """
    outputs = Path(output_dir)

    # ── 1. Collect all entries still containing vertex URLs ──────────────────────────────
    tasks: list = []
    file_data: dict = {}

    for f in sorted(outputs.rglob("*.json")):
        if any(f.name.endswith(s) for s in EXCLUDE_SUFFIXES):
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        file_data[str(f)] = data

        top = data.get("queries")
        entries = top if isinstance(top, list) else [data]
        for qi, q in enumerate(entries):
            qi_val = qi if isinstance(top, list) else None
            for ri, run_ in enumerate(q.get("runs") or []):
                for ui, um in enumerate(run_.get("url_mappings") or []):
                    if "vertexaisearch" in (um.get("real_url") or ""):
                        tasks.append((str(f), qi_val, ri, ui, um["redirect_url"]))

    if not tasks:
        print("✅ No unresolved vertex redirect URLs found.")
        return 0

    print(f"Found {len(tasks)} vertex URLs, resolving in parallel (timeout={timeout}s)...")

    # ── 2. Parallel resolution ─────────────────────────────────────────────────────
    results: dict = {}
    lock = threading.Lock()

    def worker(task):
        fp, qi, ri, ui, rd = task
        real = _try_resolve(rd, timeout)
        with lock:
            results[(fp, qi, ri, ui)] = real
            done = len(results)
            if done % 10 == 0 or done == len(tasks):
                ok = sum(1 for v in results.values() if v)
                print(f"  Progress: {done}/{len(tasks)} | Resolved: {ok}")

    threads = [threading.Thread(target=worker, args=(t,), daemon=True) for t in tasks]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # ── 3. Write resolved results ──────────────────────────────────────────────────
    resolved = 0
    for (fp, qi, ri, ui), real in results.items():
        if not real:
            continue
        data = file_data[fp]
        top = data.get("queries")
        q = top[qi] if isinstance(top, list) else data
        um = q["runs"][ri]["url_mappings"][ui]
        um["real_url"] = real
        um["domain"] = urlparse(real).netloc
        resolved += 1

    print(f"\nNewly resolved: {resolved}, still failed: {len(tasks) - resolved}")

    # ── 4. Recompute source_stability for all queries ────────────────────────────
    ss_updated = 0
    for fp, data in file_data.items():
        dirty = False
        top = data.get("queries")
        entries = top if isinstance(top, list) else [data]
        for q in entries:
            runs_ = q.get("runs")
            if not runs_:
                continue
            new_ss = _compute_stable_sources(runs_)
            if new_ss != (q.get("source_stability") or {}):
                q["source_stability"] = new_ss
                ss_updated += 1
                dirty = True
        if dirty:
            Path(fp).write_text(
                json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    print(f"Recomputed and wrote back source_stability: {ss_updated} queries")

    remaining = len(tasks) - resolved
    if remaining:
        print(
            f"\n⚠️  {remaining} URL(s) could not be resolved (expired links or network restrictions)."
            "\n   Re-run this script to retry, or manually correct real_url in the step1 output files."
        )
    else:
        print("\n✅ All vertex redirects resolved!")

    return remaining


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fix unresolved vertex redirect URLs in step1 output")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "outputs"),
        help="step1 output directory (default: brand_extraction_pipeline/outputs/)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=15,
        help="Timeout in seconds per URL (default: 15)",
    )
    args = parser.parse_args()
    sys.exit(0 if run(args.output_dir, args.timeout) == 0 else 1)
