"""
Normalize HTTP(S) URLs to reduce "same page, different string" duplicates caused by
trailing slashes, case differences, default ports, etc.
Non-http(s) URLs or parse failures are returned as-is (after strip).
"""

from urllib.parse import urlparse, urlunparse


def normalize_http_url(url: str) -> str:
    if not url or not isinstance(url, str):
        return ""
    u = url.strip()
    if not u:
        return ""
    low = u.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        return u
    try:
        p = urlparse(u)
        scheme = (p.scheme or "http").lower()
        netloc = (p.netloc or "").lower()
        if netloc.endswith(":443") and scheme == "https":
            netloc = netloc[:-4]
        elif netloc.endswith(":80") and scheme == "http":
            netloc = netloc[:-3]
        path = p.path or ""
        if path != "/" and path.endswith("/"):
            path = path.rstrip("/")
        if not path:
            path = "/"
        return urlunparse((scheme, netloc, path, "", p.query, ""))
    except Exception:
        return u
