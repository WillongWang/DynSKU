#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_models.py — Gemini (G) vs GPT (T) per-category comparison

Metrics (E_q over Q_G ∪ Q_T; extraction functions discard empty sets):
  O_U        = E_q[ J(U_G(q), U_T(q)) ]                               source: step3
  O_E_url    = E_q[ E_{u∈U_G∩U_T}[ J(E_G(u,q), E_T(u,q)) ] ]        source: step4+step4b
  O_E_query  = E_q[ J(Ẽ_G(q), Ẽ_T(q)) ]                              source: step4b
  ΔR_url     = E_{q,u,e: shared}[ |r_G(e)-r_T(e)| ]                  cond.   source: step4+step4b
  ΔR_query   = E_{q,e: shared}[ |r_G(e)-r_T(e)| ]                    cond.   source: step4b

  Jaccard rules used throughout:
    J(S, ∅) = 0      → one side has data, other doesn't → 0 contribution (counts in denominator)
    J(∅, ∅) = None   → both sides have no data → SKIP (not counted in denominator); "normal" absence

  O_E_url query-level handling (three tiers):
    • No shared URL (U_G∩U_T=∅, incl. one model has no URLs) → 0-fill (structural absence)
    • Shared URLs exist but every URL yields J(∅,∅)           → skip query (entity co-absence)
    • ≥1 shared URL has entity data                           → compute mean over those URLs
  O_E_query: J applied directly to Ẽ_G(q) vs Ẽ_T(q); no URL layer; same J(S,∅)/J(∅,∅) rules.
  ΔR: conditional expectation; skip entity if rank missing in either model;
      coverage = queries_contributing/|Q| reported separately.

Required files per category:
  step3  gemini/gpt_{cat}_webpages.json      (--webpages-dir)
  step4  gemini/gpt_{cat}_brands.json        (--step4-dir)
  step4b gemini/gpt_{cat}_brands_merged.json (--merged-dir)

Usage:
  python compare_models.py
  python compare_models.py --categories camera laptop --out results/compare.json
  python compare_models.py --webpages-dir outputs --step4-dir outputs --merged-dir outputs/bootstrap
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Set, Tuple

_HERE = Path(__file__).resolve().parent
OUTPUT_DIR    = _HERE / "outputs"
BOOTSTRAP_DIR = _HERE / "outputs" / "bootstrap"

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from step3_crawl_webpages import _load_json_file, _fetch_url_from_mapping  # noqa: E402
from step4b_merge_entities import normalize_name                            # noqa: E402


def _load(path: Path) -> Dict:
    try:
        return _load_json_file(path)
    except Exception as e:
        raise RuntimeError(f"Failed to read {path}: {e}") from e


def _entity_key(brand: str, product: Optional[str] = None) -> str:
    b = normalize_name(brand)
    return f"{b}||{normalize_name(product)}" if product else b


def _jaccard(a: Set, b: Set) -> Optional[float]:
    u = a | b
    return len(a & b) / len(u) if u else None


def _iter_queries(data: Dict):
    qs = data.get("queries")
    if isinstance(qs, list) and qs:
        yield from qs
    elif data.get("original_query"):
        yield data


# ── step3 ─────────────────────────────────────────────────────────────────────

def _extract_url_sets_from_webpages(data: Dict) -> Dict[str, Set[str]]:
    """{original_query → set(cited URLs)}

    Includes all URLs the AI cited (regardless of crawl success), because
    gemini_brand_products and url_mappings.keywords are extracted by step2
    from the AI response text—not from crawled page content—and step4/step4b
    processes them all unconditionally.
    """
    result: Dict[str, Set[str]] = {}
    for q in _iter_queries(data):
        oq = q.get("original_query", "")
        if oq:
            urls = {url for i in q.get("crawled_contents") or []
                    if (url := _fetch_url_from_mapping(i))}
            if urls:          # skip queries with no valid URLs—don't pollute the dict with ∅
                result[oq] = urls
    return result


# ── step4b ────────────────────────────────────────────────────────────────────

def _build_alias_to_canonical(merged_data: Dict) -> Tuple[Dict[str, str], Dict[Tuple[str, str], str]]:
    """Build two lookup tables from step4b brand/product aliases.

    Returns:
        brand_map  : normalize(brand_alias) → canonical_brand_ek
        prod_map   : (canonical_brand_ek, normalize(product_alias)) → canonical_prod_ek

    Products are always looked up *within* their brand to avoid collisions like
    "watch" matching both Apple Watch and Samsung Watch.
    """
    brand_map: Dict[str, str] = {}
    prod_map: Dict[Tuple[str, str], str] = {}
    brands = merged_data.get("category_unified_brands") or merged_data.get("unified_brands") or []
    for b in brands:
        bek = _entity_key(b["brand"])
        for a in [b["brand"]] + (b.get("brand_aliases") or []):
            if a:
                brand_map.setdefault(normalize_name(a), bek)
        for p in b.get("products") or []:
            pek = _entity_key(b["brand"], p["product"])
            for a in [p["product"]] + (p.get("product_aliases") or []):
                if a:
                    prod_map.setdefault((bek, normalize_name(a)), pek)
    return brand_map, prod_map


def _extract_entity_data_from_merged(data: Dict) -> Dict[str, Dict[str, Any]]:
    """{original_query → {entity_key → rank}}  (mentioned_in_gemini=True only)"""
    result: Dict[str, Dict[str, Any]] = {}
    for q in _iter_queries(data):
        oq = q.get("original_query", "")
        if not oq:
            continue
        ent_map: Dict[str, Any] = {}
        for b in q.get("unified_brands") or []:
            if b.get("mentioned_in_gemini"):
                ent_map[_entity_key(b["brand"])] = b.get("gemini_brand_rank")
            for p in b.get("products") or []:
                if p.get("mentioned_in_gemini"):
                    ent_map[_entity_key(b["brand"], p["product"])] = p.get("gemini_product_rank")
        if ent_map:           # skip queries with no cited entities
            result[oq] = ent_map
    return result


# ── step4 ─────────────────────────────────────────────────────────────────────

def _extract_url_ent_from_step4(
    step4_data: Dict,
    brand_map:  Dict[str, str],
    prod_map:   Dict[Tuple[str, str], str],
) -> Dict[str, Dict[str, Set[str]]]:
    """{original_query → {url → set(entity_key)}}

    url_mappings[i].keywords = entities_to_keywords(entities extracted from URL i),
    so entity X is at URL i iff gp_X.keywords ⊆ url_i.keywords (subset, not intersection).
    Intersection would cause false positives: e.g. "Dell" in url_kws matching Dell XPS
    when only the Dell brand entity was extracted from that URL.
    Canonical entity key is resolved brand-first, then product within that brand
    (avoiding cross-brand product-name collisions like "Watch" or "Air").
    """
    result: Dict[str, Dict[str, Set[str]]] = {}
    for q in _iter_queries(step4_data):
        oq = q.get("original_query", "")
        if not oq:
            continue
        url_kws: Dict[str, Set[str]] = {
            _fetch_url_from_mapping(um): {normalize_name(kw) for kw in um.get("keywords") or []}
            for um in q.get("url_mappings") or []
            if _fetch_url_from_mapping(um)
        }
        url_ent: Dict[str, Set[str]] = defaultdict(set)
        for gp in q.get("gemini_brand_products") or []:
            gp_kws = {normalize_name(kw) for kw in gp.get("keywords") or []}
            if not gp_kws:
                continue
            # Resolve canonical entity key with brand context to avoid collision
            c_bek = brand_map.get(normalize_name(gp.get("brand", "")))
            if c_bek is None:
                continue
            product = (gp.get("product") or "").strip()
            if product:
                c_pek = prod_map.get((c_bek, normalize_name(product)))
                if c_pek is None:
                    continue
                ek_set: Set[str] = {c_pek}
            else:
                ek_set = {c_bek}
            for url, u_kws in url_kws.items():
                if gp_kws.issubset(u_kws):    # subset, not intersection
                    url_ent[url].update(ek_set)
        if url_ent:           # skip queries where no entity matched any URL
            result[oq] = dict(url_ent)
    return result


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_o_u(
    g_url_sets: Dict[str, Set[str]],
    t_url_sets: Dict[str, Set[str]],
) -> Tuple[Optional[float], Dict]:
    """O_U: mean over queries → category mean.
    all_qs = Q_G ∪ Q_T (extraction functions already filter out empty URL sets,
    so each query present in the dict has URLs).
    Jaccard(S, ∅) = 0 → 0 contribution (one model has URLs, the other doesn't).
    _jaccard(∅,∅) = None → skip (both have no URLs → normal absence, excluded from mean).
    """
    all_qs = sorted(set(g_url_sets) | set(t_url_sets))
    scores, details = [], []
    for q in all_qs:
        g_u = g_url_sets.get(q, set())
        t_u = t_url_sets.get(q, set())
        j = _jaccard(g_u, t_u)
        if j is None:                      # both ∅ → skip (extraction function guarantees this shouldn't occur)
            continue
        scores.append(j)
        details.append({"query": q,
                        "G_urls": len(g_u), "T_urls": len(t_u),
                        "shared": len(g_u & t_u),
                        "jaccard": round(j, 4)})
    # scores is empty only when both sides have no URLs → return None
    return (round(mean(scores), 4) if scores else None,
            {"total_queries": len(all_qs),          # |Q_G ∪ Q_T|
             "queries_in_both": sum(1 for q in all_qs
                                    if q in g_url_sets and q in t_url_sets),
             "queries_with_shared_urls": sum(1 for d in details if d["shared"] > 0),
             "per_query": details})


def compute_o_e_url(
    g_url_sets: Dict[str, Set[str]], t_url_sets: Dict[str, Set[str]],
    g_url_ent:  Dict[str, Dict[str, Set[str]]],
    t_url_ent:  Dict[str, Dict[str, Set[str]]],
) -> Tuple[Optional[float], Dict]:
    """O_E: mean over URLs → mean over queries → category mean.
    all_qs = Q_G ∪ Q_T (extraction functions already filter empty sets).

    Three-tier query handling (consistent J(∅,∅)=skip throughout):
      1. U_G(q)∩U_T(q)=∅ (no shared URLs, incl. one model has none)
           → 0-fill: structural absence—no common foundation at all.
      2. Shared URLs exist, but EVERY shared URL yields J(∅,∅)
           → skip query: entity-level co-absence (same rule as URL-level J(∅,∅)).
      3. ≥1 shared URL has entity data → compute mean over those URLs normally.
    URL layer: Jaccard(S,∅)=0 → count (one side has entity, other doesn't).
    brand/product: URL-layer J(∅,∅) → skip that URL; if all URLs skipped for a query, exclude from brand/product mean.
    """
    all_qs = sorted(set(g_url_sets) | set(t_url_sets))
    per_query = []
    q_mean_scores: List[float] = []
    q_mean_brand:  List[float] = []
    q_mean_prod:   List[float] = []
    total_url_pairs = 0

    for q in all_qs:
        g_us = g_url_sets.get(q, set())
        t_us = t_url_sets.get(q, set())
        if not g_us and not t_us:
            continue
        shared_urls = g_us & t_us
        if not shared_urls:
            # 0-fill: no shared URLs (incl. one model has none) → entity overlap is 0
            # brand/product also set to 0 (no shared URLs means no common foundation → 0)
            note = ("G has no URLs" if not g_us
                    else "T has no URLs" if not t_us
                    else "no shared URLs")
            q_mean_scores.append(0.0)
            q_mean_brand.append(0.0)
            q_mean_prod.append(0.0)
            per_query.append({"query": q, "shared_urls": 0,
                               "url_pairs_scored": 0, "mean_jaccard": 0.0, "note": note})
            continue
        # Shared URLs exist: enter URL loop; when one side has no entity data, .get(q,{}) returns ∅,
        # _jaccard(S,∅)=0 is naturally counted — no outer-level pre-check needed
        q_scores, q_scores_b, q_scores_p = [], [], []
        for url in shared_urls:
            g_e = g_url_ent.get(q, {}).get(url, set())
            t_e = t_url_ent.get(q, {}).get(url, set())
            j   = _jaccard(g_e, t_e)
            if j is None:
                continue           # both have no entity → skip this URL (Jaccard(∅,∅), normal absence)
            total_url_pairs += 1
            q_scores.append(j)
            j_b = _jaccard({e for e in g_e if "||" not in e}, {e for e in t_e if "||" not in e})
            j_p = _jaccard({e for e in g_e if "||"     in e}, {e for e in t_e if "||"     in e})
            if j_b is not None: q_scores_b.append(j_b)   # when only one side has brands, j_b=0, counted
            if j_p is not None: q_scores_p.append(j_p)

        # Case 2: shared URLs exist but all yield J(∅,∅) → skip this query
        # (entity-level co-absence; consistent with URL-level J(∅,∅)=skip rule)
        if not q_scores:
            continue
        q_mean = mean(q_scores)
        q_mean_scores.append(q_mean)
        if q_scores_b:
            q_mean_brand.append(mean(q_scores_b))
        if q_scores_p:
            q_mean_prod.append(mean(q_scores_p))
        per_query.append({"query": q,
                           "shared_urls": len(shared_urls),
                           "url_pairs_scored": len(q_scores),
                           "mean_jaccard": round(q_mean, 4),
                           "mean_jaccard_brand":   round(mean(q_scores_b), 4) if q_scores_b else None,
                           "mean_jaccard_product": round(mean(q_scores_p), 4) if q_scores_p else None})

    # q_mean_scores is empty when no query contributed → return None
    o_e = round(mean(q_mean_scores), 4) if q_mean_scores else None
    return (o_e,
            {"O_E_url_brand":   round(mean(q_mean_brand), 4) if q_mean_brand else None,
             "O_E_url_product": round(mean(q_mean_prod),  4) if q_mean_prod  else None,
             "total_queries": len(all_qs),
             "queries_scored": len(q_mean_scores),   # denominator: case-1 (0-fill) + case-3 (computed); case-2 (all J(∅,∅)) excluded
             "queries_in_both": sum(1 for q in all_qs
                                    if q in g_url_sets and q in t_url_sets),
             "queries_with_shared_urls_and_entities": sum(1 for p in per_query
                                                        if p.get("url_pairs_scored", 0) > 0),
             "url_pairs": total_url_pairs, "per_query": per_query})


def compute_delta_r_url(
    g_url_sets: Dict[str, Set[str]], t_url_sets: Dict[str, Set[str]],
    g_url_ent:  Dict[str, Dict[str, Set[str]]],
    t_url_ent:  Dict[str, Dict[str, Set[str]]],
    g_ek_ranks: Dict[str, Dict[str, Any]],
    t_ek_ranks: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[float], Dict]:
    """ΔR (URL level): 3-level hierarchical mean entity→URL mean→query mean→category mean.
    Conditional expectation (queries with shared entities); no 0-fill
    (ΔR=0 means perfect agreement, not no data).
    """
    all_qs = sorted(set(g_url_sets) | set(t_url_sets))
    matched_q = (set(all_qs) & set(g_url_ent) & set(t_url_ent)
                 & set(g_ek_ranks) & set(t_ek_ranks))
    per_query, q_mean_diffs = [], []
    q_mean_brand: List[float] = []
    q_mean_prod:  List[float] = []
    examples, total_pairs = [], 0

    for q in all_qs:
        if q not in matched_q:
            continue
        g_qr, t_qr = g_ek_ranks[q], t_ek_ranks[q]
        url_means, url_means_b, url_means_p = [], [], []
        for url in sorted(g_url_sets.get(q, set()) & t_url_sets.get(q, set())):
            shared_ek = (g_url_ent[q].get(url, set())
                         & t_url_ent[q].get(url, set()))
            url_diffs, url_diffs_b, url_diffs_p = [], [], []
            for ek in shared_ek:
                r_g, r_t = g_qr.get(ek), t_qr.get(ek)
                if r_g is not None and r_t is not None:
                    total_pairs += 1
                    d = abs(r_g - r_t)
                    url_diffs.append(d)
                    (url_diffs_b if "||" not in ek else url_diffs_p).append(d)
                    if d > 0:
                        examples.append({"query": q, "url": url,
                                         "entity": ek, "r_G": r_g, "r_T": r_t, "diff": d})
            if url_diffs:   url_means.append(mean(url_diffs))     # entity → URL mean
            if url_diffs_b: url_means_b.append(mean(url_diffs_b))
            if url_diffs_p: url_means_p.append(mean(url_diffs_p))

        if url_means:
            q_mean = mean(url_means)               # URL → query mean
            q_mean_diffs.append(q_mean)
            if url_means_b: q_mean_brand.append(mean(url_means_b))
            if url_means_p: q_mean_prod.append(mean(url_means_p))
            per_query.append({"query": q,
                               "total_shared_urls": len(g_url_sets.get(q, set()) & t_url_sets.get(q, set())),
                               "urls_scored": len(url_means),
                               "mean_diff": round(q_mean, 4),
                               "mean_diff_brand":   round(mean(url_means_b), 4) if url_means_b else None,
                               "mean_diff_product": round(mean(url_means_p), 4) if url_means_p else None})

    # q_mean_diffs is empty when no query has shared entities → ΔR returns None
    delta_r = round(mean(q_mean_diffs), 4) if q_mean_diffs else None
    n_all = len(all_qs)
    return (delta_r,
            {"delta_R_url_brand":   round(mean(q_mean_brand), 4) if q_mean_brand else None,
             "delta_R_url_product": round(mean(q_mean_prod),  4) if q_mean_prod  else None,
             "total_queries": n_all,            # |Q_G ∪ Q_T|
             "queries_in_both": sum(1 for q in all_qs
                                    if q in g_url_sets and q in t_url_sets),
             # queries_contributing: queries with shared URLs and shared entities (conditional expectation denominator)
             "queries_contributing": len(per_query),
             "delta_R_coverage": round(len(per_query) / n_all, 4) if n_all else None,
             "url_entity_pairs": total_pairs,
             "nonzero_diffs": sum(1 for d in examples if d["diff"] > 0),
             "per_query": per_query, "examples": examples})


def compute_o_e_query(
    g_ent: Dict[str, Dict[str, Any]],
    t_ent: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[float], Dict]:
    """O_E^q: mean over queries → category mean.
    all_qs = Q_G ∪ Q_T (extraction functions already filter empty entity dicts).
    Jaccard(S, ∅) = 0 → 0 contribution (one side has entities, other doesn't).
    _jaccard(∅,∅) = None → skip (both have no entities, normal absence).
    brand/product: same rules; if both models have no brand/product entities for a query
    → skip (excluded from brand/product mean).
    """
    all_qs = sorted(set(g_ent) | set(t_ent))
    q_scores: List[float] = []
    q_brand:  List[float] = []
    q_prod:   List[float] = []
    details = []

    for q in all_qs:
        # .get(q, {}) makes the missing side's entity set ∅ → Jaccard(S,∅)=0, counted
        g_set = set(g_ent.get(q, {}))
        t_set = set(t_ent.get(q, {}))
        j = _jaccard(g_set, t_set)
        if j is None:
            continue           # both ∅ → skip (extraction function guarantees this shouldn't occur)
        q_scores.append(j)
        j_b = _jaccard({e for e in g_set if "||" not in e}, {e for e in t_set if "||" not in e})
        j_p = _jaccard({e for e in g_set if "||"     in e}, {e for e in t_set if "||"     in e})
        if j_b is not None: q_brand.append(j_b)   # when only one side has brands, j_b=0, counted
        if j_p is not None: q_prod.append(j_p)
        details.append({"query": q, "G_ents": len(g_set), "T_ents": len(t_set),
                        "shared": len(g_set & t_set),
                        "jaccard":         round(j,    4),
                        "jaccard_brand":   round(j_b,  4) if j_b is not None else None,
                        "jaccard_product": round(j_p,  4) if j_p is not None else None})

    # q_scores is empty only when both sides have no entities → skip → return None
    return (round(mean(q_scores), 4) if q_scores else None,
            {"O_E_query_brand":   round(mean(q_brand), 4) if q_brand else None,
             "O_E_query_product": round(mean(q_prod),  4) if q_prod  else None,
             "total_queries": len(all_qs),       # |Q_G ∪ Q_T|
             "queries_scored": len(q_scores),    # queries that actually contributed to the mean
             "queries_in_both": sum(1 for q in all_qs if q in g_ent and q in t_ent),
             "queries_with_shared_entities": sum(1 for d in details if d["shared"] > 0),
             "per_query": details})


def compute_delta_r_query(
    g_ent: Dict[str, Dict[str, Any]],
    t_ent: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[float], Dict]:
    """ΔR^q (query-level relaxed): 2-level hierarchical mean entity→query mean→category mean.
    Conditional expectation (queries with shared entities); no 0-fill.
    all_qs = Q_G ∪ Q_T; queries appearing in only one model have no shared entities → naturally excluded.
    """
    all_qs = sorted(set(g_ent) | set(t_ent))
    per_query, q_mean_diffs = [], []
    q_mean_brand: List[float] = []
    q_mean_prod:  List[float] = []
    examples, total_pairs = [], 0

    for q in all_qs:
        q_diffs, q_diffs_b, q_diffs_p = [], [], []
        for ek in set(g_ent.get(q, {})) & set(t_ent.get(q, {})):
            r_g, r_t = g_ent.get(q, {}).get(ek), t_ent.get(q, {}).get(ek)
            if r_g is not None and r_t is not None:
                total_pairs += 1
                d = abs(r_g - r_t)
                q_diffs.append(d)
                (q_diffs_b if "||" not in ek else q_diffs_p).append(d)
                if d > 0:
                    examples.append({"query": q, "entity": ek,
                                     "r_G": r_g, "r_T": r_t, "diff": d})
        if q_diffs:
            q_mean = mean(q_diffs)             # entity → query mean
            q_mean_diffs.append(q_mean)
            if q_diffs_b: q_mean_brand.append(mean(q_diffs_b))
            if q_diffs_p: q_mean_prod.append(mean(q_diffs_p))
            per_query.append({"query": q, "entity_pairs_scored": len(q_diffs),
                               "mean_diff": round(q_mean, 4),
                               "mean_diff_brand":   round(mean(q_diffs_b), 4) if q_diffs_b else None,
                               "mean_diff_product": round(mean(q_diffs_p), 4) if q_diffs_p else None})

    # q_mean_diffs is empty when no query has shared entities → ΔR^q returns None
    delta_r_q = round(mean(q_mean_diffs), 4) if q_mean_diffs else None
    n_all = len(all_qs)
    return (delta_r_q,
            {"delta_R_query_brand":   round(mean(q_mean_brand), 4) if q_mean_brand else None,
             "delta_R_query_product": round(mean(q_mean_prod),  4) if q_mean_prod  else None,
             "total_queries": n_all,             # |Q_G ∪ Q_T|
             "queries_in_both": sum(1 for q in all_qs
                                    if q in g_ent and q in t_ent),
             # queries_contributing: queries with shared entities that actually contributed to the mean (conditional expectation denominator)
             "queries_contributing": len(per_query),
             "delta_R_coverage": round(len(per_query) / n_all, 4) if n_all else None,
             "query_entity_pairs": total_pairs,
             "nonzero_diffs": sum(1 for d in examples if d["diff"] > 0),
             "per_query": per_query, "examples": examples})


# ── file discovery ────────────────────────────────────────────────────────────

def _find_file_pairs(
    webpages_dir: Path,
    step4_dir:    Path,
    merged_dir:   Path,
    categories:   Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Discover matching gemini/gpt file triples (step3 + step4 + step4b) per category."""
    cats: Dict[str, Dict] = {}

    def _register(directory: Path, pattern: str, suffix: str, g_key: str, t_key: str) -> None:
        if not directory.exists():
            return
        for p in sorted(directory.glob(pattern)):
            stem = p.stem
            for prefix in ("gemini_", "gpt_"):
                if stem.startswith(prefix):
                    cat = stem.replace(suffix, "")[len(prefix):]
                    if categories and not any(c.lower() in cat.lower() for c in categories):
                        break
                    cats.setdefault(cat, {})[g_key if prefix == "gemini_" else t_key] = p
                    break

    _register(webpages_dir, "*_webpages.json",      "_webpages",      "g_webpages", "t_webpages")
    _register(step4_dir,    "*_brands.json",         "_brands",        "g_step4",    "t_step4")
    _register(merged_dir,   "*_brands_merged.json",  "_brands_merged", "g_merged",   "t_merged")

    required = ("g_webpages", "t_webpages", "g_step4", "t_step4", "g_merged", "t_merged")
    valid: List[Dict[str, Any]] = []
    for cat, files in sorted(cats.items()):
        missing = [k for k in required if k not in files]
        if missing:
            print(f"  ⚠️  {cat}: missing {missing}, skipping")
        else:
            valid.append({"category": cat, **files})
    return valid


# ── per-category computation ──────────────────────────────────────────────────

def compute_category(cat_files: Dict[str, Any]) -> Dict[str, Any]:
    cat = cat_files["category"]
    print(f"\n{'─'*60}\n  Category: {cat}\n{'─'*60}")

    g_wp = _load(cat_files["g_webpages"])
    t_wp = _load(cat_files["t_webpages"])
    g_url_sets = _extract_url_sets_from_webpages(g_wp)
    t_url_sets = _extract_url_sets_from_webpages(t_wp)
    print(f"  G queries: {len(g_url_sets)}   T: {len(t_url_sets)}")

    o_u, o_u_d = compute_o_u(g_url_sets, t_url_sets)
    print(f"  O_U = {o_u}  ({o_u_d['total_queries']} queries in union, "
          f"{o_u_d['queries_in_both']} in both, {o_u_d['queries_with_shared_urls']} with shared URLs)")

    g_md = _load(cat_files["g_merged"])
    t_md = _load(cat_files["t_merged"])
    g_bmap, g_pmap = _build_alias_to_canonical(g_md)
    t_bmap, t_pmap = _build_alias_to_canonical(t_md)
    g_ent_q = _extract_entity_data_from_merged(g_md)
    t_ent_q = _extract_entity_data_from_merged(t_md)
    print(f"  alias map: G brands={len(g_bmap)} prods={len(g_pmap)}  "
          f"T brands={len(t_bmap)} prods={len(t_pmap)}")

    o_e_q, o_e_q_d   = compute_o_e_query(g_ent_q, t_ent_q)
    dr_q,  dr_q_d    = compute_delta_r_query(g_ent_q, t_ent_q)
    print(f"  O_E (query) = {o_e_q}  [brand={o_e_q_d['O_E_query_brand']}  prod={o_e_q_d['O_E_query_product']}]"
          f"   ΔR (query) = {dr_q}  [brand={dr_q_d['delta_R_query_brand']}  prod={dr_q_d['delta_R_query_product']}]")

    g_s4 = _load(cat_files["g_step4"])
    t_s4 = _load(cat_files["t_step4"])
    g_url_ent = _extract_url_ent_from_step4(g_s4, g_bmap, g_pmap)
    t_url_ent = _extract_url_ent_from_step4(t_s4, t_bmap, t_pmap)

    o_e_url, o_e_url_d = compute_o_e_url(g_url_sets, t_url_sets, g_url_ent, t_url_ent)
    dr_url,  dr_url_d  = compute_delta_r_url(
        g_url_sets, t_url_sets, g_url_ent, t_url_ent, g_ent_q, t_ent_q)
    print(f"  O_E (URL)   = {o_e_url}  [brand={o_e_url_d['O_E_url_brand']}  prod={o_e_url_d['O_E_url_product']}]"
          f"   ΔR (URL)   = {dr_url}  [brand={dr_url_d['delta_R_url_brand']}  prod={dr_url_d['delta_R_url_product']}]")

    return {
        "category":             cat,
        "O_U":                  o_u,
        "O_E_url":              o_e_url,
        "O_E_url_brand":        o_e_url_d["O_E_url_brand"],
        "O_E_url_product":      o_e_url_d["O_E_url_product"],
        "O_E_query":            o_e_q,
        "O_E_query_brand":      o_e_q_d["O_E_query_brand"],
        "O_E_query_product":    o_e_q_d["O_E_query_product"],
        "delta_R_url":          dr_url,
        "delta_R_url_brand":    dr_url_d["delta_R_url_brand"],
        "delta_R_url_product":  dr_url_d["delta_R_url_product"],
        "delta_R_query":        dr_q,
        "delta_R_query_brand":  dr_q_d["delta_R_query_brand"],
        "delta_R_query_product":dr_q_d["delta_R_query_product"],
        "details": {
            "O_U":           o_u_d,
            "O_E_url":       o_e_url_d,
            "O_E_query":     o_e_q_d,
            "delta_R_url":   dr_url_d,
            "delta_R_query": dr_q_d,
        },
    }


# ── summary & CLI ─────────────────────────────────────────────────────────────

def _agg(vals: List[Optional[float]]) -> Optional[float]:
    valid = [v for v in vals if v is not None]
    return round(mean(valid), 4) if valid else None


def run(
    webpages_dir: Path,
    step4_dir:    Path,
    merged_dir:   Path,
    categories:   Optional[List[str]],
    out_path:     Optional[Path],
) -> Dict[str, Any]:
    print("=" * 60)
    print("  Model Comparison: Gemini (G) vs GPT (T)")
    print(f"  step3  dir: {webpages_dir}")
    print(f"  step4  dir: {step4_dir}")
    print(f"  step4b dir: {merged_dir}")
    print("=" * 60)

    cat_files = _find_file_pairs(webpages_dir, step4_dir, merged_dir, categories)
    if not cat_files:
        print("❌ No complete category file groups found (need step3 + step4 + step4b)")
        return {}

    results = [compute_category(cf) for cf in cat_files]

    summary = {
        "O_U_mean":                   _agg([r.get("O_U")                  for r in results]),
        "O_E_url_mean":               _agg([r.get("O_E_url")              for r in results]),
        "O_E_url_brand_mean":         _agg([r.get("O_E_url_brand")        for r in results]),
        "O_E_url_product_mean":       _agg([r.get("O_E_url_product")      for r in results]),
        "O_E_query_mean":             _agg([r.get("O_E_query")            for r in results]),
        "O_E_query_brand_mean":       _agg([r.get("O_E_query_brand")      for r in results]),
        "O_E_query_product_mean":     _agg([r.get("O_E_query_product")    for r in results]),
        "delta_R_url_mean":           _agg([r.get("delta_R_url")          for r in results]),
        "delta_R_url_brand_mean":     _agg([r.get("delta_R_url_brand")    for r in results]),
        "delta_R_url_product_mean":   _agg([r.get("delta_R_url_product")  for r in results]),
        "delta_R_query_mean":         _agg([r.get("delta_R_query")        for r in results]),
        "delta_R_query_brand_mean":   _agg([r.get("delta_R_query_brand")  for r in results]),
        "delta_R_query_product_mean": _agg([r.get("delta_R_query_product")for r in results]),
        "n_categories":               len(results),
    }
    print(f"\n{'═'*60}")
    print("  Summary:")
    for k, v in summary.items():
        print(f"    {k} = {v}")
    print(f"{'═'*60}")

    output = {"summary": summary, "categories": results}
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  💾 Results saved: {out_path}")
    return output


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare Gemini vs GPT: O_U / O_E / ΔR")
    ap.add_argument("--webpages-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--step4-dir",    type=Path, default=OUTPUT_DIR)
    ap.add_argument("--merged-dir",   type=Path, default=OUTPUT_DIR)
    ap.add_argument("--categories",   nargs="+", default=None)
    ap.add_argument("--out",          type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()

    step4_dir  = args.step4_dir or args.webpages_dir
    merged_dir = args.merged_dir

    run(args.webpages_dir, step4_dir, merged_dir, args.categories, args.out)


if __name__ == "__main__":
    main()
