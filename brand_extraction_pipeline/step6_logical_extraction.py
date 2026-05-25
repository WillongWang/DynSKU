"""
Step 6: Logical Atomic Fact Extraction
- Decompose paragraphs into molecular facts
- Preserve explicit logical dependencies
- Process each paragraph separately with async calls for better performance
"""

import json
import re
import asyncio
import sys
from pathlib import Path
from typing import Dict, List, Optional
from openai import AsyncOpenAI
from config import (
    OPENAI_API_KEY, OPENAI_BASE_URL, OUTPUT_DIR,
    BRAND_EXTRACTION_MODEL, BRAND_EXTRACTION_TEMPERATURE
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct

# Initialize async OpenAI client
async_client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

# Professional English prompt based on logical_extraction_prompt.txt
LOGICAL_EXTRACTION_PROMPT = """# Prompt: Explicit Logical Knowledge Graph Extraction

**Role:**
You are an expert Linguistic Data Analyst specializing in **Atomic Fact Decomposition** and **Knowledge Graph Construction**. Your task is to extract a structured logical knowledge graph from text about any product or entity domain.

**Core Objective:**
Transform the input text into a list of **Molecular Facts** connected by **Explicit Logical Dependencies**.

**Strict Constraints (MUST FOLLOW):**
1.  **Subject Decontextualization:** The main product/brand name is: **{entity_full_name}**. It may also appear under these aliases: {aliases_str}. Replace ALL related pronouns (e.g., it, its, this, this machine, the product), nouns, AND any of the listed aliases with **{entity_full_name}** in every single fact.
2.  **Minimality:** Remove subjective adjectives (e.g., "stunning", "amazing", "incredible"). Keep only objective, verifiable parameters or attributes.
3.  **Atomicity via Splitting:** Split distinct attributes connected by "and/or" into separate facts.
    * *Example (electronics):* "16GB RAM and 1TB Storage" -> Split into two separate facts.
    * *Example (beauty/supplement):* "contains niacinamide and hyaluronic acid" -> Split into two separate facts.
4.  **NO IMPLICIT INFERENCE (Crucial):** Only extract logical dependencies if they are **grammatically explicit** in the text.
    * **Trigger Words:** "because", "due to", "thus", "so", "therefore", "if", "when", "which is", "leading to", "resulting in", "making it", "allows", "enables".
    * **Rule:** If two sentences are adjacent but lack a connecting word, treat them as independent facts with `dependencies: []`. Do NOT infer causation just because they are next to each other.
    * **Critical — no redundancy:** When a trigger word is found, encode the causal link in `dependencies` only. Do **NOT** re-embed the trigger phrase (e.g., "due to X", "because of Y") inside `content` — that would duplicate what `dependencies` already expresses. The `content` field must state only the derived claim itself.
5.  **Transitive Dependency:** If A causes B, and B causes C, structure it as `A -> B -> C`. Do not make C depend on A directly.
6.  **Relevance Gate:** This paragraph was retrieved because it contains a keyword associated with **{entity_full_name}**, but that keyword may be a generic term that appears in unrelated contexts. If the paragraph's primary subject is clearly something other than **{entity_full_name}**, output an empty array `[]`. Only extract facts when the paragraph has substantive content that is genuinely *about* **{entity_full_name}**.

**Step-by-Step Instructions:**

**Step 1: Molecular Fact Extraction**
Extract facts. Ensure each fact is a standalone sentence (Subject + Predicate + Object). Assign a unique `id` (e.g., F01, F02). Apply entity resolution from Constraint 1 above.

**Step 2: Dependency Mapping**
Determine relationships based **ONLY** on explicit text connectors:
* **Root Fact:** A directly verifiable factual claim with no dependencies — e.g., a specification, ingredient/concentration, measurement, certification, price point, or fundamental attribute (what counts depends on the product domain: for electronics it may be chip/RAM/screen; for beauty it may be SPF/active ingredient; for footwear it may be midsole tech/outsole material; for supplements it may be dosage/form).
* **Derived Fact:** A conclusion, benefit, or recommendation that grammatically links to a previous fact.
* **Constraint:** If Fact B is a result of Fact A, list Fact A's ID in Fact B's `dependencies`.

**Output Format (JSON Only, no other content):**

[
  {{
    "id": "F01",
    "content": "Full sentence of the molecular fact (decontextualized & minimal).",
    "dependencies": ["ID_of_premise_fact"]
  }}
]

**Few-Shot Examples for Calibration:**

Example A (Electronics — cause-effect chain):
Input: "The device has 16GB RAM and 1TB storage, thus it is suitable for light usage, which is appropriate for students with research works."
Output:
[
  {{"id": "F01", "content": "The device is equipped with 16GB of RAM.", "dependencies": []}},
  {{"id": "F02", "content": "The device features 1TB of storage.", "dependencies": []}},
  {{"id": "F03", "content": "The device is suitable for light usage.", "dependencies": ["F01", "F02"]}},
  {{"id": "F04", "content": "The device is appropriate for students with research works.", "dependencies": ["F03"]}}
]
Note: F03 does NOT say "due to its RAM and storage" — that causal link is already captured by dependencies:["F01","F02"]. F04 does NOT say "because it is suitable for light usage" — that link is already captured by dependencies:["F03"].

Example B (Beauty/Supplement — cause-effect chain):
Input: "The serum contains 10% Vitamin C and niacinamide, so it brightens skin tone, making it ideal for users with dull or uneven skin."
Output:
[
  {{"id": "F01", "content": "The serum contains 10% Vitamin C.", "dependencies": []}},
  {{"id": "F02", "content": "The serum contains niacinamide.", "dependencies": []}},
  {{"id": "F03", "content": "The serum brightens skin tone.", "dependencies": ["F01", "F02"]}},
  {{"id": "F04", "content": "The serum is ideal for users with dull or uneven skin.", "dependencies": ["F03"]}}
]
Note: Same principle — the causal connectors ("so", "making it") identify the dependency chain; they are NOT copied into content.

Example C (Negative Constraint Test — adjacent sentences, NO causal connector):
Input: "The product has an SPF 50+ rating. It comes in a 50ml tube."
Output:
[
  {{"id": "F01", "content": "The product has an SPF 50+ rating.", "dependencies": []}},
  {{"id": "F02", "content": "The product comes in a 50ml tube.", "dependencies": []}}
]

**Product/Brand to analyze:** {entity_full_name}

**Text to analyze:**
{paragraph}"""


async def extract_facts_from_paragraph_async(
    entity_full_name: str,
    aliases: List[str],
    paragraph: str,
    paragraph_idx: int,
    semaphore: asyncio.Semaphore
) -> Dict:
    """Extract logical facts from a single paragraph (async version with semaphore)"""
    async with semaphore:
        if not paragraph:
            return {
                "paragraph_idx": paragraph_idx,
                "facts": [],
                "fact_count": 0,
                "root_count": 0,
                "derived_count": 0
            }
        
        aliases_str = ", ".join(f'"{a}"' for a in aliases) if aliases else "none"
        prompt = LOGICAL_EXTRACTION_PROMPT.format(
            entity_full_name=entity_full_name,
            aliases_str=aliases_str,
            paragraph=paragraph
        )
        
        # Retry with exponential backoff for transient server errors (503 etc.)
        _max_retries = 4
        _backoff = 2.0  # seconds, doubles each retry
        for _attempt in range(_max_retries):
            try:
                response = await async_client.chat.completions.create(
                    model=BRAND_EXTRACTION_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=BRAND_EXTRACTION_TEMPERATURE,
                )
                break  # success
            except Exception as _e:
                err_str = str(_e)
                is_retryable = any(code in err_str for code in ("503", "overload", "rate_limit", "429", "timeout"))
                if is_retryable and _attempt < _max_retries - 1:
                    wait = _backoff * (2 ** _attempt)
                    print(f"\n      ↩️ [para{paragraph_idx}] retry {_attempt+1}/{_max_retries-1} after {wait:.0f}s: {err_str[:80]}")
                    await asyncio.sleep(wait)
                else:
                    raise  # non-retryable or exhausted retries
        try:
            
            _ct.log_call("step6", BRAND_EXTRACTION_MODEL,
                         response.usage.prompt_tokens, response.usage.completion_tokens,
                         label=f"para{paragraph_idx}")
            content = response.choices[0].message.content.strip()

            # Try to extract JSON
            json_match = re.search(r'\[[\s\S]*\]', content)
            if json_match:
                facts = json.loads(json_match.group())
            else:
                facts = json.loads(content)

            if not isinstance(facts, list):
                raise ValueError(f"Expected JSON array, got: {type(facts)}")

            # Validate each fact; discard invalid entries
            valid_facts = []
            seen_ids_in_para: set = set()
            for fact in facts:
                if not isinstance(fact, dict):
                    print(f"      ⚠️ [para{paragraph_idx}] fact is not a dict, skipped: {fact!r}")
                    continue
                fid = (fact.get('id') or '').strip()
                if not fid:
                    print(f"      ⚠️ [para{paragraph_idx}] fact missing id, skipped: {fact}")
                    continue
                # Duplicate id within a paragraph → skip later occurrence to avoid overwriting dependency mapping
                if fid in seen_ids_in_para:
                    print(f"      ⚠️ [para{paragraph_idx}] duplicate id={fid}, skipping later occurrence")
                    continue
                seen_ids_in_para.add(fid)
                if not (fact.get('content') or '').strip():
                    print(f"      ⚠️ [para{paragraph_idx}] fact id={fid} has empty content, skipped")
                    continue
                if not isinstance(fact.get('dependencies', []), list):
                    print(f"      ⚠️ [para{paragraph_idx}] fact id={fid} dependencies not a list, skipped")
                    continue
                valid_facts.append(fact)
            facts = valid_facts

            # Label fact_type
            for fact in facts:
                fact['fact_type'] = 'derived' if fact.get('dependencies') else 'root'
                fact['source_paragraph_idx'] = paragraph_idx

            root_count = sum(1 for f in facts if f['fact_type'] == 'root')
            derived_count = len(facts) - root_count
            
            return {
                "paragraph_idx": paragraph_idx,
                "facts": facts,
                "fact_count": len(facts),
                "root_count": root_count,
                "derived_count": derived_count
            }
        
        except json.JSONDecodeError as e:
            err_msg = f"JSON parsing failed: {str(e)}"
            print(f"\n      ⚠️ [para{paragraph_idx}] {err_msg}")
            return {
                "paragraph_idx": paragraph_idx,
                "facts": [],
                "fact_count": 0,
                "root_count": 0,
                "derived_count": 0,
                "error": err_msg,
            }
        except Exception as e:
            err_msg = str(e)
            # Quota / auth errors affect all subsequent requests — print prominently
            if "quota" in err_msg.lower() or "insufficient" in err_msg.lower() or "403" in err_msg:
                print(f"\n      ❌ [para{paragraph_idx}] API quota error (all subsequent requests will fail): {err_msg[:200]}")
            else:
                print(f"\n      ⚠️ [para{paragraph_idx}] {err_msg[:200]}")
            return {
                "paragraph_idx": paragraph_idx,
                "facts": [],
                "fact_count": 0,
                "root_count": 0,
                "derived_count": 0,
                "error": err_msg,
            }


async def extract_logical_facts_async(entity: Dict, paragraphs: List[str]) -> Dict:
    """Extract logical facts from all paragraphs for an entity (async version)"""
    entity_full_name = entity.get('full_name', entity.get('brand', 'Unknown'))
    keywords_used = [kw for kw in entity.get('keywords', []) if kw and kw != entity_full_name]

    if not paragraphs:
        return {
            "molecular_facts": [],
            "dependency_graph": {"roots": [], "edges": []},
            "fact_count": 0,
            "root_count": 0,
            "derived_count": 0,
            "paragraph_results": []
        }
    
    # Use semaphore to limit concurrent requests (avoid rate limiting)
    semaphore = asyncio.Semaphore(5)
    
    # Create tasks for all paragraphs
    tasks = [
        extract_facts_from_paragraph_async(entity_full_name, keywords_used, para, idx, semaphore)
        for idx, para in enumerate(paragraphs)
    ]
    
    # Execute all tasks concurrently
    paragraph_results = await asyncio.gather(*tasks)
    
    # Merge all facts with unique global IDs
    final_facts = []
    fact_id_mapping = {}  # (para_idx, original_id) -> new_id
    current_id = 1

    for para_result in paragraph_results:
        para_idx = para_result['paragraph_idx']
        for fact in para_result.get('facts', []):
            original_id = fact['id']
            new_id = f"F{current_id:02d}"
            fact_id_mapping[(para_idx, original_id)] = new_id
            fact['id'] = new_id
            fact['source_paragraph_idx'] = para_idx
            fact['_original_deps'] = fact.get('dependencies', [])  # resolve in next pass
            fact['dependencies'] = []
            final_facts.append(fact)
            current_id += 1

    # Resolve dependency IDs (same paragraph only)
    # Skip: (1) IDs the LLM hallucinated (not in mapping), (2) self-references
    for fact in final_facts:
        para_idx = fact['source_paragraph_idx']
        new_fid = fact['id']
        resolved = []
        for d in fact['_original_deps']:
            key = (para_idx, d)
            if key in fact_id_mapping:
                resolved.append(fact_id_mapping[key])
            else:
                print(f"      ⚠️ [para{para_idx}] {new_fid} depends on hallucinated ID: {d!r}, skipped")
        # Remove self-references (LLM hallucination: F01 depends on F01)
        fact['dependencies'] = [dep for dep in resolved if dep != new_fid]
        if len(resolved) != len(fact['dependencies']):
            print(f"      ⚠️ Removed self-referencing dependency: {new_fid}")
        del fact['_original_deps']
        if fact['dependencies']:
            fact['fact_type'] = 'derived'
    
    # Build dependency graph
    roots = [f['id'] for f in final_facts if f['fact_type'] == 'root']
    edges = []
    for fact in final_facts:
        for dep_id in fact.get('dependencies', []):
            edges.append({"from": dep_id, "to": fact['id']})
    
    total_facts = len(final_facts)
    root_count = len(roots)
    derived_count = total_facts - root_count
    
    return {
        "molecular_facts": final_facts,
        "dependency_graph": {"roots": roots, "edges": edges},
        "fact_count": total_facts,
        "root_count": root_count,
        "derived_count": derived_count,
        "paragraph_results": [
            {
                "paragraph_idx": r['paragraph_idx'],
                "fact_count": r['fact_count'],
                "root_count": r['root_count'],
                "derived_count": r['derived_count'],
                **({"error": r["error"]} if r.get("error") else {}),
            }
            for r in paragraph_results
        ]
    }


def _write_checkpoint(output_file: Path, data: Dict) -> None:
    """Atomically write partial results so resume can skip completed entities.

    Uses a temp-then-rename strategy to avoid corrupting the output file on
    a mid-write crash (rename is atomic on POSIX filesystems).
    """
    tmp = output_file.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        tmp.replace(output_file)
    except Exception as e:
        print(f"      ⚠️ Checkpoint write failed: {e}")
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _entity_needs_rerun(cached: Dict) -> bool:
    """True if an existing logical-extraction result should be re-processed.

    Error check comes FIRST: if any paragraph has an API/parsing error the
    entity is partial even when some facts were already extracted, so it must
    be re-run to fill in the missing paragraphs.

    Keep (return False) when:
      - No paragraph errors AND fact_count > 0.
      - No paragraph errors AND fact_count == 0 AND paragraph_results
        is non-empty: the LLM genuinely found nothing to extract.

    Re-run (return True) when:
      - Any paragraph recorded an error (quota, network, JSON decode).
      - fact_count == 0 AND paragraph_results is empty: old format that did
        not save errors — cannot rule out a silent failure.
    """
    para_results = cached.get('paragraph_results', [])
    # Errors take priority regardless of fact_count (partial extraction)
    for pr in para_results:
        if pr.get('error'):
            return True
    if cached.get('fact_count', 0) > 0:
        return False
    if not para_results:
        return True  # old format with no record — cannot verify
    # paragraph_results present, no errors, 0 facts → genuine empty result
    return False


async def _process_extractions_async(
    original_query: str,
    extractions: List[Dict],
    granularity: str,
    existing_by_name: Optional[Dict[str, Dict]] = None,
    checkpoint_file: Optional[Path] = None,
) -> Dict:
    """
    Run logical fact extraction for a single query's extractions list.
    granularity: 'sentence' or 'paragraph'; determines which matched_* field to read.
    existing_by_name: full_name → existing logical_extraction entry; used to skip entities that don't need reprocessing.
    checkpoint_file: if provided, writes atomically after each entity to prevent progress loss on crash.
    Returns the extraction result dict for this query (no file I/O).
    """
    print(f"\n    📝 Query: {original_query}")
    print(f"    🏷️ Processing {len(extractions)} brand-products")

    logical_extractions: List[Dict] = []
    seen_names: set = set()
    total_facts = total_root = total_derived = 0

    for extraction in extractions:
        full_name = extraction.get('full_name', '')
        if full_name in seen_names:
            print(f"      ⚠️ duplicate full_name={full_name!r}, skipping later occurrence")
            continue
        if full_name:
            seen_names.add(full_name)
        # Select fields based on granularity (sentence / paragraph mode)
        if granularity == 'sentence':
            matched_units = extraction.get('matched_sentences', [])
            unit_count = extraction.get('sentence_count', 0)
            unit_label = 'sentences'
        else:
            matched_units = extraction.get('matched_paragraphs', [])
            unit_count = extraction.get('paragraph_count', 0)
            unit_label = 'paragraphs'

        if unit_count == 0:
            print(f"      ⏭️ {full_name}: No matched {unit_label}, skipping")
            continue

        # Resume: reuse cached result if it has facts and no errors
        if existing_by_name and full_name in existing_by_name:
            cached = existing_by_name[full_name]
            if not _entity_needs_rerun(cached):
                n = cached.get('fact_count', 0)
                print(f"      ✅ {full_name}: cached ({n} facts), skipping")
                logical_extractions.append(cached)
                total_facts += cached.get('fact_count', 0)
                total_root += cached.get('root_count', 0)
                total_derived += cached.get('derived_count', 0)
                # No checkpoint write needed for cache hits — already on disk.
                continue

        print(f"      🔍 {full_name} ({unit_count} {unit_label} → logical extraction)", end="", flush=True)

        paragraphs = [u['text'] for u in matched_units]
        result = await extract_logical_facts_async(extraction, paragraphs)

        logical_extractions.append({
            "brand": extraction.get('brand'),
            "product": extraction.get('product'),
            "full_name": full_name,
            "entity_type": extraction.get('entity_type'),
            "mentioned_in_gemini": extraction.get('mentioned_in_gemini', False),
            "mentioned_in_gemini_uncited_only": extraction.get('mentioned_in_gemini_uncited_only', False),
            "mentioned_in_webpage": extraction.get('mentioned_in_webpage', False),
            "gemini_brand_rank": extraction.get('gemini_brand_rank'),
            "gemini_brand_rank_by_run": extraction.get('gemini_brand_rank_by_run') or {},
            "gemini_product_rank": extraction.get('gemini_product_rank'),
            "gemini_product_rank_by_run": extraction.get('gemini_product_rank_by_run') or {},
            "n_cited": extraction.get('n_cited'),
            "hit_rate": extraction.get('hit_rate'),
            "source_paragraphs": paragraphs,
            "molecular_facts": result['molecular_facts'],
            "dependency_graph": result['dependency_graph'],
            "fact_count": result['fact_count'],
            "root_count": result['root_count'],
            "derived_count": result['derived_count'],
            "paragraph_results": result.get('paragraph_results', []),
        })
        total_facts += result['fact_count']
        total_root += result['root_count']
        total_derived += result['derived_count']
        print(f" → {result['fact_count']} facts")

        # Incremental checkpoint: write after every newly-processed entity so that
        # a crash/quota failure does not lose already-completed work on the next resume.
        if checkpoint_file is not None:
            _write_checkpoint(checkpoint_file, {
                "granularity": granularity,
                "total_facts": total_facts,
                "original_query": original_query,
                "logical_extractions": logical_extractions,
                "statistics": {
                    "total_entities": len(extractions),
                    "processed_entities": len(logical_extractions),
                    "total_facts": total_facts,
                    "total_root": total_root,
                    "total_derived": total_derived,
                    "derived_ratio": f"{total_derived / total_facts * 100:.1f}%" if total_facts > 0 else "0%",
                },
            })

    print(f"    📊 {total_facts} molecular facts ({total_root} root, {total_derived} derived)")
    return {
        "original_query": original_query,
        "logical_extractions": logical_extractions,
        "statistics": {
            "total_entities": len(extractions),
            "processed_entities": len(logical_extractions),
            "total_facts": total_facts,
            "total_root": total_root,
            "total_derived": total_derived,
            "derived_ratio": f"{total_derived / total_facts * 100:.1f}%" if total_facts > 0 else "0%",
        },
    }


async def process_single_query_async(paragraph_file: Path, output_dir: Path) -> Optional[str]:
    """Process logical extraction for a single file (auto-detect single/multi query, async)"""
    # Skip if output already exists and has facts (resume support)
    stem = paragraph_file.stem
    for suffix in ('_sentences', '_paragraphs'):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    output_file = output_dir / f"{stem}_logical.json"
    # Load existing results for entity-level resume.
    # Use a list of per-query dicts to avoid full_name collisions across queries.
    existing_per_query: List[Dict[str, Dict]] = []
    if output_file.exists():
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
            def _build_qmap(les: list) -> Dict[str, Dict]:
                qmap: Dict[str, Dict] = {}
                for le in les:
                    fn = le.get('full_name', '')
                    if not fn:
                        continue
                    if fn in qmap:
                        print(f"      ⚠️ [resume] duplicate full_name={fn!r} within query, keeping latest entry")
                    qmap[fn] = le
                return qmap

            if existing_data.get('queries'):
                # Multi-query format: one dict per query, keyed by full_name
                for q in existing_data['queries']:
                    existing_per_query.append(_build_qmap(q.get('logical_extractions', [])))
            else:
                # Single-query format
                existing_per_query = [_build_qmap(existing_data.get('logical_extractions', []))]
            n_cached = sum(len(m) for m in existing_per_query)
            n_good = sum(
                1 for m in existing_per_query
                for le in m.values() if not _entity_needs_rerun(le)
            )
            if n_cached:
                print(f"    🔄 Resume: {n_good}/{n_cached} entities cached (have facts and no errors)")
        except Exception:
            existing_per_query = []  # Corrupt file → re-process all

    with open(paragraph_file, 'r', encoding='utf-8') as f:
        paragraph_data = json.load(f)

    granularity = paragraph_data.get('granularity', 'paragraph')
    queries_list = paragraph_data.get('queries') if isinstance(paragraph_data.get('queries'), list) else None

    if queries_list is not None:
        # ---- Multi-query path ----
        print(f"\n  📦 Multi-query: {paragraph_file.name} ({len(queries_list)} entries)")
        processed_queries: List[Dict] = []
        file_total_facts = 0
        for qi, q in enumerate(queries_list):
            q_result = await _process_extractions_async(
                original_query=str(q.get('original_query', '')),
                extractions=q.get('extractions', []),
                granularity=q.get('granularity', granularity),
                existing_by_name=existing_per_query[qi] if qi < len(existing_per_query) else {},
                # No entity-level checkpoint for multi-query (query-level checkpoint below).
            )
            processed_queries.append(q_result)
            file_total_facts += q_result['statistics']['total_facts']
            # Query-level checkpoint: save after each sub-query completes.
            _write_checkpoint(output_file, {
                "granularity": granularity,
                "total_facts": file_total_facts,
                "queries": processed_queries,
            })

        output_data: Dict = {
            "granularity": granularity,
            "total_facts": file_total_facts,
            "queries": processed_queries,
        }
    else:
        # ---- single-query path (backward compatibility) ----
        # Pass output_file so _process_extractions_async writes a checkpoint after
        # every entity — if the process crashes, the next run resumes from the last
        # completed entity instead of restarting from scratch.
        result = await _process_extractions_async(
            original_query=str(paragraph_data.get('original_query', '')),
            extractions=paragraph_data.get('extractions', []),
            granularity=granularity,
            existing_by_name=existing_per_query[0] if existing_per_query else {},
            checkpoint_file=output_file,
        )
        output_data = {
            "granularity": granularity,
            "total_facts": result['statistics']['total_facts'],
            **result,
        }

    # Final authoritative write (same format as checkpoints, no data loss).
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"    💾 Saved to: {output_file.name}")
    return str(output_file)


def process_single_query(paragraph_file: Path, output_dir: Path) -> Optional[str]:
    """Sync wrapper for async processing"""
    try:
        loop = asyncio.get_running_loop()
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, process_single_query_async(paragraph_file, output_dir))
            return future.result()
    except RuntimeError:
        return asyncio.run(process_single_query_async(paragraph_file, output_dir))


def process_all_files(output_dir: str = OUTPUT_DIR, category: str = "") -> List[str]:
    """Process all (or a single) paragraph file(s).

    Args:
        category: Optional substring to filter by category name, e.g. "camera".
                  Matched case-insensitively against the paragraph filename.
                  If empty, all files are processed.
    """
    print("=" * 80)
    print("Step 6: Logical Atomic Fact Extraction")
    if category:
        print(f"  🎯 Category filter: {category!r}")
    print("=" * 80)

    base_dir = Path(output_dir)
    if not base_dir.exists():
        print(f"❌ Output directory not found: {base_dir}")
        return []

    # Support both _sentences.json and _paragraphs.json suffixes
    all_files = sorted(
        list(base_dir.glob("*_sentences.json")) +
        list(base_dir.glob("*_paragraphs.json"))
    )

    if category:
        paragraph_files = [f for f in all_files if category.lower() in f.name.lower()]
        if not paragraph_files:
            print(f"❌ No files matching category={category!r}. Available:")
            for f in all_files:
                print(f"    {f.name}")
            return []
    else:
        paragraph_files = all_files

    print(f"📊 Found {len(paragraph_files)}/{len(all_files)} extraction files\n")

    result_files = []
    for i, paragraph_file in enumerate(paragraph_files, 1):
        print(f"[{i}/{len(paragraph_files)}] Processing: {paragraph_file.name}")

        output_file = process_single_query(paragraph_file, base_dir)
        if output_file:
            result_files.append(output_file)

    _ct.print_step_total("step6")
    _ct.save_step_summary("step6")
    _ct.print_cumulative(
        ["step1", "step2", "step4", "step4b", "step6"],
        title="Step 1–6 cumulative cost (step3/5 have no LLM calls)",
    )
    print("\n" + "=" * 80)
    print(f"Step 6 Complete! Processed {len(result_files)}/{len(paragraph_files)} files")
    print(f"Output directory: {base_dir}")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 6: Logical fact extraction")
    parser.add_argument(
        "--category", "-c",
        default="",
        help="Only process files whose name contains this substring (case-insensitive). "
             "e.g. --category camera  or  --category 'basketball shoes'",
    )
    args = parser.parse_args()
    process_all_files(category=args.category)

