"""
Complete RAID Pipeline

This module provides an end-to-end pipeline that integrates:
1. Category bootstrap (generate generic query)
2. Brand context building (from Step6 results)
3. Intent derivation (initial + 4W refinement)
4. Stage 2 query generation (tagged search queries; optional paraphrase)
"""

import os
import re
import glob
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from .llm_client import LLMClient
from .stage1_intent_derivation import IntentDerivationAgent
from .stage2_query_generation import QueryGenerationAgent
from .build_brand_context import build_brand_context_from_step6
from .utils import (
    save_json,
    load_json,
    sanitize_filename
)
from . import config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct


def _default_bootstrap_path(category: str) -> str:
    return os.path.join(
        config.BRAND_EXTRACTION_PIPELINE_DIR,
        f"category_{sanitize_filename(category)}.json",
    )


def _read_prompt_from_bootstrap(path: str) -> Optional[str]:
    """Return first stage_0_category_bootstrap prompt, if any."""
    data = load_json(path)
    items = data.get("brand_monitoring_queries", {}).get("stage_0_category_bootstrap") or []
    for item in items:
        if isinstance(item, dict):
            prompt = item.get("prompt")
            if prompt:
                return str(prompt)
    return None


def _write_queries_to_category_file(category: str, query_results: Dict[str, Any]) -> Optional[str]:
    """
    Merge stage_1_generated_queries into category_{category}.json so that
    step1_gemini_answer.py picks them up on the next run.

    Each entry follows the same format step1 expects:
        {prompt, kind, paraphrases}
    """
    path = _default_bootstrap_path(category)
    if not os.path.isfile(path):
        print(f"[!] category file not found, cannot write stage_1 queries: {path}")
        return None

    data = load_json(path)
    brand_monitoring = data.setdefault("brand_monitoring_queries", {})

    stage_entries = []
    for q in query_results.get("generated_queries", []):
        stage_entries.append({
            "prompt": q["query"],
            "kind": q.get("kind", ""),
            "paraphrases": q.get("paraphrases", []),
        })

    brand_monitoring["stage_1_generated_queries"] = stage_entries
    save_json(data, path, ensure_ascii=False)
    print(f"\nWritten {len(stage_entries)} stage_1 queries back to: {path}")
    return path


def resolve_generic_query(
    pipeline: "RAIDPipeline",
    category: str,
    explicit: Optional[str],
    bootstrap_file: Optional[str] = None,
) -> str:
    """
    Resolve the generic category query: explicit arg, then bootstrap JSON, else LLM.
    """
    if explicit:
        return explicit
    paths_to_try = []
    if bootstrap_file:
        paths_to_try.append(bootstrap_file)
    paths_to_try.append(_default_bootstrap_path(category))
    for path in paths_to_try:
        if path and os.path.isfile(path):
            prompt = _read_prompt_from_bootstrap(path)
            if prompt:
                print(f"Using generic query from bootstrap file: {path}")
                return prompt
    q = pipeline.generate_category_query(category)
    print("No bootstrap file with a prompt found; generated a new generic category query.")
    return q


class RAIDPipeline:
    """Complete RAID pipeline."""
    
    def __init__(self):
        """Initialize the pipeline with necessary agents."""
        self.llm = LLMClient()
        self.intent_agent = IntentDerivationAgent(self.llm)
        self.query_agent = QueryGenerationAgent()
    
    def generate_category_query(self, category: str) -> str:
        """
        Generate generic category query for brand discovery.
        
        Args:
            category: The category name
            
        Returns:
            Generic category query
        """
        return self.intent_agent.generate_generic_query(category)
    
    def create_bootstrap_file(
        self,
        category: str,
        generic_query: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Create a bootstrap JSON file for brand extraction pipeline.
        
        Args:
            category: The category name
            generic_query: The generic category query
            output_path: Path to save the file (defaults to pipeline directory)
            
        Returns:
            Path to the created file
        """
        if output_path is None:
            output_path = _default_bootstrap_path(category)

        # If file already exists, preserve other stages and only update stage_0
        if os.path.isfile(output_path):
            existing = load_json(output_path)
        else:
            existing = {"category": category, "brand_monitoring_queries": {}}

        existing["brand_monitoring_queries"]["stage_0_category_bootstrap"] = [
            {"prompt": generic_query}
        ]

        save_json(existing, output_path, ensure_ascii=False)
        print(f"\nCategory file written: {output_path}")
        print("\nNext steps:")
        print("1. Run brand_extraction_pipeline/step1_gemini_answer.py (picks up all category_*.json automatically)")
        print("2. Run Steps 2–6 to extract brands")
        print("3. Come back to continue with intent derivation and query generation")
        
        return output_path
     
    def run_from_brand_context(self, brand_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run the complete pipeline from brand context through intent derivation to generated queries.
        Results are merged into category_{category}.json (stage_1).
        """
        category = brand_context.get("category", "Unknown")
        
        print("\n" + "="*80)
        print(f"RAID PIPELINE: {category}")
        print("="*80 + "\n")
        
        # Stage 1: Intent Derivation
        intent_results = self.intent_agent.run_full_pipeline(
            category=category,
            brand_context=brand_context,
        )
        
        # Stage 2: Query Generation
        query_results = self.query_agent.run_generation(
            category=category,
            refined_intent=intent_results["REFINED_INTENT"],
            brand_context=brand_context,
            persona_analysis=intent_results.get("refinement_analysis", ""),
            n_paraphrases=1,
        )

        _write_queries_to_category_file(category, query_results)

        print("\n" + "="*80)
        print("RAID PIPELINE COMPLETE")
        print("="*80)
        print(f"\nCategory: {category}")
        print(f"Initial Intent: {intent_results['initial_intent']}")
        print(f"Refined Intent: {intent_results['REFINED_INTENT']}")
        print(f"Generated Queries: {query_results['query_count']}")
        
        return {
            "category": category,
            "generic_category_query": brand_context.get("generic_category_query", ""),
            "intent_derivation": intent_results,
            "query_generation": query_results,
        }
    
    def run_from_step6(self, step6_file: str, category: str, generic_query: str) -> Dict[str, Any]:
        """Run the complete pipeline starting from Step6 results."""
        print(f"Loading Step6 data from: {step6_file}")
        step6_data = load_json(step6_file)
        
        print(f"Building brand context for: {category}")
        brand_context = build_brand_context_from_step6(step6_data, category, generic_query)
        
        return self.run_from_brand_context(brand_context)


def main():
    """Main function for command-line usage."""
    import argparse

    _be_outputs = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "brand_extraction_pipeline", "outputs"
    )

    parser = argparse.ArgumentParser(
        description="Run complete RAID pipeline"
    )

    subparsers = parser.add_subparsers(dest='command', help='Pipeline commands')

    # Command 1: Generate category query
    query_parser = subparsers.add_parser(
        'generate-query',
        help='Generate generic category query'
    )
    query_parser.add_argument('--category', required=True, help='Category name')

    # Command 2: Create bootstrap file
    bootstrap_parser = subparsers.add_parser(
        'create-bootstrap',
        help='Create bootstrap file for brand extraction'
    )
    bootstrap_parser.add_argument('--category', required=True, help='Category name')
    bootstrap_parser.add_argument(
        '--query',
        help='Generic category query (default: generate via LLM, same as generate-query)',
    )
    bootstrap_parser.add_argument('--output', help='Output file path')

    # Command 3: Run from Step6
    step6_parser = subparsers.add_parser(
        'run-from-step6',
        help='Run complete pipeline from Step6 results'
    )
    step6_parser.add_argument(
        '--step6_file',
        default=None,
        help=f'Path to Step6 *_logical.json file (default: auto-detect in {_be_outputs})',
    )
    step6_parser.add_argument('--category', required=True, help='Category name')
    step6_parser.add_argument(
        '--query',
        help='Generic category query (default: read from category bootstrap JSON, else generate)',
    )
    step6_parser.add_argument(
        '--bootstrap-file',
        help='Override path to category_bootstrap_*.json when resolving --query',
    )
    
    # Command 4: Run all *_logical.json files in one go
    all_parser = subparsers.add_parser(
        'run-all',
        help='Run run-from-step6 for every *_logical.json in the outputs directory',
    )
    all_parser.add_argument(
        '--outputs-dir',
        default=_be_outputs,
        help=f'Directory containing *_logical.json files (default: {_be_outputs})',
    )
    all_parser.add_argument(
        '--skip',
        nargs='+',
        default=[],
        metavar='CATEGORY',
        help=(
            'Category name(s) to skip (case-insensitive substring match). '
            'Quote multi-word names: --skip laptop "basketball shoes"'
        ),
    )

    # Command 5: Run from brand context
    context_parser = subparsers.add_parser(
        'run-from-context',
        help='Run pipeline from existing brand context'
    )
    context_parser.add_argument('--context_file', required=True, help='Path to brand context JSON')
    
    args = parser.parse_args()
    
    pipeline = RAIDPipeline()
    
    if args.command == 'generate-query':
        query = pipeline.generate_category_query(args.category)
        print(f"\nGenerated Query:\n{query}")
        
    elif args.command == 'create-bootstrap':
        generic_q = resolve_generic_query(pipeline, args.category, args.query)
        pipeline.create_bootstrap_file(
            args.category,
            generic_q,
            args.output
        )
        
    elif args.command == 'run-from-step6':
        step6_file = args.step6_file
        if not step6_file:
            # Match by category name: *_{category}_bootstrap_logical.json
            safe_cat = args.category.replace(" ", "?")  # glob-safe: spaces → ?
            candidates = sorted(glob.glob(
                os.path.join(_be_outputs, f"*_{safe_cat}_bootstrap_logical.json")
            ))
            if len(candidates) == 1:
                step6_file = candidates[0]
                print(f"Auto-detected Step6 file: {step6_file}")
            elif len(candidates) == 0:
                step6_parser.error(
                    f"No *_{args.category}_bootstrap_logical.json found in {_be_outputs}. "
                    f"Use --step6_file."
                )
            else:
                step6_parser.error(
                    f"Multiple matches for category={args.category!r} in {_be_outputs}. "
                    f"Specify one with --step6_file.\n  " + "\n  ".join(candidates)
                )
        generic_q = resolve_generic_query(
            pipeline,
            args.category,
            args.query,
            args.bootstrap_file,
        )
        pipeline.run_from_step6(
            step6_file,
            args.category,
            generic_q
        )
        _ct.print_step_total("query_gen")
        _ct.save_step_summary("query_gen")

    elif args.command == 'run-all':
        logical_files = sorted(glob.glob(os.path.join(args.outputs_dir, "*_logical.json")))
        if not logical_files:
            print(f"No *_logical.json files found in {args.outputs_dir}")
            sys.exit(1)

        # Derive category from filename: {model}_{category}_bootstrap_logical.json
        # Strip any model prefix (gemini_ / gpt_ / etc.) by removing up to first underscore,
        # then normalize whitespace to guard against accidental double-spaces in filenames.
        _ws = re.compile(r'\s+')

        def _infer_category(fpath: str) -> str:
            name = os.path.basename(fpath).removesuffix("_bootstrap_logical.json")
            raw = name[name.index("_") + 1:] if "_" in name else name
            return _ws.sub(" ", raw).strip()

        # Normalize skip terms the same way so "basketball  shoes" == "basketball shoes".
        skip_lower = [_ws.sub(" ", s).strip().lower() for s in args.skip]
        todo = [
            (f, _infer_category(f)) for f in logical_files
            if not any(s in _infer_category(f).lower() for s in skip_lower)
        ]

        print(f"\n{'='*80}")
        print(f"run-all: {len(todo)} categories to process")
        for _, cat in todo:
            print(f"  • {cat}")
        print(f"{'='*80}\n")

        results = []
        for i, (fpath, cat) in enumerate(todo, 1):
            print(f"\n[{i}/{len(todo)}] ── {cat} ──")
            generic_q = resolve_generic_query(pipeline, cat, None)
            try:
                pipeline.run_from_step6(fpath, cat, generic_q)
                results.append((cat, True, None))
            except Exception as exc:
                print(f"  ❌ {cat} failed: {exc}")
                results.append((cat, False, str(exc)))

        print(f"\n{'='*80}")
        print("run-all summary")
        print(f"{'='*80}")
        for cat, ok, err in results:
            status = "✅" if ok else f"❌ {err}"
            print(f"  {cat}: {status}")
        _ct.print_step_total("query_gen")
        _ct.save_step_summary("query_gen")

    elif args.command == 'run-from-context':
        brand_context = load_json(args.context_file)
        pipeline.run_from_brand_context(brand_context)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()


