"""
Stage 2: Query Generation

This module implements the query generation stage of RAID:
- Generate diverse, specific search queries based on refined intent
- Each query is tagged with a kind (novice_informational, expert_technical, etc.)
- Optionally paraphrase each query to reduce LLM grounding randomness
"""

import os
import json
import re
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from .llm_client import LLMClient
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct
from .prompts import GENERATE_SPECIFIC_QUERIES_PROMPT, PARAPHRASE_QUERY_PROMPT
from .utils import (
    load_json,
    create_metadata,
    format_brand_context_for_prompt
)
from . import config

EXPECTED_KINDS = {
    "novice_informational",
    "novice_comparison",
    "expert_technical",
    "expert_comparison",
    "buyer_decision",
    "general_why",
}


class QueryGenerationAgent:
    """Agent for generating specific search queries."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client or LLMClient(
            model=config.OPTIMIZATION_MODEL,
            temperature=0.8,
        )

    def generate_queries(
        self,
        refined_intent: str,
        brand_context: Dict[str, Any],
        persona_analysis: str = "",
    ) -> Dict[str, Any]:
        """
        Generate 12 specific search queries tagged by kind.

        Args:
            refined_intent: Refined search intent from Stage 1
            brand_context: Brand context dictionary
            persona_analysis: Full 4W analysis text from Stage 1 (WHO/WHAT/WHY section)

        Returns:
            Dictionary with 'queries' (list of {query, kind}) and 'full_response'
        """
        print("Generating specific search queries...")

        brand_context_str = format_brand_context_for_prompt(brand_context)

        prompt = GENERATE_SPECIFIC_QUERIES_PROMPT.format(
            refined_intent=refined_intent,
            persona_analysis=persona_analysis or "(not provided)",
            brand_context=brand_context_str,
        )

        response = self.llm.generate(prompt)

        queries = []
        parsing_errors = []

        try:
            # Strip optional markdown fences the LLM might add
            cleaned = re.sub(r"^```[a-z]*\n?", "", response.strip(), flags=re.MULTILINE)
            cleaned = re.sub(r"\n?```$", "", cleaned.strip())
            items = json.loads(cleaned)

            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    parsing_errors.append(f"Item {idx}: not a dict: {item}")
                    continue
                q = item.get("query", "").strip()
                k = item.get("kind", "").strip().lower()
                if not q:
                    parsing_errors.append(f"Item {idx}: empty query")
                elif len(q) < 5:
                    parsing_errors.append(f"Item {idx}: query too short: '{q}'")
                elif len(q) > 120:
                    parsing_errors.append(f"Item {idx}: query too long ({len(q)} chars)")
                elif k not in EXPECTED_KINDS:
                    parsing_errors.append(f"Item {idx}: unknown kind '{k}' for query '{q}'")
                else:
                    queries.append({"query": q, "kind": k})

        except json.JSONDecodeError as e:
            print(f"[✗] JSON parse error: {e}")
            print(f"[!] Response preview:\n{response}")
            parsing_errors.append(f"JSONDecodeError: {e}")

        print(f"\n[Query Parsing Summary]")
        print(f"  Queries extracted: {len(queries)}")
        print(f"  Parsing errors:    {len(parsing_errors)}")
        if parsing_errors:
            for err in parsing_errors:
                print(f"  - {err}")

        kind_counts = {}
        for q in queries:
            kind_counts[q["kind"]] = kind_counts.get(q["kind"], 0) + 1
        missing_kinds = EXPECTED_KINDS - set(kind_counts.keys())
        if missing_kinds:
            print(f"[!] Missing kind categories: {missing_kinds}")
        else:
            print(f"[✓] All 6 kind categories covered: {kind_counts}")

        return {"queries": queries, "full_response": response}

    def paraphrase_queries(
        self,
        queries: List[Dict[str, str]],
        n_paraphrases: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Produce n semantic paraphrases for each query.

        Args:
            queries: List of {query, kind} dicts
            n_paraphrases: How many paraphrases per original query (1-2 recommended)

        Returns:
            List of {query, kind, paraphrases} dicts
        """
        if n_paraphrases == 0:
            return [dict(q, paraphrases=[]) for q in queries]

        print(f"\nGenerating {n_paraphrases} paraphrase(s) per query ({len(queries)} queries)...")
        enriched = []
        for i, item in enumerate(queries, 1):
            paraphrases = []
            for p_idx in range(n_paraphrases):
                prompt = PARAPHRASE_QUERY_PROMPT.format(query=item["query"])
                result = self.llm.generate(prompt)
                paraphrases.append(result.strip())
                print(f"  [{i}/{len(queries)}] paraphrase {p_idx + 1}: {result.strip()}")
            enriched.append(dict(item, paraphrases=paraphrases))
        return enriched

    def run_generation(
        self,
        category: str,
        refined_intent: str,
        brand_context: Dict[str, Any],
        persona_analysis: str = "",
        n_paraphrases: int = 1,
    ) -> Dict[str, Any]:
        """
        Run the full query generation process.

        Args:
            category: The category name
            refined_intent: Refined search intent from Stage 1
            brand_context: Brand context dictionary
            persona_analysis: 4W analysis text from Stage 1 (WHO/WHAT/WHY)
            n_paraphrases: Paraphrases per query (0 = disabled, 1-2 recommended)

        Returns:
            Dictionary containing generated queries with kinds and paraphrases
        """
        print("\n" + "=" * 80)
        print("STAGE 2: QUERY GENERATION")
        print("=" * 80 + "\n")

        generation_result = self.generate_queries(
            refined_intent, brand_context, persona_analysis
        )

        queries_with_paraphrases = self.paraphrase_queries(
            generation_result["queries"], n_paraphrases=n_paraphrases
        )

        results = {
            "metadata": create_metadata(category, "query_generation"),
            "category": category,
            "refined_intent": refined_intent,
            "n_paraphrases": n_paraphrases,
            "generated_queries": queries_with_paraphrases,
            "query_count": len(queries_with_paraphrases),
            "full_response": generation_result["full_response"],
        }

        print("\n" + "=" * 80)
        print("QUERY GENERATION COMPLETE")
        print("=" * 80)
        print(f"\nTotal queries: {len(queries_with_paraphrases)}")

        return results


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate specific queries based on refined intent"
    )
    parser.add_argument(
        "--intent_file",
        required=True,
        help="Path to intent derivation JSON file"
    )
    parser.add_argument(
        "--brand_context_file",
        required=True,
        help="Path to brand context JSON file"
    )
    
    args = parser.parse_args()
    
    # Load intent
    print(f"Loading intent from: {args.intent_file}")
    intent_data = load_json(args.intent_file)
    category = intent_data.get("category", "Unknown")
    refined_intent = intent_data.get("REFINED_INTENT", "")
    
    # Load brand context
    print(f"Loading brand context from: {args.brand_context_file}")
    brand_context = load_json(args.brand_context_file)
    
    # Run query generation
    agent = QueryGenerationAgent()
    agent.run_generation(
        category=category,
        refined_intent=refined_intent,
        brand_context=brand_context,
    )
    
    _ct.print_step_total("query_gen")
    _ct.save_step_summary("query_gen")
    print("\n✓ Query generation completed successfully!")


if __name__ == "__main__":
    main()
