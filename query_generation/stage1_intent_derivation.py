"""
Stage 1: Intent Derivation

This module implements the intent derivation stage of RAID:
1. Generate generic category query (Step 1.1)
2. Infer initial search intent from brand context (Step 2)
3. Refine intent through 4W deep reflection (Step 3)
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional
from .llm_client import LLMClient
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import cost_tracker as _ct
from .prompts import (
    GENERATE_GENERIC_CATEGORY_QUERY_PROMPT,
    INFER_INTENT_PROMPT,
    DEEP_REFLECT_PROMPT
)
from .utils import (
    load_json,
    format_brand_context_for_prompt,
    create_metadata
)
from . import config


class IntentDerivationAgent:
    """Agent for deriving and refining search intents."""
    
    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Initialize the intent derivation agent.
        
        Args:
            llm_client: LLM client instance (creates new one if not provided)
        """
        self.llm = llm_client or LLMClient()
    
    def generate_generic_query(self, category: str) -> str:
        """
        Generate a generic category query for brand discovery.
        
        Args:
            category: The category name
            
        Returns:
            Generic category query string
        """
        print(f"Generating generic category query for: {category}")
        
        prompt = GENERATE_GENERIC_CATEGORY_QUERY_PROMPT.format(category=category)
        query = self.llm.generate(prompt)
        
        return query
    
    def infer_initial_intent(self, brand_context: Dict[str, Any]) -> str:
        """
        Infer initial search intent from brand context.
        
        Args:
            brand_context: Brand context dictionary
            
        Returns:
            Initial search intent string
        """
        
        brand_context_str = format_brand_context_for_prompt(brand_context)
        prompt = INFER_INTENT_PROMPT.format(brand_context=brand_context_str)
        
        intent = self.llm.generate(prompt)
        
        print(f"Initial Intent:\n{intent}")
        return intent
    
    def refine_intent_4w(
        self,
        initial_intent: str,
        brand_context: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Refine intent through 4W deep reflection.
        
        Args:
            initial_intent: Initial search intent
            brand_context: Brand context dictionary
            
        Returns:
            Dictionary with 'analysis' and 'refined_intent'
        """
        
        brand_context_str = format_brand_context_for_prompt(brand_context)
        prompt = DEEP_REFLECT_PROMPT.format(
            initial_intent=initial_intent,
            brand_context=brand_context_str
        )
        
        response = self.llm.generate(prompt) 
        
        # Extract refined intent from response with error detection
        refined_intent = ""
        extraction_method = "none"
        
        try:
            if "FINAL REFINED INTENT" in response:
                parts = response.split("FINAL REFINED INTENT")
                if len(parts) > 1:
                    # Remove common formatting characters: *, :, ", whitespace
                    refined_intent = parts[1].strip()
                    refined_intent = refined_intent.lstrip('*:').strip()
                    refined_intent = refined_intent.strip('"\'').strip()
                    
                    if refined_intent:
                        extraction_method = "explicit_marker"
                        print(f"[✓] Successfully extracted REFINED_INTENT using explicit marker")
                    else:
                        print(f"[!] Warning: Found 'FINAL REFINED INTENT' marker but extracted empty string")
        except Exception as e:
            print(f"[✗] Error extracting REFINED_INTENT from explicit marker: {type(e).__name__}: {str(e)}")
            print(f"[!] Will try fallback extraction method")

        if not refined_intent:
            # Fallback: use last line as refined intent
            try:
                lines = [line.strip() for line in response.strip().split('\n') if line.strip()]
                if lines:
                    refined_intent = lines[-1]
                    extraction_method = "last_line_fallback"
                    print(f"[!] Using fallback: extracted last non-empty line as REFINED_INTENT")
                else:
                    refined_intent = initial_intent
                    extraction_method = "initial_intent_fallback"
                    print(f"[✗] Error: Response has no non-empty lines, using INITIAL_INTENT as fallback")
            except Exception as e:
                print(f"[✗] Error in fallback extraction: {type(e).__name__}: {str(e)}")
                refined_intent = initial_intent
                extraction_method = "error_fallback"
                print(f"[!] Using INITIAL_INTENT due to extraction error")
        
        # Validation check
        if not refined_intent or len(refined_intent.strip()) < 10:
            print(f"[!] Warning: REFINED_INTENT seems too short (length: {len(refined_intent)})")
            print(f"[!] REFINED_INTENT: '{refined_intent}'")
            if refined_intent != initial_intent:
                print(f"[!] Consider reviewing the LLM response")
        
        print(f"\n[Extraction Method: {extraction_method}]")
        print(f"FINAL REFINED INTENT: {refined_intent}")
        
        return {
            "analysis": response,
            "REFINED_INTENT": refined_intent
        }
    
    def run_full_pipeline(
        self,
        category: str,
        brand_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Run the complete intent derivation pipeline.

        Args:
            category: The category name
            brand_context: Brand context dictionary

        Returns:
            Dictionary containing all intent derivation results
        """
        print("\n" + "="*80)
        print("STAGE 1: INTENT DERIVATION")
        print("="*80 + "\n")
        
        # Step 2: Infer initial intent
        initial_intent = self.infer_initial_intent(brand_context)
        
        print("\n" + "-"*80 + "\n")
        
        # Step 3: Refine through 4W reflection
        refinement_result = self.refine_intent_4w(initial_intent, brand_context)
        
        # Compile results
        results = {
            "metadata": create_metadata(category, "intent_derivation"),
            "category": category,
            "generic_category_query": brand_context.get("generic_category_query", ""),
            "initial_intent": initial_intent,
            "refinement_analysis": refinement_result["analysis"],
            "REFINED_INTENT": refinement_result["REFINED_INTENT"]
        }

        
        print("\n" + "="*80)
        print("INTENT DERIVATION COMPLETE")
        print("="*80)
        
        return results


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Derive and refine search intent from brand context"
    )
    parser.add_argument(
        "--brand_context_file",
        required=True,
        help="Path to brand context JSON file"
    )
    args = parser.parse_args()
    
    # Load brand context
    print(f"Loading brand context from: {args.brand_context_file}")
    brand_context = load_json(args.brand_context_file)
    category = brand_context.get("category", "Unknown")
    
    # Run intent derivation
    agent = IntentDerivationAgent()
    agent.run_full_pipeline(
        category=category,
        brand_context=brand_context,
    )
    _ct.print_step_total("query_gen")
    _ct.save_step_summary("query_gen")


if __name__ == "__main__":
    main()

