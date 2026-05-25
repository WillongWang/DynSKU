"""
Build brand context from Step6 logical extraction results.

This script converts Step6 molecular facts into a structured brand context
that can be used for intent derivation.
"""

from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Optional
from .utils import save_json, load_json


def build_brand_context_from_step6(
    step6_data: Dict[str, Any],
    category: str,
    generic_query: str
) -> Dict[str, Any]:
    """
    Build brand context from Step6 logical extraction data.
    
    Args:
        step6_data: Step6 logical extraction JSON data
        category: The category name
        generic_query: The generic category query used
        
    Returns:
        Brand context dictionary with structure:
        {
            "category": str,
            "generic_category_query": str,
            "brands": List[str],
            "brand_descriptions": List[{
                "brand": str,
                "brand_level_facts": List[str],
                "entities": List[{
                    "full_name": str,
                    "entity_type": str,
                    "product": str,
                    "facts": List[str]
                }],
                "description_text": str
            }]
        }
    """
    by_brand = defaultdict(lambda: {
        "brand_level_facts": [],
        "entities": []
    })
    
    # Aggregate facts by brand
    for le in step6_data.get("logical_extractions", []):
        brand = le.get("brand") or "UNKNOWN"
        entity = {
            "full_name": le.get("full_name", ""),
            "entity_type": le.get("entity_type", ""),
            "product": le.get("product"),
            "facts": [
                f.get("content", "")
                for f in le.get("molecular_facts", [])
                if f.get("content")
            ],
        }
        
        bucket = by_brand[brand]
        
        # Separate brand-level facts from product-level facts
        if entity["entity_type"] == "brand_only":
            bucket["brand_level_facts"].extend(entity["facts"])
        else:
            bucket["entities"].append(entity)
    
    # Build final brand descriptions
    brand_descriptions = []
    brands = []
    
    for brand, data in by_brand.items():
        brands.append(brand)
        
        # Add brand name to the data
        data["brand"] = brand
        
        # Concatenate all facts into description text
        description_lines = []
        if data["brand_level_facts"]:
            description_lines.extend(data["brand_level_facts"])
        for ent in data["entities"]:
            description_lines.extend(ent["facts"])
        
        # Filter out empty strings
        data["description_text"] = "\n".join(filter(None, description_lines))
        brand_descriptions.append(data)
    
    return {
        "category": category,
        "generic_category_query": generic_query,
        "brands": sorted(brands),
        "brand_descriptions": brand_descriptions,
    }


def build_from_file(
    step6_file: str,
    category: str,
    generic_query: str,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build brand context from a Step6 file. Does not write to disk by default; writes to output_path only if provided.
    """
    print(f"Loading Step6 data from: {step6_file}")
    step6_data = load_json(step6_file)
    
    print(f"Building brand context for category: {category}")
    brand_context = build_brand_context_from_step6(
        step6_data,
        category,
        generic_query
    )
    
    if output_path:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        save_json(brand_context, str(out), ensure_ascii=False)
        print(f"Saved brand context to: {out}")
    
    print(f"\nBrand Context Summary:")
    print(f"  Category: {category}")
    print(f"  Total Brands: {len(brand_context['brands'])}")
    print(f"  Brands: {', '.join(brand_context['brands'])}")
    
    return brand_context


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Build brand context from Step6 logical extraction results"
    )
    parser.add_argument(
        "--step6_file",
        required=True,
        help="Path to Step6 logical extraction JSON file"
    )
    parser.add_argument(
        "--category",
        required=True,
        help="Category name"
    )
    parser.add_argument(
        "--generic_query",
        help="Generic category query (default: same resolution as pipeline run-from-step6)",
    )
    parser.add_argument(
        "--bootstrap-file",
        help="Override path to category_bootstrap_*.json when resolving generic query",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Optional: write brand context to this JSON path; omit to skip writing",
    )
    
    args = parser.parse_args()

    # Lazy import: pipeline imports this module at package load time
    from query_generation.pipeline import RAIDPipeline, resolve_generic_query

    generic_q = resolve_generic_query(
        RAIDPipeline(),
        args.category,
        args.generic_query,
        args.bootstrap_file,
    )

    brand_context = build_from_file(
        args.step6_file,
        args.category,
        generic_q,
        output_path=args.output,
    )
    
    print("\n✓ Brand context built successfully!")


if __name__ == "__main__":
    main()


