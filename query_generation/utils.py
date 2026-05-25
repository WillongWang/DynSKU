"""
Utility functions for RAID G-SEO workflow
"""

import json
import os
from typing import Dict, List, Any
from datetime import datetime
import re


def sanitize_filename(name: str, max_length: int = 100) -> str:
    """
    Sanitize a string to be used as a filename.
    
    Args:
        name: The string to sanitize
        max_length: Maximum length of the filename
        
    Returns:
        Sanitized filename string
    """
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', name)
    sanitized = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', sanitized)
    sanitized = sanitized.strip()
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length]
    return sanitized


def save_json(data: Any, filepath: str, ensure_ascii: bool = False) -> None:
    """
    Save data as JSON file with pretty formatting.
    
    Args:
        data: Data to save
        filepath: Path to save the file
        ensure_ascii: Whether to ensure ASCII encoding
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=ensure_ascii, indent=2)
    print(f"Saved: {filepath}")


def load_json(filepath: str) -> Any:
    """
    Load data from JSON file.
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        Loaded data
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_brand_context_for_prompt(brand_context: Dict[str, Any]) -> str:
    """
    Format brand context dictionary into a string suitable for LLM prompts.
    
    Args:
        brand_context: Brand context dictionary with category, brands, and descriptions
        
    Returns:
        Formatted string
    """
    lines = [
        f"Category: {brand_context.get('category', 'N/A')}",
        f"Generic Query: {brand_context.get('generic_category_query', 'N/A')}",
        "",
        "Brands:",
    ]
    
    for brand_desc in brand_context.get('brand_descriptions', []):
        brand = brand_desc.get('brand', 'Unknown')
        lines.append(f"\n### {brand}")
        
        # Add brand-level facts
        brand_facts = brand_desc.get('brand_level_facts', [])
        if brand_facts:
            lines.append("Brand Facts:")
            for fact in brand_facts:
                lines.append(f"  - {fact}")
        
        # Add entity-level facts
        entities = brand_desc.get('entities', [])
        if entities:
            lines.append("Products:")
            for entity in entities:
                full_name = entity.get('full_name', 'N/A')
                facts = entity.get('facts', [])
                if facts:
                    lines.append(f"  {full_name}:")
                    for fact in facts:
                        lines.append(f"    - {fact}")
        
        # Add description text if available
        desc_text = brand_desc.get('description_text', '')
        if desc_text and not (brand_facts or entities):
            lines.append(desc_text)
    
    return "\n".join(lines)


def create_metadata(category: str, operation: str) -> Dict[str, Any]:
    """
    Create metadata dictionary for tracking operations.
    
    Args:
        category: The category being processed
        operation: The operation being performed
        
    Returns:
        Metadata dictionary
    """
    return {
        "timestamp": datetime.now().isoformat(),
        "category": category,
        "operation": operation,
        "version": "1.0.0"
    }

