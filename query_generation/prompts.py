"""
Prompt templates for RAID workflow
All prompts follow the methodology from PROMPT_GENERATION.md
"""


# ============================================================================
# Stage 0: Category Bootstrap
# ============================================================================

GENERATE_GENERIC_CATEGORY_QUERY_PROMPT = """# Role
You are a senior search intent and retrieval strategy expert.

# Input
[Category]:
\"\"\"
{category}
\"\"\"

# Task
Generate 1 "Generic Category Query" that can trigger search engines/generative search engines to return a comprehensive answer about "common brands and representative products/series in this category".

# Constraints
1. Lean towards "brand inventory/shopping entry point", not single-parameter comparison.
2. Generic and reusable across user roles (not bound to specific budget/region/demographics unless the category itself requires it).
3. Do NOT enumerate specific brand names or product lines — the query must be brand-agnostic so search engines surface results naturally.

# Output
Return exactly 1 query sentence, no explanation or formatting.
"""


# ============================================================================
# Stage 1: Intent Derivation
# ============================================================================

INFER_INTENT_PROMPT = """# Role
You are a Search Intent Specialist.

# Input
[Brand & Product Context]:
\"\"\"
{brand_context}
\"\"\"

# Task
Based on the brand and product descriptions, infer the "most likely initial search intent". 
You need to answer: When content creators organize content around these brands & products and features, what user goal are they most likely trying to cover?

# Constraints
1. Only infer based on the input — do not add assumptions beyond what is provided.
2. Output must be a single sentence clearly pointing to "what users are searching for / what decision they want to make".

# Output
Return the intent as a single sentence, no explanation or formatting.
"""


DEEP_REFLECT_PROMPT = """# Role
You are a User Research Expert responsible for using "multi-role perspective" to generalize the initial intent into a more robust searchable intent.

# Inputs
[Initial Intent]:
\"{initial_intent}\"

[Brand & Product Context]:
\"\"\"
{brand_context}
\"\"\"

# Task: The 4W Reflection Cycle
Please complete the following 4W reasoning in order, constrained by the brand & product context:

## 1) WHO (User Role Inference)
Identify 3 distinct and representative user personas (e.g., novice, expert, decision-maker/buyer, etc.).
Requirement: Perspectives should be balanced (cover at least two of: technical/business/general public).

## 2) WHAT (Need Breakdown)
For each persona, provide:
- Background and knowledge level
- Their "explicit query" they would type (one sentence)
- Their real "implicit need" they want to solve (one sentence)

## 3) WHY (Gap Analysis)
Analyze the gaps between [Initial Intent] and these persona needs:
- What information is insufficient, too vague, not actionable, lacking professional depth, or missing comparison dimensions?

## 4) HOW (Generalization & Reconstruction)
Synthesize WHO/WHAT/WHY to rewrite [Initial Intent] into a stronger [REFINED_INTENT]:
- Retain the core information focus (brands & products and their key differentiators)
- Cover retrieval expressions for more personas

# Output Format
First output the analysis for steps 1-3, then output:
**FINAL REFINED INTENT**: (one sentence)
"""


# ============================================================================
# Stage 2: Query Generation
# ============================================================================

GENERATE_SPECIFIC_QUERIES_PROMPT = """# Role
You are a Search Query Specialist and User Intent Expert.

# Input
[Refined Intent]:
\"{refined_intent}\"

[Persona Analysis] (from prior stage, use as grounding for query diversity):
\"{persona_analysis}\"

[Brand & Product Context]:
\"\"\"
{brand_context}
\"\"\"

# Task
Based on the refined intent, persona analysis, and brand & product context, generate exactly 12 specific search queries that users might actually type into a search engine.

# Requirements
You MUST produce exactly 2 queries for each of the following 6 kind categories. Every query must be tagged with its kind.

| kind | Description |
|------|-------------|
| novice_informational | Broad discovery questions a first-time or casual buyer/user, or student would ask
| novice_comparison | Side-by-side brand or product comparisons framed for a beginner |
| expert_technical | Specification-, performance- or attribute-focused queries from a knowledgeable user.
| expert_comparison | Deep feature or evidence comparisons requiring domain expertise: e.g., benchmarks for electronics; ingredient/efficacy/clinical data for beauty or supplements; performance metrics for EVs or footwear |
| buyer_decision | Purchase-oriented queries with budget, value, timing, or "which to buy" framing |
| general_why | Background or reasoning questions (why X, is X worth it, what makes X different, etc.) |

Additional constraints:
- Natural and realistic phrasing (how real users actually search); mix short-tail and long-tail within each kind
- Every query must be grounded in the provided brand & product context (no invented brands, products, or specs)
- Do not repeat the same brand & product pairing across queries

# Output Format
Return a JSON array of objects, one object per query:
[
  {{"query": "<query text>", "kind": "<kind>"}},
  ...
]
Output only valid JSON. No extra explanation or markdown fences.
"""


# ============================================================================
# Stage 2 Auxiliary: Semantic Paraphrase
# ============================================================================

PARAPHRASE_QUERY_PROMPT = """# Role
You are a linguistic paraphrase specialist. Your only job is to rewrite a search query using different words and sentence structure while preserving its exact meaning, domain focus, and specificity level.

# Input
[Original Query]:
\"{query}\"

# Rules
1. Change wording and syntax — do NOT keep more than 3 consecutive words from the original.
2. Do NOT change the domain, brand & product names, or the type of information being requested.
3. Do NOT make the query more or less specific than the original.
4. Do NOT add new constraints (budget, region, date) unless the original already has them.

# Output
Return only the paraphrased query as a single plain sentence — no explanation, no quotes, no extra punctuation.
"""


# ============================================================================
# Utility: Brand Description Compression (Optional)
# ============================================================================

COMPRESS_BRAND_DESCRIPTION_PROMPT = """# Role
You are an information compression and fact-checking expert.

# Input
[Brand]: {brand}

[Facts]:
{facts}

# Task
Compress the Facts into a shorter "brand description" for subsequent intent derivation.

# Hard Constraints
1. Only rephrase or lightly rewrite the input Facts. No new facts, parameters, comparison conclusions, or subjective evaluations.
2. Do not write generalized judgments ("best", "strongest", "suitable for everyone") unless they explicitly appear in the Facts.

# Output
Return the compressed description in Chinese, 1 paragraph, as concise as possible. No additional formatting.
"""


