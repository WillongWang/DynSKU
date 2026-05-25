"""
LLM call cost tracker (shared module).

Usage:
    from cost_tracker import cost_tracker
    cost_tracker.log_call("step4", model, input_tokens, output_tokens, label="chunk_0")
    cost_tracker.print_step_total("step4")
    cost_tracker.save_step_summary("step4")          # persist for cross-step accumulation
    cost_tracker.print_cumulative(["step1", ...])    # call in step6
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Model price table (USD / 1M tokens)
# Model names match the MODEL_ID constants in config.py
# Prices reflect official models; update from actual billing when using a proxy API
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PRICES: Dict[str, Dict[str, float]] = {
    # brand_extraction_pipeline / query_generation
    "gemini-2.5-flash":              {"input": 0.30,  "output": 2.50},  # step1 + step2/4 (new)
    "gpt-5.4-mini":                  {"input": 0.75,  "output": 4.50},  # step2/4 (old) / query stage2
    "gpt-5.4-nano":                  {"input": 0.20,  "output": 1.25},  # query stage1
    "gemini-3.1-flash-lite-preview": {"input": 0.25,  "output": 1.50},  # step1 (old, kept for history)
}

# Persistent log (JSONL, append-only, for cross-step reads)
_LOG_FILE = Path(__file__).parent / ".cost_log.jsonl"


class _CostTracker:
    """In-process cost accumulator (global singleton)."""

    def __init__(self) -> None:
        self._calls: List[Dict] = []

    # ── Public interface ──────────────────────────────────────────────────────────────

    def log_call(
        self,
        step: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        label: str = "",
    ) -> float:
        """
        Record one LLM call, print its cost, and return the cost (USD).

        step:   e.g. "step1" / "step4b" / "query_gen_stage1"
        label:  optional description, e.g. entity name or chunk index
        """
        price = MODEL_PRICES.get(model, {"input": 0.0, "output": 0.0})
        cost = (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
        self._calls.append({
            "step": step,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost, 6),
            "label": label,
        })
        suffix = f"  [{label}]" if label else ""
        print(
            f"    💰 {step}{suffix} | {model}: "
            f"{input_tokens:,}↑ {output_tokens:,}↓ tokens → ${cost:.4f}"
        )
        return cost

    def _step_stats(self, step: str) -> Optional[Dict]:
        """Compute summary stats for a step; returns None if no records."""
        calls = [r for r in self._calls if r["step"] == step]
        if not calls:
            return None
        return {
            "n_calls":      len(calls),
            "input_tokens": sum(r["input_tokens"] for r in calls),
            "output_tokens": sum(r["output_tokens"] for r in calls),
            "cost_usd":     round(sum(r["cost_usd"] for r in calls), 6),
        }

    def print_step_total(self, step: str) -> None:
        """Print cumulative cost for the given step in the current process."""
        s = self._step_stats(step)
        if s is None:
            return
        print(
            f"\n  💵 {step} total cost: {s['n_calls']} calls | "
            f"{s['input_tokens']:,}↑ {s['output_tokens']:,}↓ tokens | ${s['cost_usd']:.4f}"
        )

    def save_step_summary(self, step: str) -> None:
        """Append the cumulative summary for the given step to the persistent JSONL log."""
        s = self._step_stats(step)
        if s is None:
            return
        summary = {"timestamp": time.time(), "step": step, **s}
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    def print_cumulative(self, steps: List[str], title: str = "Steps 1–6 cumulative cost") -> None:
        """
        Read costs for the given steps from the persistent log and print a summary.
        If a step appears multiple times in the log, the latest entry is used.
        """
        if not _LOG_FILE.exists():
            print(f"  ⚠️ No cost log found: {_LOG_FILE}")
            return

        latest: Dict[str, Dict] = {}
        with open(_LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("step") in steps:
                        latest[rec["step"]] = rec
                except json.JSONDecodeError:
                    pass

        print(f"\n{'='*62}")
        print(f"  {title}")
        print(f"{'='*62}")
        total_cost = total_in = total_out = 0
        for step in steps:
            rec = latest.get(step)
            if rec:
                print(
                    f"  {step:<18} {rec['n_calls']:4d} calls | "
                    f"{rec['input_tokens']:>9,}↑ {rec['output_tokens']:>9,}↓ | "
                    f"${rec['cost_usd']:.4f}"
                )
                total_cost += rec["cost_usd"]
                total_in   += rec["input_tokens"]
                total_out  += rec["output_tokens"]
            else:
                print(f"  {step:<18} (not recorded, skip)")
        print(f"{'─'*62}")
        print(
            f"  {'total':<18} {total_in:>9,}↑ {total_out:>9,}↓ | "
            f"${total_cost:.4f}"
        )
        print(f"{'='*62}\n")


# Global singleton
cost_tracker = _CostTracker()
