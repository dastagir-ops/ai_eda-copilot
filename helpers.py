"""
Helpers — Utility functions for the EDA Copilot.
"""

import json
import pandas as pd
from typing import Any, Dict


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


def load_csv(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].str.strip()
    return df


def truncate_for_llm(data: Dict, max_chars: int = 15000) -> str:
    text = json.dumps(data, default=str)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... [truncated]"
    return text


def format_narrative_as_markdown(narrative: Dict[str, Any]) -> str:
    if "raw_response" in narrative:
        return narrative["raw_response"]

    title = narrative.get("title", "EDA Report")
    md = narrative.get("narrative_markdown", "")
    takeaways = narrative.get("key_takeaways", [])
    next_steps = narrative.get("next_steps", [])

    output = f"# {title}\n\n{md}\n\n"

    if takeaways:
        output += "## Key Takeaways\n"
        for t in takeaways:
            output += f"- {t}\n"
        output += "\n"

    if next_steps:
        output += "## Next Steps\n"
        for s in next_steps:
            output += f"- {s}\n"

    return output
