"""
Insight Agent — Deep-dive analysis on specific columns or patterns.
"""

import json
import sys
import os
from typing import Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

INSIGHT_COLUMN_PROMPT = """You are a data insight specialist. Perform a deep-dive analysis on the following column.

Column: {column_name}
Column Info: {column_info}
Sample Data: {sample_data}

Provide:
1. Distribution characteristics and what they mean
2. Potential data issues specific to this column
3. Business interpretations of the distribution
4. Recommended transformations or treatments
5. Suggested visualizations with reasoning

Respond in structured JSON format:
{{
    "analysis": "...",
    "distribution_characteristics": "...",
    "potential_issues": ["..."],
    "business_interpretation": "...",
    "recommended_transformations": ["..."],
    "suggested_visualizations": [{{"chart_type": "...", "reason": "..."}}]
}}
"""

class InsightAgent:
    """Deep-dive analysis agent for specific columns."""

    def __init__(self, df, schema: Dict[str, Any], model: str = "gpt-4o"):
        self.df = df
        self.schema = schema
        self.llm = ChatOpenAI(model=model, temperature=0.1)

    def analyze_column(self, column_name: str) -> Dict[str, Any]:
        col_info = self.schema["columns"].get(column_name)
        if not col_info:
            return {"error": f"Column \'{column_name}\' not found in schema"}

        sample = self.df[column_name].dropna().head(20).tolist()
        sample_str = json.dumps(sample, default=str)

        prompt = INSIGHT_COLUMN_PROMPT.format(
            column_name=column_name,
            column_info=json.dumps(col_info, indent=2, default=str),
            sample_data=sample_str,
        )
        response = self.llm.invoke([HumanMessage(content=prompt)])
        return self._parse_json_response(response.content)

    @staticmethod
    def _parse_json_response(text: str) -> Dict[str, Any]:
        try:
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            return json.loads(text.strip())
        except (json.JSONDecodeError, IndexError):
            return {"raw_response": text}
