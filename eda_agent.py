"""
EDA Agent — LangChain agentic workflow that orchestrates the full EDA pipeline.
"""

import json
import os
import sys
from typing import Dict, Any, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# Handle imports for both direct run and module import
try:
    from core.schema_detector import SchemaDetector
    from core.stats_engine import StatsEngine
    from core.quality_checker import QualityChecker
    from core.chart_recommender import ChartRecommender
    from core.profiler import Profiler
    from agents.prompts import (
        SCHEMA_SUMMARY_PROMPT,
        STATS_INSIGHT_PROMPT,
        QUALITY_REPORT_PROMPT,
        NARRATIVE_GENERATION_PROMPT,
        FOLLOW_UP_PROMPT,
    )
except ImportError:
    # When running from project root
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core.schema_detector import SchemaDetector
    from core.stats_engine import StatsEngine
    from core.quality_checker import QualityChecker
    from core.chart_recommender import ChartRecommender
    from core.profiler import Profiler
    from agents.prompts import (
        SCHEMA_SUMMARY_PROMPT,
        STATS_INSIGHT_PROMPT,
        QUALITY_REPORT_PROMPT,
        NARRATIVE_GENERATION_PROMPT,
        FOLLOW_UP_PROMPT,
    )

load_dotenv()


class EDAAgent:
    """Orchestrates the full EDA pipeline using LangChain + GPT-4o."""

    def __init__(self, df, model: str = "gpt-4o", temperature: float = 0.1):
        self.df = df
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        self.results: Dict[str, Any] = {
            "schema": None,
            "schema_summary": None,
            "stats": None,
            "stats_insights": None,
            "quality": None,
            "quality_assessment": None,
            "chart_recommendations": None,
            "narrative": None,
        }

    def run_full_pipeline(self) -> Dict[str, Any]:
        print("Step 1/6: Detecting schema...")
        self._step_schema_detection()
        print("Step 2/6: Running statistical analysis...")
        self._step_statistical_analysis()
        print("Step 3/6: Checking data quality...")
        self._step_quality_checks()
        print("Step 4/6: Recommending charts...")
        self._step_chart_recommendations()
        print("Step 5/6: Generating LLM insights...")
        self._step_llm_insights()
        print("Step 6/6: Generating narrative...")
        self._step_narrative_generation()
        print("EDA pipeline complete!")
        return self.results

    def _step_schema_detection(self):
        detector = SchemaDetector(self.df)
        self.results["schema"] = detector.detect()

    def _step_statistical_analysis(self):
        engine = StatsEngine(self.df)
        self.results["stats"] = engine.run_full_analysis()

    def _step_quality_checks(self):
        checker = QualityChecker(self.df)
        self.results["quality"] = checker.run_all_checks()

    def _step_chart_recommendations(self):
        recommender = ChartRecommender(self.df, self.results["schema"])
        self.results["chart_recommendations"] = recommender.recommend_all()

    def _step_llm_insights(self):
        schema_json = json.dumps(self.results["schema"], indent=2, default=str)
        stats_json = json.dumps(self.results["stats"], indent=2, default=str)
        quality_json = json.dumps(self.results["quality"], indent=2, default=str)

        prompt = SCHEMA_SUMMARY_PROMPT.format(schema_json=schema_json)
        response = self.llm.invoke([HumanMessage(content=prompt)])
        self.results["schema_summary"] = self._parse_json_response(response.content)

        prompt = STATS_INSIGHT_PROMPT.format(stats_json=stats_json)
        response = self.llm.invoke([HumanMessage(content=prompt)])
        self.results["stats_insights"] = self._parse_json_response(response.content)

        prompt = QUALITY_REPORT_PROMPT.format(quality_json=quality_json)
        response = self.llm.invoke([HumanMessage(content=prompt)])
        self.results["quality_assessment"] = self._parse_json_response(response.content)

    def _step_narrative_generation(self):
        prompt = NARRATIVE_GENERATION_PROMPT.format(
            schema_summary=json.dumps(self.results.get("schema_summary", {}), indent=2, default=str),
            stats_insights=json.dumps(self.results.get("stats_insights", {}), indent=2, default=str),
            quality_report=json.dumps(self.results.get("quality_assessment", {}), indent=2, default=str),
            chart_recommendations=json.dumps(self.results.get("chart_recommendations", {}), indent=2, default=str),
        )
        response = self.llm.invoke([HumanMessage(content=prompt)])
        self.results["narrative"] = self._parse_json_response(response.content)

    def ask_followup(self, question: str) -> Dict[str, Any]:
        context = json.dumps({
            "schema_summary": self.results.get("schema_summary"),
            "stats_insights": self.results.get("stats_insights"),
            "quality_assessment": self.results.get("quality_assessment"),
        }, indent=2, default=str)

        prompt = FOLLOW_UP_PROMPT.format(
            context=context,
            schema_json=json.dumps(self.results.get("schema", {}), indent=2, default=str),
            question=question,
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
