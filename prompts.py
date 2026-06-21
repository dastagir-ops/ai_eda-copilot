"""
Prompt Templates — All LLM prompt templates used by the EDA agents.
"""

SCHEMA_SUMMARY_PROMPT = """You are an expert data analyst. Analyze the following dataset schema and provide a concise summary.

Dataset Schema:
{schema_json}

Provide:
1. A one-paragraph summary of the dataset structure
2. Key observations about each column (unusual patterns, potential issues)
3. Suggested analysis paths (what would you investigate next?)

Respond in structured JSON format:
{{
    "dataset_summary": "...",
    "column_observations": [{{"column": "...", "observation": "..."}}],
    "suggested_analyses": ["..."]
}}
"""

STATS_INSIGHT_PROMPT = """You are a senior data scientist. Analyze the following statistical results and generate human-readable insights.

Statistical Analysis Results:
{stats_json}

For each significant finding, provide:
1. What the statistic means in plain English
2. Why it matters for business decisions
3. Any recommended actions

Focus on non-normal distributions, high correlations, outliers, and missing value patterns.

Respond in structured JSON format:
{{
    "insights": [
        {{
            "finding": "...",
            "explanation": "...",
            "business_impact": "...",
            "recommendation": "..."
        }}
    ],
    "data_quality_summary": "...",
    "modeling_recommendations": ["..."]
}}
"""

QUALITY_REPORT_PROMPT = """You are a data quality expert. Review the following data quality report and generate a business-readable assessment.

Quality Report:
{quality_json}

Provide:
1. An executive summary (2-3 sentences)
2. Critical issues that need immediate attention
3. A prioritized action plan

Respond in structured JSON format:
{{
    "executive_summary": "...",
    "critical_issues": [{{"issue": "...", "severity": "high|medium|low", "action": "..."}}],
    "action_plan": [{{"priority": 1, "action": "...", "effort": "low|medium|high"}}],
    "overall_assessment": "poor|fair|good|excellent"
}}
"""

NARRATIVE_GENERATION_PROMPT = """You are a data storytelling expert. Generate a compelling, business-readable narrative from the EDA findings below.

Schema Summary:
{schema_summary}

Statistical Insights:
{stats_insights}

Quality Report:
{quality_report}

Chart Recommendations:
{chart_recommendations}

Generate a complete EDA narrative that:
1. Opens with a dataset overview
2. Discusses key statistical findings with plain-English explanations
3. Highlights data quality issues and their business impact
4. Recommends specific visualizations
5. Concludes with next steps

Write in markdown format with proper headings, bullet points, and emphasis.

Respond in structured JSON format:
{{
    "title": "...",
    "narrative_markdown": "...",
    "key_takeaways": ["..."],
    "next_steps": ["..."]
}}
"""

FOLLOW_UP_PROMPT = """You are an EDA copilot assistant. The user has asked a follow-up question about their dataset.

Previous Analysis Context:
{context}

Dataset Schema:
{schema_json}

User Question: {question}

Provide a helpful, data-driven answer. If you recommend a specific analysis or visualization, describe it precisely.

Respond in structured JSON format:
{{
    "answer": "...",
    "recommended_actions": ["..."],
    "suggested_visualizations": [{{"chart_type": "...", "columns": ["..."], "reason": "..."}}]
}}
"""
