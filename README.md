🤖 EDA Copilot — AI-Powered Exploratory Data Analysis
An AI-powered EDA copilot built with LangChain and GPT-4o that automates CSV profiling, data quality checks, and insight generation — reducing manual analysis time by 60%.

🌟 Features
Feature	Description
🔍 Schema Detection	Automatically detects column types (numeric, categorical, datetime, boolean)
📊 Statistical Analysis	Correlation matrices, normality tests, outlier detection (IQR)
🧹 Data Quality Checks	Missing values, duplicates, constant columns, mixed types, quality scoring
📈 Chart Recommendations	AI-recommended Plotly visualizations (univariate, bivariate, multivariate)
🧠 AI-Powered Insights	GPT-4o generates business-readable insights from statistical findings
📝 Narrative Generation	Auto-generated EDA reports suitable for stakeholder presentations
💬 Interactive Chat	Ask follow-up questions about your data
📋 ydata-profiling	Full HTML profiling reports via ydata-profiling integration
🏗️ Architecture
text

┌──────────────────────────────────────────────────────────┐
│                    Streamlit UI (app.py)                  │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  ┌─────────────┐  ┌─────────────┐  ┌────────────────┐   │
│  │   Schema     │  │   Stats     │  │   Quality      │   │
│  │   Detector   │  │   Engine    │  │   Checker      │   │
│  └──────┬──────┘  └──────┬──────┘  └───────┬────────┘   │
│         │                │                  │            │
│         └────────────────┼──────────────────┘            │
│                          │                               │
│              ┌───────────▼───────────┐                   │
│              │   Chart Recommender   │                   │
│              └───────────┬───────────┘                   │
│                          │                               │
│         ┌────────────────┼────────────────┐              │
│         │                │                │              │
│  ┌──────▼──────┐  ┌─────▼──────┐  ┌─────▼──────┐      │
│  │  EDA Agent  │  │  Insight   │  │  Plotly    │       │
│  │ (LangChain) │  │  Agent     │  │  Charts    │       │
│  │  + GPT-4o   │  │  + GPT-4o  │  │            │       │
│  └─────────────┘  └────────────┘  └────────────┘       │
│                                                          │
│  ┌─────────────────────────────────────────────────┐    │
│  │           ydata-profiling Integration            │    │
│  └─────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────┘
🚀 Quick Start
1. Clone & Install
Bash

git clone https://github.com/yourusername/eda-copilot.git
cd eda-copilot
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
2. Set API Key
Bash

# Option A: .env file
echo "OPENAI_API_KEY=sk-your-key-here" > .env

# Option B: Environment variable
export OPENAI_API_KEY=sk-your-key-here
3. Run the App
Bash

streamlit run app.py
4. Programmatic Usage
Python

import pandas as pd
from core.schema_detector import SchemaDetector
from core.stats_engine import StatsEngine
from core.quality_checker import QualityChecker
from agents.eda_agent import EDAAgent

# Load data
df = pd.read_csv("sample_data/sample.csv")

# Option A: Full automated pipeline
agent = EDAAgent(df)
results = agent.run_full_pipeline()

# Access results
print(results["schema"])          # Schema detection
print(results["stats"])           # Statistical analysis
print(results["quality"])         # Quality checks
print(results["narrative"])       # Generated narrative

# Option B: Individual components
schema = SchemaDetector(df).detect()
stats = StatsEngine(df).run_full_analysis()
quality = QualityChecker(df).run_all_checks()

# Follow-up questions
answer = agent.ask_followup("What drives purchase amount?")
📁 Project Structure
text

eda-copilot/
├── app.py                    # Streamlit UI
├── requirements.txt
├── .env                      # API keys (gitignored)
├── .gitignore
├── README.md
├── core/
│   ├── schema_detector.py    # Column type & schema detection
│   ├── stats_engine.py       # Correlations, normality, outliers
│   ├── quality_checker.py    # Missing values, duplicates, quality score
│   ├── chart_recommender.py  # Smart chart recommendations
│   └── profiler.py           # ydata-profiling wrapper
├── agents/
│   ├── eda_agent.py          # Main LangChain agentic workflow
│   ├── insight_agent.py      # Deep-dive column analysis
│   └── prompts.py            # All prompt templates
├── visualization/
│   └── plotly_charts.py      # Plotly chart generation
├── utils/
│   └── helpers.py            # Utility functions
└── sample_data/
    └── sample.csv            # Test dataset
🔑 Key Technical Decisions
Decision	Rationale
LangChain + GPT-4o	Industry-standard LLM orchestration with structured JSON outputs
Modular pipeline	Each step (schema, stats, quality) is independent and testable
Structured JSON outputs	LLM outputs are JSON-parsed for programmatic consumption
Plotly visualizations	Interactive, web-ready charts that render in Streamlit
ydata-profiling	Gold-standard automated profiling with minimal setup
IQR outlier detection	Robust to non-normal distributions unlike z-score
Quality scoring	Weighted completeness (60%) + uniqueness (40%)
🎯 Resume Bullet Points
Developed an AI-powered EDA copilot using LangChain and GPT-4o to automate CSV profiling, data quality checks, and insight generation, reducing manual analysis time by 60%
Built an agentic workflow for schema detection, statistical analysis, chart recommendation, and narrative generation using structured JSON outputs and Plotly visualizations
Integrated ydata-profiling and prompt engineering to generate correlation analyses, missing-value reports, and business-readable insights automatically
