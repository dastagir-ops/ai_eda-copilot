import streamlit as st
import pandas as pd
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.schema_detector import SchemaDetector
from core.stats_engine import StatsEngine
from core.quality_checker import QualityChecker
from core.chart_recommender import ChartRecommender
from core.profiler import Profiler
from visualization.plotly_charts import PlotlyChartGenerator
from agents.eda_agent import EDAAgent
from agents.insight_agent import InsightAgent
from utils.helpers import format_narrative_as_markdown

st.set_page_config(page_title="EDA Copilot", page_icon="🤖", layout="wide")
st.markdown("<style>.metric-card{background:linear-gradient(135deg,#667eea,#764ba2);padding:1.5rem;border-radius:1rem;color:white}.quality-score{font-size:3rem;font-weight:800}.insight-card{border-left:4px solid #1f77b4;padding:1rem;background:#f8f9fa;border-radius:0.5rem;margin:0.5rem 0}</style>", unsafe_allow_html=True)
if "df" not in st.session_state: st.session_state.df = None
if "results" not in st.session_state: st.session_state.results = None
if "pipeline_run" not in st.session_state: st.session_state.pipeline_run = False
with st.sidebar:
    st.markdown("## 🤖 EDA Copilot")
    st.markdown("*AI-Powered Data Analysis*")
    st.divider()
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if st.button("Use Sample Dataset (Titanic)"):
        try:
            st.session_state.df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")
            st.session_state.pipeline_run = False
            st.success("Loaded!")
        except Exception as e: st.error(str(e))
    st.divider()
    api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY",""))
    if api_key: os.environ["OPENAI_API_KEY"] = api_key
    st.divider()
    run_full = st.button("🚀 Run Full EDA Pipeline", use_container_width=True)
    model_choice = st.selectbox("LLM Model", ["gpt-4o","gpt-4o-mini","gpt-3.5-turbo"])
if uploaded_file is not None:
    try:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.session_state.pipeline_run = False
    except Exception as e: st.error(str(e))
if st.session_state.df is not None:
    df = st.session_state.df
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("Rows", f"{len(df):,}")
    with c2: st.metric("Columns", f"{len(df.columns)}")
    with c3: st.metric("Missing %", f"{df.isna().mean().mean()*100:.1f}%")
    with c4: st.metric("Duplicates %", f"{df.duplicated().mean()*100:.1f}%")
    st.divider()
    tabs = st.tabs(["Data Preview","Schema","Statistics","Quality","Charts","AI Insights","Narrative","Chat"])
    tp,ts,tt,tq,tc,ti,tn,tch = tabs
    with tp:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(50), use_container_width=True)
    if run_full:
        with st.spinner("Running EDA pipeline..."):
            try:
                agent = EDAAgent(df, model=model_choice)
                results = agent.run_full_pipeline()
                st.session_state.results = results
                st.success("✅ Pipeline complete!")
            except Exception as e:
                st.error(f"Error: {e}")
                st.info("Make sure your API key is set.")
    results = st.session_state.results
    if results:
        schema = results.get("schema",{})
        stats = results.get("stats",{})
        quality = results.get("quality",{})
        with ts:
            st.subheader("Detected Schema")
            if schema:
                c1,c2 = st.columns(2)
                with c1: st.metric("Rows", schema.get("row_count","N/A"))
                with c2: st.metric("Columns", schema.get("column_count","N/A"))
                for cn, ci in schema.get("columns",{}).items():
                    sem = ci.get("semantic_type","unknown")
                    with st.expander(cn + " (" + sem + ")"): st.json(ci)
                if results.get("schema_summary"):
                    st.subheader("AI Schema Summary")
                    s = results["schema_summary"]
                    if isinstance(s,dict):
                        if "dataset_summary" in s: st.markdown(s["dataset_summary"])
                        if "column_observations" in s:
                            for o in s["column_observations"]: st.markdown("- **"+o.get("column","")+ "**: " +o.get("observation",""))
        with tt:
            st.subheader("Statistical Analysis")
            if stats.get("high_correlations"):
                for p in stats["high_correlations"]:
                    c = "🔴" if p["strength"]=="strong positive" else "🔵"
                    st.markdown(c+" **"+p["column_1"]+"** <-> **"+p["column_2"]+"** r="+str(p["correlation"]))
            else: st.info("No high correlations found")
            if stats.get("distribution_tests"):
                for col,t in stats["distribution_tests"].items():
                    if t.get("insufficient_data"): continue
                    ic = "✅" if t.get("is_normal") else "❌"
                    st.markdown(ic+" **"+col+"** p="+str(t.get("p_value",""))+" -> "+t.get("interpretation",""))
            if stats.get("outlier_detection"):
                for col,info in stats["outlier_detection"].items():
                    if info["outlier_count"]>0: st.markdown("⚠️ **"+col+"**: "+str(info["outlier_count"])+" outliers")
            if results.get("stats_insights"):
                st.subheader("AI Insights")
                ins = results["stats_insights"]
                if isinstance(ins,dict) and "insights" in ins:
                    for i in ins["insights"]: st.markdown("**"+i.get("finding","")+"** — "+i.get("recommendation","")); st.divider()
        with tq:
            st.subheader("Data Quality")
            if quality:
                si = quality.get("overall_score",{})
                grade = si.get("grade","N/A")
                score = si.get("score",0)
                gc = {"A":"🟢","B":"🟡","C":"🟠","D":"🔴","F":"⚫"}
                st.markdown("# "+gc.get(grade,"⚪")+" "+grade+" — Score: "+str(score)+"/100")
                missing = quality.get("missing_values",{})
                if missing.get("columns_with_missing"):
                    st.subheader("Missing Values")
                    sv = {"low":"🟡","medium":"🟠","high":"🔴","critical":"⚫"}
                    for col,info in missing["columns_with_missing"].items(): st.markdown(sv.get(info["severity"],"⚪")+" **"+col+"**: "+str(info["missing_percentage"])+"% — "+info["recommendation"])
                if results.get("quality_assessment"):
                    qa = results["quality_assessment"]
                    if isinstance(qa,dict) and "executive_summary" in qa: st.info(qa["executive_summary"])
        with tc:
            st.subheader("Charts")
            cr = results.get("chart_recommendations",{})
            cg = PlotlyChartGenerator(df)
            if cr.get("univariate"):
                cols = st.columns(2)
                for i,r in enumerate(cr["univariate"][:8]):
                    with cols[i%2]:
                        try: st.plotly_chart(cg.generate_chart(r), use_container_width=True)
                        except: pass
            if cr.get("bivariate"):
                bo = cr["bivariate"]
                si = st.selectbox("Pick", range(len(bo)), format_func=lambda i: bo[i]["chart_type"])
                try: st.plotly_chart(cg.generate_chart(bo[si]), use_container_width=True)
                except: pass
            if cr.get("multivariate"):
                for r in cr["multivariate"][:3]:
                    try: st.plotly_chart(cg.generate_chart(r), use_container_width=True)
                    except: pass
        with ti:
            st.subheader("Deep Column Analysis")
            col_pick = st.selectbox("Column", df.columns.tolist())
            if st.button("Analyze"):
                with st.spinner("Analyzing..."):
                    try:
                        ia = InsightAgent(df, schema, model=model_choice)
                        a = ia.analyze_column(col_pick)
                        if isinstance(a,dict):
                            for k,v in a.items():
                                if k!="raw_response": st.markdown("**"+k.replace("_"," ").title()+":** "+str(v))
                    except Exception as e: st.error(str(e))
        with tn:
            nar = results.get("narrative")
            if nar: st.markdown(format_narrative_as_markdown(nar))
            else: st.info("Run pipeline first.")
        with tch:
            st.subheader("Chat")
            if "chat_history" not in st.session_state: st.session_state.chat_history=[]
            for m in st.session_state.chat_history:
                with st.chat_message(m["role"]): st.markdown(m["content"])
            if prompt := st.chat_input("Ask..."):
                st.session_state.chat_history.append({"role":"user","content":prompt})
                with st.chat_message("user"): st.markdown(prompt)
                with st.chat_message("assistant"):
                    try:
                        ag = EDAAgent(df, model=model_choice)
                        ag.results = results
                        resp = ag.ask_followup(prompt)
                        ans = resp.get("answer",str(resp)) if isinstance(resp,dict) else str(resp)
                        st.markdown(ans)
                        st.session_state.chat_history.append({"role":"assistant","content":ans})
                    except Exception as e: st.error(str(e))
else:
    st.markdown("# 🤖 EDA Copilot\nUpload a CSV or use the sample dataset.")