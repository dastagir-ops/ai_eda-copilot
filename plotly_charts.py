"""
Plotly Charts — Generates actual Plotly chart objects from recommendations.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any, Optional


class PlotlyChartGenerator:
    """Generates Plotly chart objects based on chart recommendations."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def generate_chart(self, spec: Dict[str, Any]) -> go.Figure:
        chart_type = spec["chart_type"]
        columns = spec.get("columns", [])

        generators = {
            "histogram": self._histogram,
            "bar": self._bar,
            "scatter": self._scatter,
            "box": self._box,
            "pie": self._pie,
            "line": self._line,
            "heatmap": self._heatmap,
            "scatter_matrix": self._scatter_matrix,
        }

        generator = generators.get(chart_type)
        if generator is None:
            fig = go.Figure()
            fig.add_annotation(text=f"Chart type \'{chart_type}\' not supported yet", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
            return fig
        return generator(columns)

    def _histogram(self, columns: List[str]) -> go.Figure:
        col = columns[0]
        fig = px.histogram(self.df, x=col, nbins=30, title=f"Distribution of {col}", color_discrete_sequence=["#636EFA"])
        fig.update_layout(bargap=0.05)
        return fig

    def _bar(self, columns: List[str]) -> go.Figure:
        col = columns[0]
        counts = self.df[col].value_counts().head(20).reset_index()
        counts.columns = [col, "count"]
        fig = px.bar(counts, x=col, y="count", title=f"Value Counts - {col}", color_discrete_sequence=["#636EFA"])
        return fig

    def _pie(self, columns: List[str]) -> go.Figure:
        col = columns[0]
        counts = self.df[col].value_counts().head(10).reset_index()
        counts.columns = [col, "count"]
        fig = px.pie(counts, names=col, values="count", title=f"Proportions - {col}")
        return fig

    def _scatter(self, columns: List[str]) -> go.Figure:
        c1, c2 = columns[0], columns[1]
        fig = px.scatter(self.df, x=c1, y=c2, title=f"{c1} vs {c2}", opacity=0.6, trendline="ols", color_discrete_sequence=["#636EFA"])
        return fig

    def _box(self, columns: List[str]) -> go.Figure:
        if len(columns) == 1:
            col = columns[0]
            fig = px.box(self.df, y=col, title=f"Box Plot - {col}")
        else:
            cat, num = columns[0], columns[1]
            fig = px.box(self.df, x=cat, y=num, title=f"{num} by {cat}")
        return fig

    def _line(self, columns: List[str]) -> go.Figure:
        if len(columns) == 2:
            x_col, y_col = columns[0], columns[1]
            fig = px.line(self.df.sort_values(x_col), x=x_col, y=y_col, title=f"{y_col} over {x_col}")
        else:
            col = columns[0]
            fig = px.line(self.df, y=col, title=f"Line Chart - {col}")
        return fig

    def _heatmap(self, columns: List[str]) -> go.Figure:
        numeric_df = self.df[columns].select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale="RdBu", zmin=-1, zmax=1, text=corr.values.round(2), texttemplate="%{text}"))
        fig.update_layout(title="Correlation Heatmap")
        return fig

    def _scatter_matrix(self, columns: List[str]) -> go.Figure:
        fig = px.scatter_matrix(self.df, dimensions=columns, title="Scatter Matrix", height=800)
        fig.update_traces(diagonal_visible=False, showupperhalf=False)
        return fig
