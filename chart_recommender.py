"""
Chart Recommender — Suggests the best chart type for each column or column pair.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any


class ChartRecommender:
    """Recommends visualizations based on data types and statistics."""

    def __init__(self, df: pd.DataFrame, schema: Dict[str, Any]):
        self.df = df
        self.schema = schema

    def recommend_all(self) -> Dict[str, Any]:
        """Generate chart recommendations for all columns and interesting pairs."""
        return {
            "univariate": self._univariate_recommendations(),
            "bivariate": self._bivariate_recommendations(),
            "multivariate": self._multivariate_recommendations(),
        }

    def _univariate_recommendations(self) -> List[Dict[str, Any]]:
        recommendations = []
        for col, info in self.schema["columns"].items():
            sem_type = info["semantic_type"]
            if sem_type in ("integer", "float"):
                unique = info["unique_count"]
                if unique <= 15:
                    recommendations.append({"column": col, "chart_type": "bar", "reason": f"Numeric column with {unique} unique values"})
                else:
                    recommendations.append({"column": col, "chart_type": "histogram", "reason": f"Numeric column with {unique} unique values"})
                    skew = info.get("statistics", {}).get("skewness")
                    if skew is not None and abs(skew) > 1:
                        recommendations.append({"column": col, "chart_type": "box", "reason": f"Skewness={skew} — box plot reveals outliers"})
            elif sem_type in ("categorical", "string"):
                unique = info["unique_count"]
                if unique <= 10:
                    recommendations.append({"column": col, "chart_type": "pie", "reason": f"Categorical with {unique} categories"})
                    recommendations.append({"column": col, "chart_type": "bar", "reason": "Bar chart for frequency comparison"})
                elif unique <= 30:
                    recommendations.append({"column": col, "chart_type": "bar", "reason": f"Categorical with {unique} categories"})
                else:
                    recommendations.append({"column": col, "chart_type": "treemap", "reason": f"High cardinality ({unique} categories)"})
            elif sem_type == "datetime":
                recommendations.append({"column": col, "chart_type": "line", "reason": "Datetime column — temporal trends"})
            elif sem_type == "boolean":
                recommendations.append({"column": col, "chart_type": "pie", "reason": "Boolean column — proportions"})
        return recommendations

    def _bivariate_recommendations(self) -> List[Dict[str, Any]]:
        recommendations = []
        columns_info = self.schema["columns"]
        numeric_cols = [c for c, i in columns_info.items() if i["semantic_type"] in ("integer", "float")]
        categorical_cols = [c for c, i in columns_info.items() if i["semantic_type"] in ("categorical", "string")]
        datetime_cols = [c for c, i in columns_info.items() if i["semantic_type"] == "datetime"]

        for i, c1 in enumerate(numeric_cols):
            for c2 in numeric_cols[i + 1:]:
                recommendations.append({"columns": [c1, c2], "chart_type": "scatter", "reason": f"Scatter: {c1} vs {c2}"})

        for cat in categorical_cols[:5]:
            if columns_info[cat]["unique_count"] <= 15:
                for num in numeric_cols[:5]:
                    recommendations.append({"columns": [cat, num], "chart_type": "box", "reason": f"Box: {num} by {cat}"})

        for dt in datetime_cols:
            for num in numeric_cols[:5]:
                recommendations.append({"columns": [dt, num], "chart_type": "line", "reason": f"Line: {num} over {dt}"})

        return recommendations[:20]

    def _multivariate_recommendations(self) -> List[Dict[str, Any]]:
        recommendations = []
        columns_info = self.schema["columns"]
        numeric_cols = [c for c, i in columns_info.items() if i["semantic_type"] in ("integer", "float")]
        categorical_cols = [c for c, i in columns_info.items() if i["semantic_type"] in ("categorical", "string") and i["unique_count"] <= 10]

        if len(numeric_cols) >= 3:
            recommendations.append({"columns": numeric_cols[:15], "chart_type": "heatmap", "reason": "Correlation heatmap"})
        if 3 <= len(numeric_cols) <= 8:
            recommendations.append({"columns": numeric_cols, "chart_type": "scatter_matrix", "reason": "Scatter matrix"})
        if categorical_cols and len(numeric_cols) >= 2:
            recommendations.append({"columns": [categorical_cols[0]] + numeric_cols[:3], "chart_type": "grouped_bar", "reason": f"Grouped bar by {categorical_cols[0]}"})

        return recommendations
