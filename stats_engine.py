"""
Statistical Analysis Engine — Runs deep statistical tests on the dataset.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Optional


class StatsEngine:
    """Performs statistical analysis: correlations, distributions, hypothesis tests."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def run_full_analysis(self) -> Dict[str, Any]:
        """Execute all statistical analyses and return structured JSON."""
        results = {
            "correlation_matrix": self._compute_correlations(),
            "high_correlations": self._find_high_correlations(),
            "distribution_tests": self._distribution_tests(),
            "outlier_detection": self._detect_outliers(),
        }
        return results

    def _compute_correlations(self) -> Dict[str, Any]:
        """Compute Pearson, Spearman, and Kendall correlation matrices for numeric cols."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.empty:
            return {"pearson": {}, "spearman": {}, "kendall": {}}

        pearson = numeric_df.corr(method="pearson").round(4).to_dict()
        spearman = numeric_df.corr(method="spearman").round(4).to_dict()
        kendall = numeric_df.corr(method="kendall").round(4).to_dict()

        return {
            "pearson": pearson,
            "spearman": spearman,
            "kendall": kendall,
        }

    def _find_high_correlations(self, threshold: float = 0.7) -> List[Dict[str, Any]]:
        """Find pairs of columns with correlation above threshold."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return []

        corr_matrix = numeric_df.corr(method="pearson")
        high_corr_pairs = []

        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr_matrix.iloc[i, j]
                if abs(val) >= threshold:
                    high_corr_pairs.append({
                        "column_1": cols[i],
                        "column_2": cols[j],
                        "correlation": round(float(val), 4),
                        "strength": "strong positive" if val > 0 else "strong negative",
                    })

        return high_corr_pairs

    def _distribution_tests(self) -> Dict[str, Any]:
        """Shapiro-Wilk normality test for numeric columns (sampled if large)."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        results = {}

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if len(series) < 3:
                results[col] = {"test": "shapiro", "insufficient_data": True}
                continue

            sample = series.sample(min(len(series), 5000), random_state=42)
            stat, p_value = stats.shapiro(sample)
            results[col] = {
                "test": "shapiro-wilk",
                "statistic": round(float(stat), 6),
                "p_value": round(float(p_value), 6),
                "is_normal": p_value > 0.05,
                "interpretation": "normally distributed" if p_value > 0.05 else "not normally distributed",
            }

        return results

    def _detect_outliers(self, method: str = "iqr") -> Dict[str, Any]:
        """Detect outliers using IQR method for numeric columns."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        results = {}

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if len(series) == 0:
                continue

            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outlier_mask = (series < lower_bound) | (series > upper_bound)
            outlier_count = int(outlier_mask.sum())

            results[col] = {
                "method": "iqr",
                "q1": round(float(Q1), 4),
                "q3": round(float(Q3), 4),
                "iqr": round(float(IQR), 4),
                "lower_bound": round(float(lower_bound), 4),
                "upper_bound": round(float(upper_bound), 4),
                "outlier_count": outlier_count,
                "outlier_percentage": round(outlier_count / len(series) * 100, 2),
            }

        return results
