"""
Profiler — Wraps ydata-profiling for comprehensive automated profiling.
"""

import pandas as pd
import json
import os
from typing import Dict, Any, Optional


class Profiler:
    """Generates ydata-profiling reports and extracts key findings as JSON."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def generate_report(self, output_path: str = "profiling_report.html", minimal: bool = True) -> str:
        from ydata_profiling import ProfileReport
        profile = ProfileReport(self.df, minimal=minimal, title="EDA Copilot - Profiling Report", explorative=True)
        profile.to_file(output_path)
        return output_path

    def extract_findings(self) -> Dict[str, Any]:
        findings = {
            "dataset_stats": {
                "n_rows": len(self.df),
                "n_columns": len(self.df.columns),
                "n_duplicates": int(self.df.duplicated().sum()),
                "memory_mb": round(self.df.memory_usage(deep=True).sum() / 1e6, 2),
            },
            "variable_types": {},
            "alerts": [],
        }
        dtype_counts = self.df.dtypes.value_counts().to_dict()
        findings["variable_types"] = {str(k): int(v) for k, v in dtype_counts.items()}

        alerts = []
        missing_pct = (self.df.isna().sum() / len(self.df) * 100)
        for col, pct in missing_pct.items():
            if pct > 50:
                alerts.append({"type": "high_missing", "column": col, "message": f"Column \'{col}\' has {pct:.1f}% missing"})
            elif pct > 20:
                alerts.append({"type": "moderate_missing", "column": col, "message": f"Column \'{col}\' has {pct:.1f}% missing"})

        numeric_df = self.df.select_dtypes(include="number")
        if numeric_df.shape[1] >= 2:
            corr = numeric_df.corr()
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    val = corr.iloc[i, j]
                    if abs(val) > 0.9:
                        alerts.append({"type": "high_correlation", "columns": [corr.columns[i], corr.columns[j]], "message": f"High correlation: {val:.2f}"})

        for col in self.df.columns:
            if self.df[col].nunique() <= 1:
                alerts.append({"type": "constant", "column": col, "message": f"Column \'{col}\' is constant"})

        findings["alerts"] = alerts
        return findings
