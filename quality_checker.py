"""
Data Quality Checker — Missing values, duplicates, data type mismatches, etc.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any


class QualityChecker:
    """Performs comprehensive data quality checks."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def run_all_checks(self) -> Dict[str, Any]:
        """Run all quality checks and return structured JSON."""
        return {
            "overall_score": self._compute_quality_score(),
            "missing_values": self._missing_value_report(),
            "duplicates": self._duplicate_check(),
            "constant_columns": self._constant_columns(),
            "high_cardinality": self._high_cardinality_check(),
            "mixed_type_columns": self._mixed_type_check(),
        }

    def _compute_quality_score(self) -> Dict[str, Any]:
        """Compute an overall data quality score (0-100)."""
        total_cells = self.df.shape[0] * self.df.shape[1]
        missing_cells = int(self.df.isna().sum().sum())
        duplicate_rows = int(self.df.duplicated().sum())
        completeness = (1 - missing_cells / total_cells) * 100 if total_cells > 0 else 100
        uniqueness = (1 - duplicate_rows / len(self.df)) * 100 if len(self.df) > 0 else 100

        score = round((completeness * 0.6 + uniqueness * 0.4), 2)

        return {
            "score": score,
            "completeness": round(completeness, 2),
            "uniqueness": round(uniqueness, 2),
            "grade": "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "D" if score >= 40 else "F",
        }

    def _missing_value_report(self) -> Dict[str, Any]:
        """Detailed missing value analysis per column."""
        report = {}
        for col in self.df.columns:
            null_count = int(self.df[col].isna().sum())
            total = len(self.df)
            pct = round(null_count / total * 100, 2) if total > 0 else 0

            if null_count > 0:
                severity = "low" if pct < 5 else "medium" if pct < 20 else "high" if pct < 50 else "critical"
                report[col] = {
                    "missing_count": null_count,
                    "missing_percentage": pct,
                    "severity": severity,
                    "recommendation": self._imputation_recommendation(col, pct),
                }

        total_missing = int(self.df.isna().sum().sum())
        return {
            "total_missing_cells": total_missing,
            "columns_with_missing": report,
            "summary": f"{total_missing} missing values across {len(report)} columns" if report else "No missing values detected",
        }

    def _imputation_recommendation(self, col: str, pct: float) -> str:
        """Recommend imputation strategy based on column type and missing %."""
        if pct > 50:
            return f"Consider dropping column \'{col}\' (>50% missing)"
        dtype = str(self.df[col].dtype)
        if "float" in dtype or "int" in dtype:
            return "Impute with median (robust to outliers)"
        else:
            return "Impute with mode or \'Unknown\' category"

    def _duplicate_check(self) -> Dict[str, Any]:
        """Check for duplicate rows."""
        dup_count = int(self.df.duplicated().sum())
        return {
            "duplicate_row_count": dup_count,
            "duplicate_percentage": round(dup_count / len(self.df) * 100, 2) if len(self.df) > 0 else 0,
            "recommendation": "Remove duplicate rows" if dup_count > 0 else "No duplicates found",
        }

    def _constant_columns(self) -> List[str]:
        """Find columns with only one unique value (zero variance)."""
        constant = []
        for col in self.df.columns:
            if self.df[col].nunique() <= 1:
                constant.append(col)
        return constant

    def _high_cardinality_check(self) -> List[Dict[str, Any]]:
        """Find categorical columns with very high cardinality."""
        results = []
        for col in self.df.select_dtypes(include=["object", "category"]).columns:
            nunique = self.df[col].nunique()
            ratio = nunique / len(self.df)
            if ratio > 0.8:
                results.append({
                    "column": col,
                    "unique_values": nunique,
                    "unique_ratio": round(ratio, 4),
                    "recommendation": "Consider dropping or encoding differently (possibly an ID column)",
                })
        return results

    def _mixed_type_check(self) -> List[Dict[str, Any]]:
        """Detect columns that contain mixed data types within string columns."""
        results = []
        for col in self.df.select_dtypes(include=["object"]).columns:
            sample = self.df[col].dropna().head(1000)
            types_found = set()
            for val in sample:
                if isinstance(val, str):
                    try:
                        float(val)
                        types_found.add("numeric_string")
                    except ValueError:
                        types_found.add("text")
                else:
                    types_found.add(type(val).__name__)

            if len(types_found) > 1 and "numeric_string" in types_found:
                results.append({
                    "column": col,
                    "types_found": list(types_found),
                    "recommendation": "Mixed types detected — consider converting numeric strings to float",
                })
        return results
