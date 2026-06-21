"""
Schema Detector — Automatically detects column types, data schema, and metadata.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any


class SchemaDetector:
    """Detects schema of a DataFrame: column types, categories, datetime, etc."""

    TYPE_MAP = {
        "int64": "integer",
        "int32": "integer",
        "float64": "float",
        "float32": "float",
        "object": "string",
        "bool": "boolean",
        "datetime64[ns]": "datetime",
        "category": "categorical",
    }

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.schema: Dict[str, Any] = {}

    def detect(self) -> Dict[str, Any]:
        """Run full schema detection and return structured JSON."""
        self.schema = {
            "row_count": len(self.df),
            "column_count": len(self.df.columns),
            "columns": {},
        }

        for col in self.df.columns:
            col_info = self._analyze_column(col)
            self.schema["columns"][col] = col_info

        return self.schema

    def _analyze_column(self, col: str) -> Dict[str, Any]:
        series = self.df[col]
        dtype_str = str(series.dtype)

        # Determine semantic type
        semantic_type = self.TYPE_MAP.get(dtype_str, "unknown")

        # Refine: check if string column is actually categorical
        unique_ratio = series.nunique() / len(series) if len(series) > 0 else 0
        if semantic_type == "string" and unique_ratio < 0.05 and series.nunique() <= 50:
            semantic_type = "categorical"

        # Check if string column is actually datetime
        if semantic_type == "string":
            try:
                pd.to_datetime(series, infer_datetime_format=True)
                semantic_type = "datetime"
            except (ValueError, TypeError):
                pass

        # Check if string column is actually numeric
        if semantic_type == "string":
            numeric_conversion = pd.to_numeric(series, errors="coerce")
            if numeric_conversion.notna().sum() / len(series) > 0.9:
                semantic_type = "float"

        col_info = {
            "dtype": dtype_str,
            "semantic_type": semantic_type,
            "non_null_count": int(series.notna().sum()),
            "null_count": int(series.isna().sum()),
            "null_percentage": round(series.isna().mean() * 100, 2),
            "unique_count": int(series.nunique()),
            "unique_ratio": round(unique_ratio, 4),
        }

        # Add type-specific stats
        if semantic_type in ("integer", "float"):
            col_info["statistics"] = {
                "mean": round(float(series.mean()), 4) if not series.isna().all() else None,
                "median": round(float(series.median()), 4) if not series.isna().all() else None,
                "std": round(float(series.std()), 4) if not series.isna().all() else None,
                "min": round(float(series.min()), 4) if not series.isna().all() else None,
                "max": round(float(series.max()), 4) if not series.isna().all() else None,
                "skewness": round(float(series.skew()), 4) if not series.isna().all() else None,
                "kurtosis": round(float(series.kurtosis()), 4) if not series.isna().all() else None,
            }
        elif semantic_type in ("categorical", "string"):
            top_values = series.value_counts().head(5).to_dict()
            col_info["statistics"] = {
                "top_values": {str(k): int(v) for k, v in top_values.items()},
                "mode": str(series.mode().iloc[0]) if not series.mode().empty else None,
            }

        return col_info
