"""Escape spreadsheet formulas only when producing a downloadable CSV."""

from __future__ import annotations

import io
import pandas as pd


def safe_csv_bytes(frame: pd.DataFrame) -> bytes:
    exported = frame.copy()
    for column in exported.select_dtypes(include=["object", "string"]).columns:
        exported[column] = exported[column].map(_safe_cell)
    buffer = io.StringIO()
    exported.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def _safe_cell(value):
    if isinstance(value, str) and value.lstrip(" \t\r\n\x00").startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
