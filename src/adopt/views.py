"""The aggregation job every engine must perform: one pass over the records, four grouped views.

A 'result' is {view_name: DataFrame} where each frame has the key columns plus
rows, impressions, clicks, spend, conversions, revenue (all additive, so partial results can be merged by summing).
"""
import numpy as np
import pandas as pd

COLUMNS = ["date", "campaign", "platform", "impressions", "clicks", "spend", "conversions", "revenue", "age", "gender", "city", "device"]
VIEWS = {
    "platform": ["platform"],
    "platform_campaign": ["platform", "campaign"],
    "platform_date": ["platform", "date"],
    "platform_segment": ["platform", "age", "gender", "city", "device"],
}
SUMS = ["impressions", "clicks", "spend", "conversions", "revenue"]
MEASURES = ["rows"] + SUMS
DTYPES = {"date": "string", "campaign": "string", "platform": "string", "impressions": "int64", "clicks": "int64", "spend": "float64",
          "conversions": "int64", "revenue": "float64", "age": "string", "gender": "string", "city": "string", "device": "string"}


def finish(frames: dict) -> dict:
    """Sort rows and columns so results from different engines compare cleanly."""
    out = {}
    for v, keys in VIEWS.items():
        df = frames[v].copy()
        for k in keys:
            df[k] = df[k].astype(str)
        df = df[keys + MEASURES].sort_values(keys).reset_index(drop=True)
        df["rows"] = df["rows"].astype("int64")
        out[v] = df
    return out


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """CTR, CPC, CPA, conversion rate, ROAS from the additive sums (never average the ratios)."""
    d = df.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        d["ctr"] = d["clicks"] / d["impressions"]
        d["cpc"] = d["spend"] / d["clicks"]
        d["cpa"] = d["spend"] / d["conversions"]
        d["cvr"] = d["conversions"] / d["clicks"]
        d["roas"] = d["revenue"] / d["spend"]
    return d.replace([np.inf, -np.inf], np.nan)


def same_results(a: dict, b: dict, rtol: float = 1e-9) -> tuple[bool, str]:
    for v, keys in VIEWS.items():
        x, y = a[v], b[v]
        if len(x) != len(y) or not (x[keys].values == y[keys].values).all():
            return False, f"{v}: different groups"
        for c in ["rows", "impressions", "clicks", "conversions"]:
            if not (x[c].values == y[c].values).all():
                return False, f"{v}.{c}: integer sums differ"
        for c in ["spend", "revenue"]:
            if not np.allclose(x[c].values, y[c].values, rtol=rtol, atol=1e-6):
                return False, f"{v}.{c}: float sums differ"
    return True, "identical"
