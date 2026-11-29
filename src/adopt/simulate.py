"""Simulate ad-delivery records for 5 platforms over one year.

The same year of business can be written at different granularity (10k ... 10M rows). Daily platform budgets, demand
shocks and therefore total spend per platform-day are identical for every row count (they come from their own random
stream); only the number of rows the budget is spread across changes. That makes the Pandas / MapReduce / Spark
comparison fair: all engines see the same business, just more or fewer records.

    python -m adopt.simulate --rows 1000000 --out data/ads_1M.csv
"""
import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from . import params as P

COLUMNS = ["date", "campaign", "platform", "impressions", "clicks", "spend", "conversions", "revenue", "age", "gender", "city", "device"]


def season_by_day(days: int = P.N_DAYS, start: str = P.START_DATE) -> np.ndarray:
    d0 = dt.date.fromisoformat(start)
    dates = [d0 + dt.timedelta(days=i) for i in range(days)]
    s = np.array([P.MONTH_DEMAND[d.month] * P.DOW_DEMAND[d.weekday()] for d in dates])
    return s / s.mean()


def daily_budgets(seed: int, days: int = P.N_DAYS):
    """(days x 5) Rs budgets and (days x 5) demand shocks. Independent of the number of rows."""
    rng = P.rng_for(seed, 0)
    season = season_by_day(days)
    ref = P.reference_budget()
    seas_budget = 1 + P.BUDGET_FOLLOWS_SEASON * (season - 1)
    z = rng.normal(0, P.BUDGET_NOISE_SIGMA, (days, len(P.PLATFORMS)))
    budgets = ref[None, :] * seas_budget[:, None] * np.exp(z - P.BUDGET_NOISE_SIGMA ** 2 / 2)
    shocks = np.exp(rng.normal(0, P.SHOCK_SIGMA, budgets.shape) - P.SHOCK_SIGMA ** 2 / 2)
    return budgets, shocks, season


def _draw(rng, plat, probs):
    cum = np.cumsum(np.asarray(probs), axis=1)[plat]
    return (rng.random(len(plat))[:, None] > cum).sum(1).clip(max=cum.shape[1] - 1)


def generate_day(d: int, n_d: int, budgets, shocks, season, seed: int, dates) -> pd.DataFrame:
    rng = P.rng_for(seed, 1, d)
    plat = (np.arange(n_d) + d) % len(P.PLATFORMS)
    w = rng.lognormal(0, P.ROW_WEIGHT_SIGMA, n_d)
    wsum = np.bincount(plat, w, len(P.PLATFORMS))
    day_budget = budgets[d, plat]
    spend = day_budget * w / wsum[plat]

    idx, mult_ctr, mult_cvr, mult_cost, labels = {}, 1.0, 1.0, 1.0, {}
    for name, table in P.ATTRS.items():
        k = _draw(rng, plat, P.MIX[name])
        arr = np.array(list(table.values()))
        mult_ctr, mult_cvr, mult_cost = mult_ctr * arr[k, 0], mult_cvr * arr[k, 1], mult_cost * arr[k, 2]
        labels[name] = np.array(list(table.keys()))[k]

    cpm0 = np.array([P.PLATFORM[p]["cpm"] for p in P.PLATFORMS])[plat]
    kappa = np.array([P.PLATFORM[p]["kappa"] for p in P.PLATFORMS])[plat]
    ctr0 = np.array([P.PLATFORM[p]["ctr"] for p in P.PLATFORMS])[plat]
    cvr0 = np.array([P.PLATFORM[p]["cvr"] for p in P.PLATFORMS])[plat]
    aov0 = np.array([P.PLATFORM[p]["aov"] for p in P.PLATFORMS])[plat]
    ref = P.reference_budget()[plat]

    cpm = cpm0 * (day_budget / ref) ** kappa * mult_cost
    ctr = np.clip(ctr0 * mult_ctr, 0, 0.5)
    cvr = np.clip(cvr0 * mult_cvr * season[d] * shocks[d, plat], 0, 0.9)

    imp = rng.poisson(spend / cpm * 1000.0)
    clicks = rng.binomial(imp, ctr)
    conv = rng.binomial(clicks, cvr)
    shape = np.maximum(conv, 1) / P.AOV_CV2
    revenue = np.where(conv > 0, aov0 * rng.gamma(shape, P.AOV_CV2), 0.0)

    return pd.DataFrame({
        "date": dates[d], "campaign": labels["campaign"], "platform": np.array(P.PLATFORMS)[plat],
        "impressions": imp, "clicks": clicks, "spend": spend.round(4), "conversions": conv, "revenue": revenue.round(2),
        "age": labels["age"], "gender": labels["gender"], "city": labels["city"], "device": labels["device"]})[COLUMNS]


def generate(n_rows: int, out_path: str | Path, seed: int = 42, days: int = P.N_DAYS, chunk_days: int = 30, progress: bool = False):
    budgets, shocks, season = daily_budgets(seed, days)
    d0 = dt.date.fromisoformat(P.START_DATE)
    dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(days)]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    first, buf = True, []
    for d in range(days):
        n_d = n_rows // days + (1 if d < n_rows % days else 0)
        buf.append(generate_day(d, n_d, budgets, shocks, season, seed, dates))
        if len(buf) == chunk_days or d == days - 1:
            pd.concat(buf, ignore_index=True).to_csv(out, mode="w" if first else "a", header=first, index=False)
            first, buf = False, []
            if progress:
                print(f"  day {d + 1}/{days}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    generate(a.rows, a.out, a.seed, progress=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
