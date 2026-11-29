"""Marketing Budget Recommendation Engine: "Where should we spend the next Rs 1 million?"

Method (all steps are plain numpy):
 1. From the historical records take each platform's daily spend and revenue (platform-day totals).
 2. Fit a diminishing-returns curve per platform:  revenue/day = a * spend/day^b   (Poisson pseudo-likelihood regression, log
    link, with month and weekday effects so busy seasons are not mistaken for the effect of spending more).  b < 1 means the next rupee earns
    less than the average rupee.
 3. Split the budget so that the *marginal* return is as equal as possible across platforms (greedy, Rs 1,000 at a time),
    inside guard-rails (default: every platform gets 5-45% of the money).
 4. Bootstrap the fit to show how sure we are, and flag recommendations that need extrapolating beyond past spend.
 5. Because the data is simulated we also know the true curves, so the plan is scored against the oracle plan, an equal
    split, the historical split and a naive "chase the best average ROAS" rule.

    python -m adopt.recommend --data data/ads_1M.csv --budget 1000000 --out outputs
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import params as P
from . import truth
from .engines import pandas_engine

GUARD_MIN, GUARD_MAX, HORIZON_DAYS, STEP = 0.05, 0.45, 30, 1000.0


# ------------------------------------------------------------------------------------------------ data
def daily_table(views: dict) -> pd.DataFrame:
    d = views["platform_date"].copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"], d["dow"] = d["date"].dt.month, d["date"].dt.dayofweek
    return d


def _season_dummies(df: pd.DataFrame) -> np.ndarray:
    m = pd.get_dummies(df["month"].astype(int), dtype=float).reindex(columns=range(1, 13), fill_value=0.0).iloc[:, 1:]
    w = pd.get_dummies(df["dow"].astype(int), dtype=float).reindex(columns=range(7), fill_value=0.0).iloc[:, 1:]
    return np.hstack([m.values, w.values])


def _ppml(xc, y, D, iters: int = 60):
    """Poisson pseudo-maximum-likelihood (log link) by IRLS: E[revenue] = exp(b0 + b*log(spend) + season effects).
    It copes with days that had zero revenue and needs no log-bias correction. xc = log(spend) centred."""
    X = np.column_stack([np.ones_like(xc), xc, D])
    mu = y + y.mean() * 0.1 + 1e-9
    eta = np.log(mu)
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = eta + (y - mu) / mu
        sw = np.sqrt(mu)
        new, *_ = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)
        eta = X @ new
        mu = np.exp(eta)
        if np.max(np.abs(new - beta)) < 1e-9:
            beta = new
            break
        beta = new
    return beta, mu


def _curve_from_beta(beta, D, xbar):
    """Level 'a' for an average-demand day: intercept (undo centring) times the average seasonal multiplier."""
    return float(np.exp(beta[0] - beta[1] * xbar) * np.exp(D @ beta[2:]).mean()), float(beta[1])


def fit_platform(df: pd.DataFrame, n_boot: int = 300, seed: int = 0) -> dict:
    x, y = np.log(df["spend"].values), df["revenue"].values.astype(float)
    xbar = float(x.mean())
    xc, D = x - xbar, _season_dummies(df)
    beta, mu = _ppml(xc, y, D)
    a, b = _curve_from_beta(beta, D, xbar)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        bb, _m = _ppml(xc[i], y[i], D[i])
        boots.append(_curve_from_beta(bb, D[i], xbar))
    boots = np.array(boots)
    # 5-fold cross-validation (is the curve good at predicting days it has not seen?)
    folds = rng.permutation(len(y)) % 5
    pred = np.zeros(len(y))
    for f in range(5):
        tr, te = folds != f, folds == f
        bb, _m = _ppml(xc[tr], y[tr], D[tr])
        pred[te] = np.exp(bb[0] + bb[1] * xc[te] + D[te] @ bb[2:])
    ok = y > 0
    return dict(a=a, b=b, b_ci=(float(np.percentile(boots[:, 1], 5)), float(np.percentile(boots[:, 1], 95))),
                r2=float(1 - ((y - mu) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                cv_mape=float(np.mean(np.abs(pred[ok] - y[ok]) / y[ok])) if ok.any() else float("nan"),
                cv_wape=float(np.abs(pred - y).sum() / y.sum()),
                n_days=int(len(y)), spend_p5=float(np.percentile(df["spend"], 5)), spend_p95=float(np.percentile(df["spend"], 95)),
                avg_roas=float(df["revenue"].sum() / df["spend"].sum()), total_spend=float(df["spend"].sum()),
                boots=boots)


def fit_curves(daily: pd.DataFrame, n_boot: int = 300, seed: int = 0) -> dict:
    return {p: fit_platform(daily[daily["platform"] == p], n_boot, seed + i) for i, p in enumerate(P.PLATFORMS)}


# ------------------------------------------------------------------------------------------------ optimiser
def revenue_of(curve_ab, spend_rs: float, horizon: int = HORIZON_DAYS) -> float:
    a, b = curve_ab
    return float(horizon * a * (spend_rs / horizon) ** b)


def marginal_roas(curve_ab, spend_rs: float, horizon: int = HORIZON_DAYS) -> float:
    a, b = curve_ab
    return float(a * b * (spend_rs / horizon) ** (b - 1))


def allocate(curves_ab: dict, total: float, horizon: int = HORIZON_DAYS, min_share: float = GUARD_MIN, max_share: float = GUARD_MAX,
             step: float = STEP) -> dict:
    """Greedy marginal allocation: repeatedly give the next `step` rupees to the platform that returns most for it."""
    plats = list(curves_ab)
    n = len(plats)
    if not (0 <= min_share <= 1 / n <= max_share <= 1):
        raise ValueError(f"guard-rails infeasible for {n} platforms: min={min_share}, max={max_share}")
    x = {p: min_share * total for p in plats}
    remaining, cap = total - sum(x.values()), max_share * total
    while remaining > 1e-9:
        s = min(step, remaining)
        best, gain = None, -np.inf
        for p in plats:
            if x[p] + s <= cap + 1e-9:
                g = revenue_of(curves_ab[p], x[p] + s, horizon) - revenue_of(curves_ab[p], x[p], horizon)
                if g > gain:
                    best, gain = p, g
        if best is None:
            break
        x[best] += s
        remaining -= s
    return x


def chase_roas(avg_roas: dict, total: float, min_share: float = GUARD_MIN, max_share: float = GUARD_MAX) -> dict:
    """Naive rule: fill the platform with the best *average* ROAS up to the cap, then the next one, ..."""
    x = {p: min_share * total for p in avg_roas}
    remaining = total - sum(x.values())
    for p in sorted(avg_roas, key=avg_roas.get, reverse=True):
        add = min(remaining, max_share * total - x[p])
        x[p] += add
        remaining -= add
    return x


# ------------------------------------------------------------------------------------------------ scoring against the simulator's truth
def true_curves_ab() -> dict:
    return {p: (float(a), float(b)) for p, (a, b) in truth.curve_params().items()}


def true_revenue(alloc: dict, horizon: int = HORIZON_DAYS) -> float:
    tc = true_curves_ab()
    return float(sum(revenue_of(tc[p], v, horizon) for p, v in alloc.items()))


def score_plans(plans: dict, total: float, horizon: int = HORIZON_DAYS) -> pd.DataFrame:
    oracle = allocate(true_curves_ab(), total, horizon)
    plans = {**plans, "Oracle (knows true curves)": oracle}
    rows = []
    for name, alloc in plans.items():
        rev = true_revenue(alloc, horizon)
        rows.append(dict(plan=name, **{f"{p} %": round(100 * alloc[p] / total, 1) for p in P.PLATFORMS}, expected_revenue=rev, roas=rev / total))
    df = pd.DataFrame(rows)
    orc = df.loc[df["plan"].str.startswith("Oracle"), "expected_revenue"].iloc[0]
    hist = df.loc[df["plan"] == "Historical split", "expected_revenue"].iloc[0] if "Historical split" in df["plan"].values else np.nan
    df["pct_of_oracle"] = 100 * df["expected_revenue"] / orc
    df["uplift_vs_historical_pct"] = 100 * (df["expected_revenue"] / hist - 1)
    return df


# ------------------------------------------------------------------------------------------------ the engine
def recommend(views: dict, budget: float = 1_000_000, horizon: int = HORIZON_DAYS, min_share: float = GUARD_MIN, max_share: float = GUARD_MAX,
              n_boot: int = 300, seed: int = 0) -> dict:
    daily = daily_table(views)
    fits = fit_curves(daily, n_boot, seed)
    ab = {p: (f["a"], f["b"]) for p, f in fits.items()}
    alloc = allocate(ab, budget, horizon, min_share, max_share)

    hist_spend = {p: fits[p]["total_spend"] for p in P.PLATFORMS}
    hist_total = sum(hist_spend.values())
    hist_alloc = {p: budget * hist_spend[p] / hist_total for p in P.PLATFORMS}
    equal_alloc = {p: budget / len(P.PLATFORMS) for p in P.PLATFORMS}
    chase = chase_roas({p: fits[p]["avg_roas"] for p in P.PLATFORMS}, budget, min_share, max_share)

    # how stable is the answer? re-optimise on every bootstrap draw (coarser step for speed)
    nb = min(len(fits[P.PLATFORMS[0]]["boots"]), 150)
    shares, revs = [], []
    for i in range(nb):
        draw = {p: tuple(fits[p]["boots"][i]) for p in P.PLATFORMS}
        shares.append([allocate(draw, budget, horizon, min_share, max_share, step=5000.0)[p] / budget for p in P.PLATFORMS])
        revs.append(sum(revenue_of(draw[p], alloc[p], horizon) for p in P.PLATFORMS))
    shares = np.array(shares)

    plats = []
    for i, p in enumerate(P.PLATFORMS):
        daily_b = alloc[p] / horizon
        out_of_range = not (fits[p]["spend_p5"] <= daily_b <= fits[p]["spend_p95"])
        plats.append(dict(
            platform=p, share=alloc[p] / budget, rupees=round(alloc[p], -3), historical_share=hist_spend[p] / hist_total,
            daily_budget=daily_b, past_daily_p5=fits[p]["spend_p5"], past_daily_p95=fits[p]["spend_p95"], extrapolates=bool(out_of_range),
            share_p10=float(np.percentile(shares[:, i], 10)), share_p90=float(np.percentile(shares[:, i], 90)),
            exponent_b=fits[p]["b"], exponent_ci90=fits[p]["b_ci"], avg_roas_history=fits[p]["avg_roas"],
            expected_revenue=revenue_of(ab[p], alloc[p], horizon), marginal_roas=marginal_roas(ab[p], alloc[p], horizon),
            at_guardrail="max" if alloc[p] >= max_share * budget - 1 else ("min" if alloc[p] <= min_share * budget + 1 else ""),
            fit_r2=fits[p]["r2"], cv_wape=fits[p]["cv_wape"], n_days=fits[p]["n_days"]))
    exp_rev = sum(x["expected_revenue"] for x in plats)
    scored = score_plans({"Recommended": alloc, "Historical split": hist_alloc, "Equal split": equal_alloc, "Chase best average ROAS": chase}, budget, horizon)
    return dict(budget=budget, horizon_days=horizon, guardrails=dict(min_share=min_share, max_share=max_share),
                platforms=plats, expected_revenue=exp_rev, expected_roas=exp_rev / budget,
                expected_revenue_p10_p90=(float(np.percentile(revs, 10)), float(np.percentile(revs, 90))),
                scored=scored, curves={p: dict(a=ab[p][0], b=ab[p][1]) for p in P.PLATFORMS}, allocation_rs=alloc)


def evaluate_seeds(n_seeds: int = 10, rows: int = 100_000, budget: float = 1_000_000, tmp_dir: str | Path = "data") -> pd.DataFrame:
    """Repeat the whole exercise on independently simulated years and score each recommendation against the oracle."""
    from . import simulate
    out = []
    for s in range(n_seeds):
        f = Path(tmp_dir) / f"_seed{s}.csv"
        simulate.generate(rows, f, seed=1000 + s)
        views = pandas_engine.run(f)
        f.unlink()
        r = recommend(views, budget, n_boot=20, seed=s)
        sc = r["scored"].set_index("plan")
        out.append(dict(seed=1000 + s, **{k: sc.loc[k, "pct_of_oracle"] for k in ["Recommended", "Historical split", "Equal split", "Chase best average ROAS"]}))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ output
def to_markdown(r: dict) -> str:
    rs = lambda v: f"Rs {v:,.0f}"
    L = [f"# Where should we spend the next {rs(r['budget'])}?", "",
         f"Plan for the next {r['horizon_days']} days, based on a year of (simulated) ad records. Guard-rails: every platform gets between "
         f"{r['guardrails']['min_share']:.0%} and {r['guardrails']['max_share']:.0%}.", "",
         "| Platform | Recommended | Rupees | Historical share | Marginal ROAS | Response exponent b (90% CI) | Notes |", "|---|---:|---:|---:|---:|---|---|"]
    for p in sorted(r["platforms"], key=lambda x: -x["share"]):
        notes = []
        if p["at_guardrail"]:
            notes.append(f"at {p['at_guardrail']} guard-rail")
        if p["extrapolates"]:
            notes.append("beyond past daily spend")
        L.append(f"| {p['platform']} | {p['share']:.0%} (stable range {p['share_p10']:.0%}-{p['share_p90']:.0%}) | {rs(p['rupees'])} | {p['historical_share']:.0%} | "
                 f"{p['marginal_roas']:.2f} | {p['exponent_b']:.2f} ({p['exponent_ci90'][0]:.2f}-{p['exponent_ci90'][1]:.2f}) | {', '.join(notes)} |")
    lo, hi = r["expected_revenue_p10_p90"]
    L += ["", f"Expected revenue: **{rs(r['expected_revenue'])}** (ROAS {r['expected_roas']:.2f}; 80% interval {rs(lo)} - {rs(hi)}).", "",
          "## Scored against the simulator's true response curves", "",
          "| Plan | " + " | ".join(P.PLATFORMS) + " | Revenue | % of oracle | vs historical split |", "|---|" + "---:|" * (len(P.PLATFORMS) + 3)]
    for _, row in r["scored"].iterrows():
        L.append(f"| {row['plan']} | " + " | ".join(f"{row[p + ' %']:.0f}%" for p in P.PLATFORMS) +
                 f" | {rs(row['expected_revenue'])} | {row['pct_of_oracle']:.1f}% | {row['uplift_vs_historical_pct']:+.1f}% |")
    L += ["", "The scores use the simulator's own curves, so they show the method works when its assumptions hold; real accounts will be noisier."]
    return "\n".join(L) + "\n"


def to_json(r: dict) -> dict:
    d = {k: v for k, v in r.items() if k not in ("scored",)}
    d["scored"] = r["scored"].to_dict(orient="records")
    return json.loads(json.dumps(d, default=lambda o: o.item() if hasattr(o, "item") else list(o)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ads_1M.csv")
    ap.add_argument("--budget", type=float, default=1_000_000)
    ap.add_argument("--horizon", type=int, default=HORIZON_DAYS)
    ap.add_argument("--min-share", type=float, default=GUARD_MIN)
    ap.add_argument("--max-share", type=float, default=GUARD_MAX)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    views = pandas_engine.run(a.data)
    r = recommend(views, a.budget, a.horizon, a.min_share, a.max_share)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "recommendation.md").write_text(to_markdown(r))
    (out / "recommendation.json").write_text(json.dumps(to_json(r), indent=2))
    r["scored"].to_csv(out / "plan_scores.csv", index=False)
    print(to_markdown(r))


if __name__ == "__main__":
    main()
