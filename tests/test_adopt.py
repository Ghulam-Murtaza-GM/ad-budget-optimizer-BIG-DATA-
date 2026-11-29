import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adopt import params as P
from adopt import recommend as R
from adopt import simulate, truth
from adopt.engines import mapreduce_engine, pandas_engine
from adopt.views import VIEWS, add_metrics, same_results

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def small_csv(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "ads_20k.csv"
    simulate.generate(20_000, p, seed=5)
    return p


@pytest.fixture(scope="session")
def year_csv(tmp_path_factory):
    p = tmp_path_factory.mktemp("y") / "ads_150k.csv"
    simulate.generate(150_000, p, seed=11)
    return p


# ---------------------------------------------------------------- simulator
def test_schema_rows_and_sanity(small_csv):
    df = pd.read_csv(small_csv)
    assert list(df.columns) == ["date", "campaign", "platform", "impressions", "clicks", "spend", "conversions", "revenue", "age", "gender", "city", "device"]
    assert len(df) == 20_000
    assert set(df["platform"]) == set(P.PLATFORMS)
    assert (df["clicks"] <= df["impressions"]).all() and (df["conversions"] <= df["clicks"]).all()
    assert (df["spend"] > 0).all() and (df["revenue"] >= 0).all()
    assert df["date"].nunique() == 365


def test_same_business_at_every_scale(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    simulate.generate(10_000, a, seed=3)
    simulate.generate(40_000, b, seed=3)
    sa = pd.read_csv(a).groupby("platform")["spend"].sum()
    sb = pd.read_csv(b).groupby("platform")["spend"].sum()
    np.testing.assert_allclose(sa.values, sb.values, rtol=1e-6)


def test_reproducible(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    simulate.generate(5_000, a, seed=9)
    simulate.generate(5_000, b, seed=9)
    assert a.read_text() == b.read_text()


def test_truth_curves_match_targets():
    roas = truth.true_roas_at_reference()
    assert roas["Google"] > roas["Facebook"] > roas["Instagram"] > roas["TikTok"] > roas["YouTube"]
    assert 2.9 < roas["Facebook"] < 3.1
    assert all(0 < b < 1 for _, b in truth.curve_params().values())


# ---------------------------------------------------------------- metrics
def test_metrics_use_sums_not_averages():
    df = pd.DataFrame(dict(impressions=[1000, 3000], clicks=[10, 90], spend=[100.0, 300.0], conversions=[1, 9], revenue=[400.0, 3600.0]))
    m = add_metrics(df.sum().to_frame().T)
    assert m["ctr"].iloc[0] == pytest.approx(0.025)
    assert m["cpc"].iloc[0] == pytest.approx(4.0)
    assert m["cpa"].iloc[0] == pytest.approx(40.0)
    assert m["cvr"].iloc[0] == pytest.approx(0.1)
    assert m["roas"].iloc[0] == pytest.approx(10.0)


def test_zero_conversions_give_nan_cpa():
    m = add_metrics(pd.DataFrame(dict(impressions=[10], clicks=[0], spend=[5.0], conversions=[0], revenue=[0.0])))
    assert np.isnan(m["cpa"].iloc[0]) and np.isnan(m["cpc"].iloc[0])


# ---------------------------------------------------------------- engines
def test_pandas_totals_match_raw(small_csv):
    raw = pd.read_csv(small_csv)
    v = pandas_engine.run(small_csv, chunksize=3_000)
    assert v["platform"]["rows"].sum() == len(raw)
    assert v["platform"]["spend"].sum() == pytest.approx(raw["spend"].sum())
    assert set(v) == set(VIEWS)


def test_mapreduce_equals_pandas(small_csv):
    a = pandas_engine.run(small_csv)
    b = mapreduce_engine.run(small_csv, workers=2, split_mb=1)       # many small splits
    ok, why = same_results(a, b)
    assert ok, why


def test_splits_cover_every_line_once(small_csv):
    size = small_csv.stat().st_size
    splits = mapreduce_engine.make_splits(small_csv, split_bytes=size // 7 + 1)
    assert len(splits) >= 7
    n = sum(1 for s, e in splits for _ in mapreduce_engine._split_lines(str(small_csv), s, e))
    assert n == 20_001                                               # data rows + header (header is skipped later by the mapper)


def test_hadoop_streaming_scripts_equal_pandas(small_csv):
    cmd = f"cat {small_csv} | {sys.executable} {ROOT}/mapreduce/mapper.py | sort | {sys.executable} {ROOT}/mapreduce/reducer.py"
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True).stdout
    got = {}
    for line in out.splitlines():
        view, key, vals = line.split("\t")
        got[(view, key)] = vals.split(",")
    ref = pandas_engine.run(small_csv)
    r = ref["platform"].set_index("platform").loc["Facebook"]
    g = got[("platform", "Facebook")]
    assert int(g[0]) == r["rows"] and int(g[1]) == r["impressions"] and float(g[3]) == pytest.approx(r["spend"])
    assert sum(len(v) for v in ref.values()) == len(got)


def test_spark_equals_pandas(small_csv):
    pytest.importorskip("pyspark")
    if shutil.which("java") is None:
        pytest.skip("Java not installed")
    from adopt.engines import spark_engine
    ok, why = same_results(pandas_engine.run(small_csv), spark_engine.run(small_csv))
    assert ok, why


# ---------------------------------------------------------------- recommender
CURVES = {"A": (50.0, 0.7), "B": (30.0, 0.8), "C": (80.0, 0.5)}


def test_allocation_spends_exactly_the_budget_inside_guardrails():
    x = R.allocate(CURVES, 1_000_000, min_share=0.1, max_share=0.6)
    assert sum(x.values()) == pytest.approx(1_000_000)
    assert all(100_000 - 1 <= v <= 600_000 + 1 for v in x.values())


def test_allocation_equalises_marginal_returns():
    x = R.allocate(CURVES, 1_000_000, min_share=0.0, max_share=1.0, step=500.0)
    m = [R.marginal_roas(CURVES[p], x[p]) for p in CURVES]
    assert max(m) / min(m) < 1.05


def test_allocation_beats_equal_split():
    best = sum(R.revenue_of(CURVES[p], v) for p, v in R.allocate(CURVES, 1e6, min_share=0.0, max_share=1.0).items())
    equal = sum(R.revenue_of(CURVES[p], 1e6 / 3) for p in CURVES)
    assert best > equal


def test_infeasible_guardrails_rejected():
    with pytest.raises(ValueError):
        R.allocate(CURVES, 1e6, min_share=0.5, max_share=0.9)
    with pytest.raises(ValueError):
        R.allocate(CURVES, 1e6, min_share=0.0, max_share=0.2)


def test_chase_roas_fills_best_first():
    x = R.chase_roas({"A": 5.0, "B": 3.0, "C": 1.0}, 1_000, 0.1, 0.6)
    assert sum(x.values()) == pytest.approx(1_000) and x["A"] == pytest.approx(600) and x["C"] == pytest.approx(100)


def test_fit_recovers_true_exponents_and_recommendation_beats_baselines(year_csv):
    views = pandas_engine.run(year_csv)
    r = R.recommend(views, 1_000_000, n_boot=40)
    tb = {p: b for p, (a, b) in truth.curve_params().items()}
    for p in r["platforms"]:
        assert abs(p["exponent_b"] - tb[p["platform"]]) < 0.12, p["platform"]
        assert np.isfinite(p["cv_wape"]) and p["fit_r2"] > 0.05
    sc = r["scored"].set_index("plan")
    assert sc.loc["Recommended", "pct_of_oracle"] > 97
    assert sc.loc["Recommended", "expected_revenue"] > sc.loc["Historical split", "expected_revenue"]
    assert sc.loc["Recommended", "expected_revenue"] > sc.loc["Equal split", "expected_revenue"]
    assert sc.loc["Recommended", "expected_revenue"] > sc.loc["Chase best average ROAS", "expected_revenue"]
    assert sum(p["share"] for p in r["platforms"]) == pytest.approx(1.0)
    md = R.to_markdown(r)
    assert all(p in md for p in P.PLATFORMS)
