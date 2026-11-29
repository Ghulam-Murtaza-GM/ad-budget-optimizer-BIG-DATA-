"""One command for the whole project:
    python run_all.py                 # generate data, benchmark 3 engines, metrics, recommendation, charts
    python run_all.py --quick         # sizes up to 1M only, 1 repeat (about a minute, no Spark if pyspark is missing)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from adopt import params as P, plots, recommend, simulate  # noqa: E402
from adopt.engines import pandas_engine  # noqa: E402
from adopt.views import add_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--seeds", type=int, default=10, help="independent simulated years used to score the recommender")
    a = ap.parse_args()
    out, data = ROOT / "outputs", ROOT / "data"
    out.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)

    # 1. benchmark -------------------------------------------------------------------------------------------------
    if not a.skip_benchmark:
        sizes = ["10000", "100000", "1000000"] if a.quick else ["10000", "100000", "1000000", "10000000"]
        cmd = [sys.executable, "-m", "adopt.benchmark", "--sizes", *sizes, "--repeats", "1" if a.quick else "3", "--repeats-large", "1"]
        subprocess.run(cmd, check=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), **__import__("os").environ})
    summary_csv = out / "benchmark_summary.csv"
    if summary_csv.exists():
        machine = json.loads((out / "benchmark_machine.json").read_text()) if (out / "benchmark_machine.json").exists() else None
        plots.benchmark_chart(pd.read_csv(summary_csv), out / "benchmark.png", machine)

    # 2. metrics (CTR, CPC, CPA, conversion rate, ROAS) from the 1M-record file ------------------------------------------
    f1m = data / "ads_1M.csv"
    if not f1m.exists():
        simulate.generate(1_000_000, f1m)
    views = pandas_engine.run(f1m)
    for name, df in views.items():
        if name != "platform_date":
            add_metrics(df).round(4).to_csv(out / f"metrics_{name}.csv", index=False)

    # 3. recommendation ------------------------------------------------------------------------------------------------
    rec = recommend.recommend(views, 1_000_000)
    (out / "recommendation.md").write_text(recommend.to_markdown(rec))
    (out / "recommendation.json").write_text(json.dumps(recommend.to_json(rec), indent=2))
    rec["scored"].to_csv(out / "plan_scores.csv", index=False)
    plots.recommendation_chart(rec, out / "recommendation.png")
    seeds = recommend.evaluate_seeds(a.seeds, tmp_dir=data)
    seeds.to_csv(out / "recommender_across_seeds.csv", index=False)
    print(recommend.to_markdown(rec))
    print(f"Across {a.seeds} independent simulated years, % of the oracle's revenue:\n{seeds.drop(columns='seed').agg(['mean', 'min', 'max']).round(1)}")


if __name__ == "__main__":
    main()
