"""Benchmark Pandas vs MapReduce vs Spark at 10k / 100k / 1M / 10M records.

    python -m adopt.benchmark [--sizes 10000 100000 1000000 10000000] [--repeats 3] [--data-dir data] [--out outputs]
Each (engine, size, repeat) runs in a fresh subprocess. Results are checked against the Pandas result.
"""
import argparse
import json
import os
import pickle
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import simulate
from .views import same_results

LABEL = {10_000: "10k", 100_000: "100k", 1_000_000: "1M", 10_000_000: "10M"}
ENGINES = ["pandas", "mapreduce", "spark"]
ROOT = Path(__file__).resolve().parents[2]


def data_path(data_dir: Path, n: int) -> Path:
    return data_dir / f"ads_{LABEL.get(n, n)}.csv"


def ensure_data(data_dir: Path, n: int, seed: int = 42) -> Path:
    p = data_path(data_dir, n)
    if not p.exists():
        print(f"generating {p} ...", flush=True)
        simulate.generate(n, p, seed)
    return p


def run_once(engine: str, path: Path, out_pkl: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "adopt.run_engine", "--engine", engine, "--file", str(path), "--out", str(out_pkl)],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if r.returncode != 0 or not line:
        raise RuntimeError(f"{engine} failed on {path}:\n{r.stderr[-2000:]}")
    return json.loads(line[0][7:])


def machine_info() -> dict:
    import psutil
    return dict(cpu_count=os.cpu_count(), ram_gb=round(psutil.virtual_memory().total / 2 ** 30, 1), python=platform.python_version(),
                pandas=pd.__version__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000, 10_000_000])
    ap.add_argument("--repeats", type=int, default=3, help="repeats for sizes <= 1M (10M always runs --repeats-large times)")
    ap.add_argument("--repeats-large", type=int, default=1)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--engines", nargs="+", default=ENGINES)
    a = ap.parse_args()
    data_dir, out = Path(a.data_dir), Path(a.out)
    tmp = out / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    rows = []
    for n in a.sizes:
        path = ensure_data(data_dir, n)
        reps = a.repeats_large if n >= 10_000_000 else a.repeats
        reference = None
        for engine in ["pandas"] + [e for e in a.engines if e != "pandas"]:
            if engine not in a.engines and engine != "pandas":
                continue
            for rep in range(reps):
                pkl = tmp / f"{engine}_{n}.pkl"
                m = run_once(engine, path, pkl)
                with open(pkl, "rb") as f:
                    res = pickle.load(f)
                if engine == "pandas" and reference is None:
                    reference = res
                ok, why = same_results(reference, res)
                row = dict(engine=engine, rows=n, run=rep + 1, job_seconds=round(m["job_seconds"], 3), startup_seconds=round(m["startup_seconds"], 3),
                           peak_rss_mb=round(m["peak_rss_mb"], 1), rows_per_second=int(n / m["job_seconds"]), same_as_pandas=ok)
                rows.append(row)
                print(row, flush=True)
                pkl.unlink(missing_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "benchmark_runs.csv", index=False)
    summ = (df.groupby(["rows", "engine"], as_index=False)
              .agg(runs=("run", "count"), job_seconds=("job_seconds", "median"), startup_seconds=("startup_seconds", "median"),
                   peak_rss_mb=("peak_rss_mb", "max"), rows_per_second=("rows_per_second", "median"), same_as_pandas=("same_as_pandas", "all")))
    summ["engine"] = pd.Categorical(summ["engine"], ENGINES)
    summ = summ.sort_values(["rows", "engine"])
    summ.to_csv(out / "benchmark_summary.csv", index=False)
    (out / "benchmark_machine.json").write_text(json.dumps(machine_info(), indent=2))
    print(summ.to_string(index=False))
    try:
        tmp.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
