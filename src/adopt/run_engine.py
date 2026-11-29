"""Run ONE engine on ONE file in this process and report time and peak memory as a JSON line.
The benchmark launches this in a fresh subprocess for every measurement so memory numbers are not polluted by earlier runs.

    python -m adopt.run_engine --engine pandas --file data/ads_1M.csv --out /tmp/result.pkl
"""
import argparse
import json
import pickle
import threading
import time

import psutil


class PeakMemory(threading.Thread):
    """Samples the resident memory of this process plus all its children (worker processes, the Spark JVM)."""

    def __init__(self, every: float = 0.05):
        super().__init__(daemon=True)
        self.peak, self.every, self._stop_flag = 0, every, threading.Event()
        self.me = psutil.Process()

    def sample(self):
        try:
            procs = [self.me] + self.me.children(recursive=True)
            tot = 0
            for p in procs:
                try:
                    tot += p.memory_info().rss
                except psutil.Error:
                    pass
            self.peak = max(self.peak, tot)
        except psutil.Error:
            pass

    def run(self):
        while not self._stop_flag.is_set():
            self.sample()
            time.sleep(self.every)

    def stop(self):
        self._stop_flag.set()
        self.join()
        self.sample()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["pandas", "mapreduce", "spark"], required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    startup = 0.0
    spark = None
    if a.engine == "spark":
        from .engines import spark_engine
        t = time.perf_counter()
        spark = spark_engine.get_session()
        spark.sparkContext.setLogLevel("ERROR")
        startup = time.perf_counter() - t

    mem = PeakMemory()
    mem.start()
    t = time.perf_counter()
    if a.engine == "pandas":
        from .engines import pandas_engine
        res = pandas_engine.run(a.file)
    elif a.engine == "mapreduce":
        from .engines import mapreduce_engine
        res = mapreduce_engine.run(a.file)
    else:
        res = spark_engine.run(a.file, spark)
    secs = time.perf_counter() - t
    mem.stop()
    if a.out:
        with open(a.out, "wb") as f:
            pickle.dump(res, f)
    print("RESULT " + json.dumps(dict(engine=a.engine, job_seconds=secs, startup_seconds=startup, peak_rss_mb=mem.peak / 2 ** 20)))
    if spark is not None:
        spark.stop()


if __name__ == "__main__":
    main()
