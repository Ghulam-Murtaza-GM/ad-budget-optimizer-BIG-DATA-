# Digital Advertising Budget Optimizer

**Question: where should we spend the next Rs 1 million?** A fashion brand advertises on Facebook, Instagram, Google, TikTok and YouTube. This project

1. simulates a year of ad-delivery records at 10 thousand → 100 thousand → 1 million → 10 million rows,
2. computes CTR, CPC, CPA, conversion rate and ROAS per platform, campaign and audience segment,
3. runs the same aggregation with **Pandas, MapReduce and Spark** and compares time and memory,
4. turns the history into a **budget recommendation** for the next Rs 1M, and scores it.

> **All data is simulated** by `src/adopt/simulate.py` (a seeded generator with known ground truth). No real ad account is involved, so the numbers show that the method works, not what a real brand would earn.

## Recommendation (simulated history, Rs 1,000,000 over 30 days)

| Platform | Recommended | Rupees | Historical share | Marginal ROAS |
|---|---:|---:|---:|---:|
| Google | 41% | Rs 408,000 | 20% | 1.92 |
| Facebook | 30% | Rs 304,000 | 30% | 1.92 |
| Instagram | 19% | Rs 188,000 | 25% | 1.92 |
| TikTok | 5% (floor) | Rs 50,000 | 15% | 1.62 |
| YouTube | 5% (floor) | Rs 50,000 | 10% | 1.13 |

Expected revenue about Rs 2.96M (ROAS 2.96, 80% interval Rs 2.88–3.03M). Marginal ROAS is what the *next* rupee earns; the plan moves money until Google, Facebook and Instagram are equal, while TikTok and YouTube sit at the 5% guard-rail because even their first rupees earn less. Full table with confidence ranges: [`outputs/recommendation.md`](outputs/recommendation.md).

![recommendation](outputs/recommendation.png)

**How it works.** For each platform the engine fits `revenue per day = a × (daily spend)^b` to a year of platform-day totals (Poisson pseudo-likelihood regression with month and weekday effects, so busy seasons are not mistaken for the effect of spending more). `b < 1` means diminishing returns: Google b≈0.58, Facebook 0.64, Instagram 0.72, TikTok 0.75, YouTube 0.71. It then hands out the budget Rs 1,000 at a time to whichever platform gains most, inside guard-rails (5–45% per platform, adjustable). A bootstrap shows how stable the shares are, and platforms whose recommended daily budget lies outside past experience (Google, TikTok here) are flagged as extrapolation.

**How good is it?** The simulator knows the true response curves, so each plan can be scored against the best possible plan (the "oracle"). Averaged over 10 independently simulated years:

| Plan | % of the oracle's revenue |
|---|---:|
| **Recommended** | **99.6%** (range 99.1–99.9) |
| Chase the best *average* ROAS (with the same guard-rails) | 98.3% |
| Historical split | 95.4% |
| Equal split | 90.1% |

Honest reading: most of the gain over today's split comes from shifting money to Google and away from TikTok/YouTube, and the guard-rails alone make the naive rule look decent. The fitted curves add about 1.3 points on top, and they also tell you *why* and how sure we are. The curves are not perfect: daily revenue is noisy, so each fit explains only 13–45% of day-to-day variation, and TikTok/YouTube exponents are imprecise (YouTube's 90% interval is 0.46–0.94). The fitted model also over-predicts revenue by about 3% (Rs 2.96M vs Rs 2.88M true for the same plan).

## Pandas vs MapReduce vs Spark

Same job on every engine: one pass over the CSV producing four grouped views (by platform; platform × campaign; platform × date; platform × age × gender × city × device) with row count and the five additive measures. Every run starts in a fresh process; results are checked identical to Pandas (counts exactly, money to 1e-9 relative).

| Records | Pandas (chunked) | MapReduce (local, 2 workers) | Spark (local[2]) |
|---|---:|---:|---:|
| 10,000 | **0.35 s**, 75 MB | 0.39 s, 162 MB | 4.6 s, 623 MB |
| 100,000 | **0.49 s**, 106 MB | 1.05 s, 163 MB | 5.3 s, 733 MB |
| 1,000,000 | **1.9 s**, 284 MB | 3.4 s, 165 MB | 6.8 s, 931 MB |
| 10,000,000 | **14.5 s**, 374 MB | 30.1 s, 169 MB | 21.1 s, 1,851 MB |

(median of 3 runs; 2 runs at 10M; peak memory summed over all processes including the Spark JVM; Spark's one-off session start of about 5.3 s is not included.)

![benchmark](outputs/benchmark.png)

What this does and does not show:

* On one 2-core, 7.8 GB machine **Pandas wins at every size**. Spark's fixed cost (JVM, planning) of about 4.5 s dominates small files, and its time grows far more slowly than the data (4.6 s → 21 s for 1000× the rows), but it has not caught Pandas by 10M. Spark's real advantage is distributing the work over many machines and handling data that does not fit on one; this benchmark cannot show that.
* **MapReduce** is the slowest per row (Python loops, a sort/shuffle through disk) but its memory is flat (~165 MB) because each task streams its split and only keeps combined sums. That is the design that lets Hadoop handle data larger than memory.
* **Pandas** stays flat too only because the file is read in 1M-row chunks; loading all 10M rows at once would need far more memory.
* The MapReduce engine is a local imitation (byte-range splits, map with in-mapper combiner, hash-partitioned shuffle files, sorted reduce, multiprocessing), not a Hadoop cluster. `mapreduce/mapper.py` and `reducer.py` are real Hadoop-Streaming style scripts that give the same answer through `cat file | mapper | sort | reducer`.
* Times are from this sandbox and will differ on your machine; raw numbers are in `outputs/benchmark_runs.csv`.

## Metrics (from the 1M-record file)

| Platform | CTR | CPC (Rs) | CPA (Rs) | Conv. rate | ROAS |
|---|---:|---:|---:|---:|---:|
| Google | 3.4% | 30.7 | 851 | 3.6% | 4.47 |
| Facebook | 1.3% | 49.6 | 1,410 | 3.5% | 3.01 |
| Instagram | 1.1% | 54.0 | 1,920 | 2.8% | 2.43 |
| TikTok | 1.8% | 16.4 | 2,150 | 0.8% | 1.64 |
| YouTube | 0.5% | 42.9 | 3,489 | 1.2% | 1.29 |

Ratios are always computed from summed counts (CTR = Σclicks/Σimpressions), never as averages of row ratios. Retargeting is the strongest campaign everywhere (Google Retargeting ROAS 7.1) and Brand Awareness the weakest (YouTube 0.68), which is expected because awareness is not meant to convert directly. Tables by platform, campaign and segment: `outputs/metrics_*.csv`.

## The simulator

Records have the columns `date, campaign, platform, impressions, clicks, spend, conversions, revenue, age, gender, city, device`. Each platform has its own CPM, CTR, conversion rate and order value; audience segments (age, gender, city, device) and six campaigns shift those rates; demand follows month and weekday seasonality plus random daily shocks. Spend per platform per day is fixed by a budget stream that is **independent of the row count**, so the 10k and 10M files describe the same business at different granularity and engines are compared fairly. Rising daily spend raises CPM (`CPM ∝ budget^κ`), which is what creates the diminishing returns the recommender has to learn; managers also raise budgets in busy months, a confounder the fit must handle. All assumptions are in `src/adopt/params.py`.

## Run it

```bash
pip install -r requirements.txt            # pyspark + Java 17+ only needed for the Spark engine
python run_all.py                          # generate data, benchmark (incl. 10M rows, ~10 min), metrics, recommendation, charts
python run_all.py --quick                  # up to 1M rows, one repeat
python run_all.py --skip-benchmark         # reuse outputs/benchmark_*.csv

PYTHONPATH=src python -m adopt.simulate --rows 1000000 --out data/ads_1M.csv
PYTHONPATH=src python -m adopt.recommend --data data/ads_1M.csv --budget 1000000 --max-share 0.45
PYTHONPATH=src python -m adopt.benchmark --sizes 10000 100000 1000000
cat data/ads_10k.csv | python mapreduce/mapper.py | sort | python mapreduce/reducer.py
PYTHONPATH=src python -m pytest -q tests   # 17 tests
```

Data files (`data/*.csv`, up to ~1 GB for 10M rows) are generated locally and not committed.

## Layout

```
src/adopt/   params.py  truth.py  simulate.py  views.py  mr_core.py  recommend.py  plots.py  benchmark.py  run_engine.py
             engines/pandas_engine.py  mapreduce_engine.py  spark_engine.py
mapreduce/   mapper.py  reducer.py              (Hadoop-Streaming style)
outputs/     benchmark_*.csv/png  metrics_*.csv  recommendation.{md,json,png}  plan_scores.csv  recommender_across_seeds.csv
tests/       test_adopt.py
```

## Limits

* Simulated data; real accounts have attribution lag, overlapping audiences between platforms and creative fatigue, none of which are modelled.
* One power-law curve per platform, fitted on daily totals; no interaction between platforms (e.g. YouTube feeding Google search).
* Guard-rails matter: without them the optimiser would go further towards Google, where the recommended daily budget is already beyond past spend (so the curve is being extrapolated). Treat the first month as an experiment and re-fit.
* Benchmarks are for one small machine in local mode, not a cluster.
