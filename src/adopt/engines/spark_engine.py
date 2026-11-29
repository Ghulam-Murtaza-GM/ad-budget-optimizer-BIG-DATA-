"""Engine 3 - Spark (local mode). One scan of the CSV, all four views produced by a single GROUPING SETS query."""
import pandas as pd

from ..views import MEASURES, VIEWS, finish

SCHEMA = ("date STRING, campaign STRING, platform STRING, impressions LONG, clicks LONG, spend DOUBLE, "
          "conversions LONG, revenue DOUBLE, age STRING, gender STRING, city STRING, device STRING")
KEYS = ["platform", "campaign", "date", "age", "gender", "city", "device"]


def get_session(cores: str = "*", driver_memory: str = "3g"):
    from pyspark.sql import SparkSession
    return (SparkSession.builder.master(f"local[{cores}]").appName("ad-budget-optimizer")
            .config("spark.driver.memory", driver_memory).config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "8").config("spark.sql.session.timeZone", "UTC").config("spark.sql.execution.arrow.pyspark.enabled", "false")
            .getOrCreate())


def run(path, spark=None) -> dict:
    own = spark is None
    spark = spark or get_session()
    try:
        spark.read.csv(str(path), header=True, schema=SCHEMA).createOrReplaceTempView("ads")
        sets = ", ".join("(" + ", ".join(cols) + ")" for cols in VIEWS.values())
        q = f"""SELECT {', '.join(KEYS)}, COUNT(*) AS rows, SUM(impressions) AS impressions, SUM(clicks) AS clicks,
                       SUM(spend) AS spend, SUM(conversions) AS conversions, SUM(revenue) AS revenue
                FROM ads GROUP BY GROUPING SETS ({sets})"""
        pdf = spark.sql(q).toPandas()
    finally:
        if own:
            spark.stop()
    frames = {}
    for view, cols in VIEWS.items():
        others = [k for k in KEYS if k not in cols]
        m = pdf[cols].notna().all(axis=1) & pdf[others].isna().all(axis=1)
        frames[view] = pdf.loc[m, cols + MEASURES]
    return finish(frames)
