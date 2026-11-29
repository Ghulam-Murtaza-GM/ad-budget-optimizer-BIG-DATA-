#!/usr/bin/env python3
"""Hadoop-Streaming mapper (with in-mapper combiner). Local test:
    cat data/ads_10k.csv | python mapreduce/mapper.py | sort | python mapreduce/reducer.py
Hadoop:  hadoop jar hadoop-streaming.jar -files mapreduce/mapper.py,mapreduce/reducer.py,src/adopt/mr_core.py \
         -mapper mapper.py -reducer reducer.py -input ads.csv -output out"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adopt"))
from mr_core import mapper_main  # noqa: E402

if __name__ == "__main__":
    mapper_main()
