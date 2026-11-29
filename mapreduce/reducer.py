#!/usr/bin/env python3
"""Hadoop-Streaming reducer: sums the six measures for every (view, key). Input must be sorted by key (the shuffle does that)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adopt"))
from mr_core import reducer_main  # noqa: E402

if __name__ == "__main__":
    reducer_main()
