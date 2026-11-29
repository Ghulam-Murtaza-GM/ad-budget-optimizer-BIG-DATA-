"""Engine 2 - MapReduce, run locally.

Mimics what Hadoop does, using the same mapper/reducer logic as mapreduce/mapper.py + reducer.py:
  1. split   - the input file is cut into byte ranges (like HDFS blocks; a line belongs to the split it starts in)
  2. map     - a pool of worker processes each read one split, apply the mapper and combine per key
  3. shuffle - every mapper partitions its output by hash(key) into R files, one per reducer
  4. reduce  - each reducer reads its partition from all mappers, sorts by key and sums
It is a teaching-scale model of the paradigm, not a cluster: all workers share one machine's disk and cores.
"""
import multiprocessing as mp
import os
import shutil
import tempfile
import zlib
from pathlib import Path

import pandas as pd

from .. import mr_core
from ..views import MEASURES, VIEWS, finish


def make_splits(path, split_bytes: int):
    size = os.path.getsize(path)
    n = max(1, -(-size // split_bytes))
    step = -(-size // n)
    return [(i * step, min(size, (i + 1) * step)) for i in range(n) if i * step < size]


def _split_lines(path, start, end):
    """Hadoop TextInputFormat rule: skip the partial first line (unless start==0), read lines that begin at offset <= end."""
    with open(path, "rb") as f:
        f.seek(start)
        pos = start
        if start > 0:
            pos += len(f.readline())
        while pos <= end:
            raw = f.readline()
            if not raw:
                break
            pos += len(raw)
            yield raw.decode("utf-8")


def map_task(args):
    path, start, end, tmp, task_id, n_reducers = args
    acc = mr_core.map_lines(_split_lines(path, start, end))
    outs = [open(Path(tmp) / f"map{task_id:04d}-part{r}.txt", "w") for r in range(n_reducers)]
    try:
        for (view, key), v in acc.items():
            r = zlib.crc32(f"{view}|{key}".encode()) % n_reducers
            outs[r].write(f"{view}\t{key}\t{v[0]},{v[1]},{v[2]},{v[3]!r},{v[4]},{v[5]!r}\n")
    finally:
        for o in outs:
            o.close()
    return task_id


def reduce_task(args):
    tmp, r = args
    lines = []
    for p in sorted(Path(tmp).glob(f"map*-part{r}.txt")):
        lines.extend(p.read_text().splitlines(keepends=True))
    lines.sort()                                   # the shuffle's sort-by-key
    return mr_core.reduce_lines(lines)


def run(path, workers: int | None = None, split_mb: int = 64, n_reducers: int = 2) -> dict:
    workers = workers or os.cpu_count() or 1
    splits = make_splits(path, split_mb * 1024 * 1024)
    tmp = tempfile.mkdtemp(prefix="mr_")
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            pool.map(map_task, [(str(path), s, e, tmp, i, n_reducers) for i, (s, e) in enumerate(splits)], chunksize=1)
            reduced = pool.map(reduce_task, [(tmp, r) for r in range(n_reducers)])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rows = {v: [] for v in VIEWS}
    for part in reduced:
        for (view, key), vals in part.items():
            rows[view].append(key.split(mr_core.SEP) + vals)
    frames = {v: pd.DataFrame(r, columns=VIEWS[v] + MEASURES) for v, r in rows.items()}
    return finish(frames)
