"""Engine 1 - Pandas. The file is read in chunks (default 1M rows) so memory stays flat; each chunk is aggregated
and the partial sums are merged at the end."""
import pandas as pd

from ..views import DTYPES, SUMS, VIEWS, finish


def run(path, chunksize: int = 1_000_000) -> dict:
    parts = {v: [] for v in VIEWS}
    for chunk in pd.read_csv(path, dtype=DTYPES, chunksize=chunksize):
        chunk["rows"] = 1
        for v, keys in VIEWS.items():
            parts[v].append(chunk.groupby(keys, observed=True, as_index=False)[["rows"] + SUMS].sum())
    frames = {v: pd.concat(p, ignore_index=True).groupby(VIEWS[v], as_index=False)[["rows"] + SUMS].sum() for v, p in parts.items()}
    return finish(frames)
