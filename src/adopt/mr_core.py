"""MapReduce logic in plain Python (standard library only), shared by
  * mapreduce/mapper.py + mapreduce/reducer.py   - Hadoop-Streaming style stdin/stdout scripts
  * adopt.engines.mapreduce_engine               - a local multi-process runner that mimics the framework

Records:  date,campaign,platform,impressions,clicks,spend,conversions,revenue,age,gender,city,device
map     : one record -> for each of 4 views emit (view|key, [1, impressions, clicks, spend, conversions, revenue])
combine : sum values per key inside the mapper (in-mapper combining) so far less data is shuffled
reduce  : sum the values of every key
"""
import sys

# column positions in the CSV
DATE, CAMPAIGN, PLATFORM, IMP, CLK, SPEND, CONV, REV, AGE, GENDER, CITY, DEVICE = range(12)
VIEW_COLS = {
    "platform": (PLATFORM,),
    "platform_campaign": (PLATFORM, CAMPAIGN),
    "platform_date": (PLATFORM, DATE),
    "platform_segment": (PLATFORM, AGE, GENDER, CITY, DEVICE),
}
SEP = "|"


def map_record(fields):
    """fields: list of 12 strings. Yields (view, key, values)."""
    vals = (1, int(fields[IMP]), int(fields[CLK]), float(fields[SPEND]), int(fields[CONV]), float(fields[REV]))
    for view, cols in VIEW_COLS.items():
        yield view, SEP.join(fields[c] for c in cols), vals


def combine_into(acc: dict, view: str, key: str, vals) -> None:
    cur = acc.get((view, key))
    if cur is None:
        acc[(view, key)] = list(vals)
    else:
        for i, v in enumerate(vals):
            cur[i] += v


def map_lines(lines, acc=None) -> dict:
    """Mapper + in-mapper combiner over an iterable of text lines (header lines are skipped)."""
    acc = {} if acc is None else acc
    for line in lines:
        fields = line.rstrip("\r\n").split(",")
        if len(fields) != 12 or fields[0] == "date":
            continue
        for view, key, vals in map_record(fields):
            combine_into(acc, view, key, vals)
    return acc


def emit(acc: dict, out) -> None:
    for (view, key), v in acc.items():
        out.write(f"{view}\t{key}\t{v[0]},{v[1]},{v[2]},{v[3]!r},{v[4]},{v[5]!r}\n")


def reduce_lines(lines, out=None):
    """Streaming reducer: input lines 'view<TAB>key<TAB>v0,..,v5' sorted by (view,key). Returns dict if out is None."""
    result = {}
    cur_k, cur_v = None, None
    for line in lines:
        view, key, vs = line.rstrip("\n").split("\t")
        p = vs.split(",")
        vals = [int(p[0]), int(p[1]), int(p[2]), float(p[3]), int(p[4]), float(p[5])]
        if (view, key) != cur_k:
            if cur_k is not None:
                result[cur_k] = cur_v
            cur_k, cur_v = (view, key), vals
        else:
            for i, v in enumerate(vals):
                cur_v[i] += v
    if cur_k is not None:
        result[cur_k] = cur_v
    if out is not None:
        emit(result, out)
    return result


def mapper_main(stdin=sys.stdin, stdout=sys.stdout):
    emit(map_lines(stdin), stdout)


def reducer_main(stdin=sys.stdin, stdout=sys.stdout):
    reduce_lines(stdin, stdout)
