"""Turn ES 1-minute bars (Databento, ES.v.0) into the minute file the intraday test reads. Run on your Mac.

    python src/databento_es_minutes.py --raw "/path/to/pre-FOMC-drift/es_grid/raw"     reads the es_YYYY.dbn.zst files you already downloaded (no cost)
    python src/databento_es_minutes.py --estimate                                       cost of downloading instead
    python src/databento_es_minutes.py --download                                       downloads year by year (needs DATABENTO_API_KEY in the environment)

Output: data/events/es_minutes/es_minutes_<year>.csv with columns date, mn (Eastern minute of day, 14:00 = 840), px (close of that minute bar),
n (volume in the bar), iid (contract id). Only 12:00 to 15:50 Eastern is kept. The folder is gitignored (licensed data).
A bar stamped 14:00 covers 14:00 to 14:01, so the price at time T is the close of the bar stamped T minus one minute.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "events" / "es_minutes"
M0, M1 = 12 * 60, 15 * 60 + 50
DATASET, SYMBOL, STYPE, SCHEMA, WANT_START = "GLBX.MDP3", "ES.v.0", "continuous", "ohlcv-1m", "2010-06-01"


def to_minutes(df):
    """df: minute bars, tz-aware index, columns close, volume, instrument_id."""
    d = df.copy()
    d.index = d.index.tz_convert("America/New_York")
    mn = d.index.hour * 60 + d.index.minute
    d = d[(mn >= M0) & (mn < M1)]
    out = pd.DataFrame({"date": d.index.strftime("%Y-%m-%d"), "mn": d.index.hour * 60 + d.index.minute, "px": d["close"].values,
                        "n": d["volume"].values, "iid": d["instrument_id"].values})
    return out.drop_duplicates(["date", "mn"], keep="last")


def convert_raw(raw):
    import databento as db
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(raw).glob("es_*.dbn.zst"))
    if not files:
        sys.exit(f"No es_*.dbn.zst files in {raw}")
    for f in files:
        year = f.name.split("_")[1][:4]
        m = to_minutes(db.DBNStore.from_file(str(f)).to_df())
        m.to_csv(OUT / f"es_minutes_{year}.csv", index=False)
        print(year, len(m), "minute rows,", m["date"].nunique(), "days")


def client():
    import databento as db
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("set DATABENTO_API_KEY first (export DATABENTO_API_KEY=...; never put it in the repo)")
    return db.Historical(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.raw:
        return convert_raw(a.raw)
    c = client()
    r = c.metadata.get_dataset_range(dataset=DATASET)
    start, end = max(str(r["start"])[:10], WANT_START), str(r["end"])[:10]
    kw = dict(dataset=DATASET, symbols=[SYMBOL], stype_in=STYPE, schema=SCHEMA, start=start, end=end)
    if a.estimate:
        print("range", start, "to", end, "| cost in USD:", c.metadata.get_cost(**kw))
        return
    if a.download:
        OUT.mkdir(parents=True, exist_ok=True)
        for y in range(int(start[:4]), int(end[:4]) + 1):
            s, e = max(start, f"{y}-01-01"), min(end, f"{y + 1}-01-01")
            if s >= e or (OUT / f"es_minutes_{y}.csv").exists():
                continue
            m = to_minutes(c.timeseries.get_range(dataset=DATASET, symbols=[SYMBOL], stype_in=STYPE, schema=SCHEMA, start=s, end=e).to_df())
            m.to_csv(OUT / f"es_minutes_{y}.csv", index=False)
            print(y, len(m), "rows", flush=True)
        return
    sys.exit("choose --raw, --estimate or --download")


if __name__ == "__main__":
    main()
