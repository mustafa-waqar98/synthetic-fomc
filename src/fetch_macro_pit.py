"""Download every historical vintage of the revised macro series from ALFRED, for the point-in-time macro model.

    python src/fetch_macro_pit.py

Why: fetch_macro.py keeps the latest vintage, so a 2015 meeting would see 2026's revised payrolls, inflation
and natural rate. That is lookahead. ALFRED records each value together with the window of dates it was the
published value (realtime_start to realtime_end), so "what was known on day D" is exact.

Only the series that get revised are fetched here. Fed target, balance sheet and oil are never revised.
Output: data/macro_pit/<series>.csv.gz with columns date, realtime_start, realtime_end, value. Public FRED data.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "macro_pit"
SERIES = {
    "PCEPILFE": "Core PCE price index",
    "UNRATE": "Unemployment rate",
    "PAYEMS": "Nonfarm payrolls, thousands",
    "NROU": "CBO natural rate of unemployment",
    "NFCI": "Chicago Fed financial conditions index",
}


def vintages(sid, key):
    rows, offset = [], 0
    while True:
        r = requests.get("https://api.stlouisfed.org/fred/series/observations", timeout=90, params={
            "series_id": sid, "api_key": key, "file_type": "json", "observation_start": "2003-01-01",
            "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "limit": 100000, "offset": offset})
        j = r.json()
        if "observations" not in j:
            raise RuntimeError(f"{sid}: {j.get('error_message', r.text[:150])}")
        rows += j["observations"]
        offset += len(j["observations"])
        if offset >= j["count"] or not j["observations"]:
            return rows


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    key = (os.getenv("FRED_API_KEY") or "").strip().strip("\"'")[:32]
    if not key:
        sys.exit("No FRED_API_KEY in .env")
    OUT.mkdir(parents=True, exist_ok=True)
    for sid, desc in SERIES.items():
        df = pd.DataFrame(vintages(sid, key))[["date", "realtime_start", "realtime_end", "value"]]
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna()
        df.to_csv(OUT / f"{sid}.csv.gz", index=False)
        print(f"{sid:<9} {len(df):>7} rows, observations {df['date'].min()} to {df['date'].max()}, "
              f"first vintage {df['realtime_start'].min()}   ({desc})")


if __name__ == "__main__":
    main()
