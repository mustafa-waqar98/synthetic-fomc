"""Download daily closes for the event study into data/events/prices.csv.   Run on your Mac (needs the internet).

    python src/event_data.py

Series: VIX, 2-year and 10-year Treasury yields (FRED, needs FRED_API_KEY in .env) and the S&P 500 (Stooq, then Yahoo).
If you would rather use Bloomberg, put a file data/events/sp500_bbg.csv with columns date,close and it is used instead of Stooq/Yahoo.
"""
import io
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "events"


def fred(series, key):
    r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                     params={"series_id": series, "api_key": key, "file_type": "json", "observation_start": "2005-06-01"}, timeout=60)
    r.raise_for_status()
    s = pd.DataFrame(r.json()["observations"])
    s["value"] = pd.to_numeric(s["value"], errors="coerce")
    return s.set_index(pd.to_datetime(s["date"]))["value"].rename(series)


def sp500():
    manual = OUT / "sp500_bbg.csv"
    if manual.exists():
        d = pd.read_csv(manual)
        return d.set_index(pd.to_datetime(d["date"]))["close"].rename("sp")
    try:
        r = requests.get("https://stooq.com/q/d/l/?s=%5Espx&i=d", timeout=60)
        d = pd.read_csv(io.StringIO(r.text))
        if "Close" in d.columns and len(d) > 1000:
            return d.set_index(pd.to_datetime(d["Date"]))["Close"].rename("sp")
        print("Stooq did not return data; trying Yahoo")
    except Exception as e:
        print("Stooq failed:", e)
    import yfinance as yf   # pip install yfinance
    h = yf.download("^GSPC", start="2005-06-01", progress=False, auto_adjust=False)
    close = h["Close"].squeeze()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.rename("sp")


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key = os.getenv("FRED_API_KEY")
    if not key:
        sys.exit("No FRED_API_KEY in .env")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([fred("VIXCLS", key).rename("vix"), fred("DGS2", key).rename("dgs2"), fred("DGS10", key).rename("dgs10"), sp500()], axis=1)
    df = df.dropna(subset=["vix", "dgs2", "sp"]).sort_index()
    df.index.name = "date"
    df.to_csv(OUT / "prices.csv")
    print(f"saved data/events/prices.csv: {len(df)} days, {df.index[0].date()} to {df.index[-1].date()}")
    print(df.tail(3))


if __name__ == "__main__":
    main()
