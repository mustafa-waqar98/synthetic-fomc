"""Download public macro series from FRED into data/macro/ for the macro reaction-function model.   Run on your Mac.

    python src/fetch_macro.py

Needs FRED_API_KEY in .env (same key the other scripts use). Public FRED data only, so these files are fine to commit.
Latest vintage, not point in time: revisions to inflation are small, payroll revisions are larger, and the model says so.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "macro"
SERIES = {
    "DFEDTARU": "Fed funds target, upper bound (2008 on)",
    "DFEDTAR": "Fed funds target (before Dec 2008)",
    "PCEPILFE": "Core PCE price index",
    "PCEPI": "PCE price index",
    "CPILFESL": "Core CPI",
    "CPIAUCSL": "CPI",
    "UNRATE": "Unemployment rate",
    "NROU": "CBO natural rate of unemployment",
    "PAYEMS": "Nonfarm payrolls, thousands",
    "WALCL": "Fed balance sheet, total assets",
    "NFCI": "Chicago Fed financial conditions index",
    "DCOILWTICO": "WTI crude",
    "T5YIE": "5-year breakeven inflation",
    "GDPC1": "Real GDP",
}


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)   # .env wins over any old key exported in the shell
    key = (os.getenv("FRED_API_KEY") or "").strip().strip("\"'")[:32]
    if not key:
        sys.exit("No FRED_API_KEY in .env")
    OUT.mkdir(parents=True, exist_ok=True)
    for sid, desc in SERIES.items():
        r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                         params={"series_id": sid, "api_key": key, "file_type": "json", "observation_start": "2004-01-01"}, timeout=60)
        if r.status_code != 200:
            print(f"{sid:<11} FAILED {r.status_code} {r.text[:140]}")
            continue
        s = pd.DataFrame(r.json()["observations"])[["date", "value"]]
        s["value"] = pd.to_numeric(s["value"], errors="coerce")
        s = s.dropna()
        s.to_csv(OUT / f"{sid}.csv", index=False)
        print(f"{sid:<11} {len(s):>6} rows, last {s['date'].iloc[-1]} = {s['value'].iloc[-1]}   ({desc})")
    print("\nDone. Now: git add data/macro && git commit -m 'macro series' && git pull --rebase --autostash && git push")


if __name__ == "__main__":
    main()
