"""Market-implied FOMC probabilities, derived from fed funds futures and the effective rate. Public data only.

    python src/market_implied.py --meeting 2026-12-09          # writes app/data/market_track.json

Why this exists: the market benchmark used to be a few numbers typed in from a terminal. This
derives it from two public series so every number can be reproduced and explained on a desk:

  1. CME 30-day fed funds futures settle at 100 minus the average effective fed funds rate (EFFR)
     over the contract month. Source: Yahoo Finance contract tickers ZQ<month code><yy>.CBT.
  2. The effective rate before the meeting. Source: FRED series DFF.

The standard conversion (the one CME FedWatch uses in spirit):
  - A meeting decided on day d of a month with N days leaves the old rate in force for d days and the
    new rate for N - d days. The month's average is  R = (d * r0 + (N - d) * r1) / N, so
    r1 = (R * N - d * r0) / (N - d), and the expected change is r1 - r0.
  - If few days remain after the meeting (N - d < 7) the meeting-month contract barely moves with the
    decision, so use the next month's contract, provided no meeting falls in that month. Then r1 = that rate.
  - The expected change is spread over the two nearest 25bp outcomes (for example 26.4bp is 94.4% for a
    25bp hike and 5.6% for 50bp). This is a convention, not a measurement: the futures give one number,
    the expected change, not a distribution.

Checks against numbers read from Bloomberg WIRP by hand are written into the output ("validation").
Limits: a futures-implied probability includes a small risk premium and ignores the EFFR-to-target
spread drifting; Yahoo carries a contract's history only while it is listed, so past meetings can only be
checked where the contract still exists. Raw prices are not stored in the repo, only the derived series.
"""
import argparse
import calendar
import csv
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_fed as fed

ROOT = fed.ROOT
OUT = ROOT / "app" / "data" / "market_track.json"
CODES = "FGHJKMNQUVXZ"
HEAD = {"User-Agent": "Mozilla/5.0"}


def ticker(year, month):
    return f"ZQ{CODES[month - 1]}{str(year)[2:]}.CBT"


def yahoo(tk):
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?range=2y&interval=1d", headers=HEAD, timeout=30)
    res = r.json()["chart"]["result"]
    if not res:
        return {}
    j = res[0]
    return {datetime.fromtimestamp(t, timezone.utc).date().isoformat(): v
            for t, v in zip(j["timestamp"], j["indicators"]["quote"][0]["close"]) if v is not None}


def effective_rate(key, start):
    r = requests.get("https://api.stlouisfed.org/fred/series/observations", timeout=30,
                     params=dict(series_id="DFF", api_key=key, file_type="json", observation_start=start))
    return {o["date"]: float(o["value"]) for o in r.json()["observations"] if o["value"] != "."}


def asof(series, day):
    """Latest value on or before `day`."""
    ks = [k for k in series if k <= day]
    return series[max(ks)] if ks else None


def ladder(change_bp):
    """Spread an expected change over the two nearest 25bp outcomes, capped at 50bp either way."""
    sign = 1 if change_bp >= 0 else -1
    c = abs(change_bp)
    k = min(int(c // 25), 2)
    f = 0.0 if k >= 2 else (c - 25 * k) / 25
    steps = {k: 1 - f, k + 1: f} if k < 2 else {2: 1.0}
    p = {"hold": 0.0, "hike_25": 0.0, "hike_50": 0.0, "cut_25": 0.0, "cut_50": 0.0}
    name = {0: "hold", 1: "hike_25" if sign > 0 else "cut_25", 2: "hike_50" if sign > 0 else "cut_50"}
    for n, w in steps.items():
        if n <= 2:
            p[name[n]] += w
    return p


def pick_contract(meeting):
    d = date.fromisoformat(meeting)
    n = calendar.monthrange(d.year, d.month)[1]
    ny, nm = (d.year + (d.month == 12), d.month % 12 + 1)
    next_has_meeting = any(m[:7] == f"{ny}-{nm:02d}" for m in fed.MEETINGS + [meeting])
    if n - d.day < 7 and not next_has_meeting:
        return ticker(ny, nm), "next"
    return ticker(d.year, d.month), "same"


def implied(meeting, day, price, r0):
    d = date.fromisoformat(meeting)
    n = calendar.monthrange(d.year, d.month)[1]
    _, which = pick_contract(meeting)
    rate = 100 - price
    r1 = rate if which == "next" else (rate * n - d.day * r0) / (n - d.day)
    bp = 100 * (r1 - r0)
    p = ladder(bp)
    p["expected_bp"] = round(bp, 2)
    p["p_hike"] = p["hike_25"] + p["hike_50"]
    return p


def series(meeting, key, since):
    tk, _ = pick_contract(meeting)
    px, dff = yahoo(tk), effective_rate(key, "2025-01-01")
    rows = []
    for day in sorted(px):
        if since <= day < meeting:
            r0 = asof(dff, day)
            if r0 is None:
                continue
            row = implied(meeting, day, px[day], r0)
            rows.append({"date": day, **{k: round(v, 4) for k, v in row.items()}})
    return tk, rows


def validation(key):
    """Reproduce the hike probabilities that were typed in from Bloomberg WIRP, where the contract still exists."""
    out = []
    dff = effective_rate(key, "2025-01-01")
    with open(ROOT / "data" / "market_probs.csv", newline="") as f:
        for r in csv.DictReader(f):
            m = r["meeting"]
            tk, _ = pick_contract(m)
            try:
                px = yahoo(tk)
            except Exception:
                px = {}
            day = (date.fromisoformat(m).toordinal() - 1)
            day = date.fromordinal(day).isoformat()
            if day not in px:
                out.append({"meeting": m, "wirp": float(r["hike_prob"]), "derived": None, "note": f"{tk} not available on Yahoo for {day}"})
                continue
            p = implied(m, day, px[day], asof(dff, day))
            out.append({"meeting": m, "pricing_date": day, "wirp": float(r["hike_prob"]), "derived": round(p["p_hike"], 4),
                        "expected_bp": p["expected_bp"], "contract": tk})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meeting", required=True)
    ap.add_argument("--since", default="2026-10-29", help="first pricing date to include (the day after the last meeting)")
    args = ap.parse_args()
    from dotenv import load_dotenv
    import os
    load_dotenv(ROOT / ".env", override=True)   # a stale FRED_API_KEY in the shell would otherwise win
    key = os.getenv("FRED_API_KEY")
    if not key:
        sys.exit("No FRED_API_KEY")
    tk, rows = series(args.meeting, key, args.since)
    if not rows:
        sys.exit(f"no prices for {tk}; leaving the existing file alone")
    OUT.write_text(json.dumps({
        "meeting": args.meeting, "contract": tk,
        "method": "CME 30-day fed funds futures (Yahoo ZQ contract) and FRED DFF; expected change spread over the two nearest 25bp outcomes",
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "rows": rows, "validation": validation(key)}, indent=1))
    last = rows[-1]
    print(f"{tk}: {len(rows)} days to {last['date']}; latest expected change {last['expected_bp']}bp, "
          f"P(25bp hike) {last['hike_25']:.1%}, P(50bp) {last['hike_50']:.1%}")


if __name__ == "__main__":
    main()
