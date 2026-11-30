"""Fill the numbers in a data pack from FRED/ALFRED, exactly as they were known on a date.

    python src/build_pack_numbers.py --meeting 2026-10-28
    python src/build_pack_numbers.py --meeting 2026-12-09 --known-on 2026-11-03

For each economic series we ask ALFRED for the data "as of" the day before the meeting
(a point-in-time vintage), so later revisions and later releases cannot leak in. Market
series (yields, oil, S&P 500) are not revised, so the last close on or before that day is used.

Needs a free FRED API key in .env as FRED_API_KEY  (https://fred.stlouisfed.org/docs/api/api_key.html)
Output: data/packs/auto/<meeting>.md   (simulate.py reads it automatically)
"""
import argparse
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.stlouisfed.org/fred/series/observations"


def observations(series, known_on, key, start="2024-01-01", session=requests, vintage=True):
    """Observations of a series as known on a date. Returns list of (date, float).

    vintage=True asks ALFRED for the data as it stood on that date (for revised economic series).
    vintage=False is for market prices, which are never revised: plain FRED, cut off at the date.
    """
    params = {"series_id": series, "api_key": key, "file_type": "json", "observation_start": start}
    if vintage:
        params.update({"realtime_start": known_on, "realtime_end": known_on})
    else:
        params["observation_end"] = known_on
    r = session.get(API, params=params, timeout=40)
    if r.status_code != 200:
        raise RuntimeError(f"{series}: HTTP {r.status_code} {r.text[:150]}")
    out = []
    for o in r.json().get("observations", []):
        try:
            out.append((o["date"], float(o["value"])))
        except ValueError:
            pass      # missing value is '.'
    return out


def yoy(obs):
    """Newest y/y that can be computed. Returns (reference_date, value); value is None if none can.

    Walks back when the same month a year earlier is missing (the October 2025 CPI index was never
    published, so October 2026 has no y/y), so a gap does not blank the whole line.
    """
    base = dict(obs)
    for d, v in reversed(obs):
        y, m, day = d.split("-")
        b = base.get(f"{int(y) - 1}-{m}-{day}")
        if b:
            return d, (v / b - 1) * 100
    return obs[-1][0], None


def month_label(d):
    return d[:7]


def build(meeting, known_on, key, session=requests):
    lines = [f"# Numbers as known on {known_on} (first-release vintage from ALFRED, before the {meeting} meeting)", ""]

    def add(label, fn):
        try:
            lines.append(fn())
        except Exception as e:
            lines.append(f"- {label}: unavailable ({str(e)[:300]})")

    def infl(series, name):
        def f():
            o = observations(series, known_on, key, session=session)
            d, v = yoy(o)
            last, mm = o[-1][0], (o[-1][1] / o[-2][1] - 1) * 100
            out = f"- {name} y/y: {v:.1f}% (reference month {month_label(d)}); latest month {month_label(last)} {mm:+.2f}% m/m"
            if d != last:
                out += f". y/y for {month_label(last)} is unavailable: no index for the same month a year earlier"
            return out
        return f

    lines.append("## Inflation")
    add("CPI", infl("CPIAUCSL", "CPI headline"))
    add("Core CPI", infl("CPILFESL", "CPI core"))
    add("PCE", infl("PCEPI", "PCE price index"))
    add("Core PCE", infl("PCEPILFE", "PCE core"))
    add("PPI", infl("PPIFIS", "PPI final demand"))
    add("Core PPI", infl("PPIFES", "PPI final demand ex food and energy"))

    lines += ["", "## Labor"]

    def unemp():
        o = observations("UNRATE", known_on, key, session=session)
        return f"- Unemployment rate: {o[-1][1]:.1f}% ({month_label(o[-1][0])}), previous month {o[-2][1]:.1f}%"
    add("UNRATE", unemp)

    def payrolls():
        o = observations("PAYEMS", known_on, key, session=session)
        ch = [(o[i][0], o[i][1] - o[i - 1][1]) for i in range(len(o) - 3, len(o))]
        avg = sum(c for _, c in ch) / 3
        s = ", ".join(f"{month_label(d)}: {c:+,.0f}k" for d, c in ch)
        return f"- Payroll changes (vintage as known on {known_on}): {s}. 3-month average {avg:+,.0f}k"
    add("PAYEMS", payrolls)
    add("Wages", infl("CES0500000003", "Average hourly earnings, private"))

    lines += ["", "## Growth"]

    def gdp():
        o = observations("GDPC1", known_on, key, start="2023-01-01", session=session)
        g = ((o[-1][1] / o[-2][1]) ** 4 - 1) * 100
        return f"- Real GDP growth, latest quarter ({o[-1][0]}): {g:.1f}% annualized"
    add("GDP", gdp)

    lines += ["", f"## Markets (last close on or before {known_on})"]

    def market(series, name, fmt="{:.2f}"):
        def f():
            o = observations(series, known_on, key, start=(date.fromisoformat(known_on) - timedelta(days=60)).isoformat(),
                             session=session, vintage=False)
            d, v = o[-1]
            extra = ""
            if series in ("SP500", "DCOILWTICO"):
                tgt = (date.fromisoformat(d) - timedelta(days=30)).isoformat()
                prev = [x for x in o if x[0] <= tgt]
                if prev:
                    extra = f" (30 days earlier: {fmt.format(prev[-1][1])}, change {(v / prev[-1][1] - 1) * 100:+.1f}%)"
            return f"- {name}: {fmt.format(v)} on {d}{extra}"
        return f
    add("DGS2", market("DGS2", "2-year Treasury yield, %"))
    add("DGS10", market("DGS10", "10-year Treasury yield, %"))
    add("WTI", market("DCOILWTICO", "WTI crude, $/bbl"))
    add("SP500", market("SP500", "S&P 500", "{:,.0f}"))
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meeting", required=True)
    ap.add_argument("--known-on", default=None, help="default: the day before the meeting")
    args = ap.parse_args()
    known_on = args.known_on or (date.fromisoformat(args.meeting) - timedelta(days=1)).isoformat()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    key = (os.getenv("FRED_API_KEY") or "").strip().strip("\"'")[:32] or None   # FRED keys are 32 characters
    if not key:
        sys.exit("No FRED_API_KEY in .env. Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html")
    text = build(args.meeting, known_on, key)
    out = ROOT / "data" / "packs" / "auto" / f"{args.meeting}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print("saved", out)


if __name__ == "__main__":
    main()
