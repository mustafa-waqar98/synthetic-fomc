"""Nightly refresh: new speeches and data in, updated December forecast out. Run by GitHub Actions.

    python src/refresh.py                 # full run (API calls: new speech claims + one elicitation, about $0.05-0.10)
    python src/refresh.py --no-api        # free steps only (re-fit, re-simulate, re-export)

Steps
  1. download Board speeches from the last 30 days            (free)
  2. extract quote-verified claims from any new ones          (API, small)
  3. refresh point-in-time numbers from FRED as of today      (free, needs FRED_API_KEY),
     then add the newest FOMC minutes once they are public     (free, market-priced sentences removed)
  4. ask each voter's agent again, with today as the cutoff   (API, about $0.06)
  5. committee Monte Carlo (v4), 20-year model fit + v5        (free)
  6. append today's numbers to the forecast track, export the dashboard data
The registered forecasts in forecasts/ are never touched; the track shows how the call moves day by day.
A hard budget on the spend ledger stops every paid step (default $6 in total).
"""
import argparse
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = "2026-12-09"


def run(args, check=True):
    print("\n$", " ".join(args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=ROOT)
    if check and r.returncode != 0:
        print(f"step failed with code {r.returncode}; continuing with what exists", flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-api", action="store_true")
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--today", default=str(date.today()))
    args = ap.parse_args()
    today = args.today
    if today >= LIVE:
        print("The December meeting has happened; nothing to forecast. Score it with: python src/evaluate.py --meetings", LIVE)
        return

    since = (date.fromisoformat(today) - timedelta(days=30)).isoformat()
    run(["src/ingest_speeches.py", "--since", since])
    if not args.no_api:
        run(["src/extract_claims.py", "--workers", "6"])
    run(["src/build_pack_numbers.py", "--meeting", LIVE, "--known-on", today])
    run(["src/build_pack_news.py", "--meeting", LIVE, "--known-on", today])   # newest minutes, once public
    if not args.no_api:
        ok = run(["src/elicit.py", "--asof", LIVE, "--known-on", today, "--no-hedge", "--samples", "6",
                  "--budget", str(args.budget)])
        fresh = [f for f in (ROOT / "outputs" / "elicit").glob(f"{LIVE}_nohedge__*.json")
                 if json.loads(f.read_text())["meta"].get("cutoff") == today]
        if not ok or not fresh:
            sys.exit("elicitation produced no new file for today (bad API key or budget?). Stopping so a stale "
                     "forecast is not published as new.")
    # the newest elicitation (today's fingerprint) is what committee_mc picks up
    run(["src/committee_mc.py", "--asof", LIVE, "--tag", "_nohedge"])
    run(["src/ideal_points.py", "--asof", LIVE, "--cutoff", today, "--iters", "3000", "--burn", "1000"])
    run(["src/committee_v5.py", "--asof", LIVE, "--llm-tag", "_nohedge"])

    track = ROOT / "app" / "data" / "track.json"
    rows = json.loads(track.read_text()) if track.exists() else []
    rows = [r for r in rows if r["date"] != today]
    try:
        v4 = json.loads((ROOT / "outputs" / f"mc_{LIVE}_nohedge.json").read_text())["result"]
        v5 = json.loads((ROOT / "outputs" / f"mc5_{LIVE}_fused.json").read_text())["result"]
        rows.append({"date": today, "v4": v4["decision_probs"], "v5": v5["decision_probs"],
                     "v4_dissents": v4["expected_dissents"], "v5_dissents": v5["expected_dissents"],
                     "v4_dissent_rate": v4["dissent_rate"]})
        track.parent.mkdir(parents=True, exist_ok=True)
        track.write_text(json.dumps(sorted(rows, key=lambda r: r["date"]), indent=1))
    except FileNotFoundError as e:
        print("could not update the track:", e)
    run(["src/market_implied.py", "--meeting", LIVE])   # market benchmark from futures, free; failure leaves the old file
    run(["src/export_results.py"])


if __name__ == "__main__":
    main()
