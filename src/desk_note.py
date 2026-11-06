"""Build the desk note: model vs market for the December meeting, in one place.

    python src/desk_note.py

Reads the registered forecasts (app/data/forecasts.json), the event scenarios (app/data/events.json) and, if you made it,
data/desk_inputs.json (copy data/desk_inputs.example.json and fill in the Bloomberg numbers). Writes app/data/desk_note.json,
which the dashboard shows on its first tab. Without the Bloomberg numbers the note still builds, with the market parts marked as waiting.

Event move, model side: the expected absolute S&P move on decision day is the ordinary-day move plus the excess move seen for that
outcome in 2010-2026 (hold, hike, cut), weighted by the model's probabilities. That is turned into an extra variance and compared with the
extra variance in the later SPX expiry (see event_variance.py). The scenario moves rest on few meetings (cuts especially), so the
comparison is only called rich or cheap when the gap is large.
"""
import json
import math
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_variance import event_jump, event_jump_far   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "app" / "data"
OUTCOMES = ["cut_50", "cut_25", "hold", "hike_25", "hike_50"]
GAP_FLAG = 0.10          # percentage points of probability that count as a real disagreement
BAND = 0.25              # event-move ratio must be outside 1 +/- this to be called rich or cheap
WIDTH_BP = 25


def load(name):
    return json.loads((DATA / name).read_text())


def scenario_excess_bp(events):
    """Mean excess absolute S&P move in bp for hold, hike and cut, pooled over dissent buckets (dissents did not matter) and weighted by n."""
    acc = {"hold": [0.0, 0], "hike": [0.0, 0], "cut": [0.0, 0]}
    for key, v in events["scenarios"].items():
        kind = key.split("|")[0]
        if kind in acc and v.get("abs_sp") is not None:
            acc[kind][0] += v["abs_sp"] * v["n"]
            acc[kind][1] += v["n"]
    return {k: (max(s / n, 0.0) if n else 0.0) for k, (s, n) in acc.items()}, {k: n for k, (_, n) in acc.items()}


def model_event_move(probs, iv_front, excess_bp):
    """Model-implied extra variance on decision day and its stdev, in percent."""
    b = iv_front / 100 / math.sqrt(252)                 # ordinary daily stdev
    b_abs = math.sqrt(2 / math.pi) * b                  # ordinary expected absolute move
    kind_of = {"cut_50": "cut", "cut_25": "cut", "hold": "hold", "hike_25": "hike", "hike_50": "hike"}
    e_abs = sum(probs[o] * (b_abs + excess_bp[kind_of[o]] / 1e4) for o in OUTCOMES)
    J = max((math.pi / 2) * e_abs ** 2 - b ** 2, 0.0)
    return {"event_variance": J, "event_move_pct": 100 * math.sqrt(J), "expected_abs_move_bp": 1e4 * e_abs}


def clean_probs(d):
    return {o: float(d.get(o, 0.0)) for o in OUTCOMES}


def build():
    fc = load("forecasts.json")
    ev = load("events.json")
    v4 = clean_probs(fc["2026-12-09"]["result"]["decision_probs"])
    v5 = clean_probs(fc["2026-12-09_v5b"]["fused"]["result"]["decision_probs"])
    e4 = fc["2026-12-09"]["result"]["expected_dissents"]
    e5 = fc["2026-12-09_v5b"]["fused"]["result"]["expected_dissents"]
    note = {
        "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "cutoff": fc["2026-12-09"]["meta"]["cutoff"],
        "model": {"v4": v4, "v5": v5, "expected_dissents": {"v4": e4, "v5": e5}},
        "market": None, "gap": None, "hike_spread": None, "event_vol": None, "flags": [], "caveats": [],
    }
    inp_path = ROOT / "data" / "desk_inputs.json"
    inp = json.loads(inp_path.read_text()) if inp_path.exists() else {}
    w = inp.get("wirp_december") or {}
    if all(w.get(o) is not None for o in OUTCOMES):
        tot = sum(w[o] for o in OUTCOMES)
        mk = {o: w[o] / tot for o in OUTCOMES}          # accepts percent or fractions
        note["market"] = mk
        note["gap"] = {"v4": {o: v4[o] - mk[o] for o in OUTCOMES}, "v5": {o: v5[o] - mk[o] for o in OUTCOMES}}
        ph = lambda p: p["hike_25"] + p["hike_50"]
        g4, g5 = ph(v4) - ph(mk), ph(v5) - ph(mk)
        note["hike_spread"] = {"width_bp": WIDTH_BP, "market_p_hike": ph(mk), "v4_edge_bp": g4 * WIDTH_BP, "v5_edge_bp": g5 * WIDTH_BP}
        if abs(g4) >= GAP_FLAG and abs(g5) >= GAP_FLAG and g4 * g5 > 0:
            note["flags"].append(f"Both engines put the chance of a hike {'above' if g4 > 0 else 'below'} the market by at least {GAP_FLAG:.0%}.")
        elif abs(g4 - g5) >= GAP_FLAG:
            note["flags"].append("The two engines disagree with each other about a hike by at least 10 points, so any gap to the market is not a clean signal.")
    s = inp.get("spx") or {}
    if all(s.get(k) is not None for k in ("iv_front", "iv_back")) and inp.get("asof"):
        mkt = event_jump(s["iv_front"], s["expiry_front"], s["iv_back"], s["expiry_back"], inp["event_date"], inp["asof"])
        excess, n = scenario_excess_bp(ev)
        out = {"asof": inp["asof"], "market_move_pct": mkt["event_move_pct"], "market_straddle_pct": mkt["event_straddle_pct"],
               "market_move_low_pct": mkt["event_move_pct"], "scenario_excess_bp": excess, "scenario_n": n,
               "expiries": [s["expiry_front"], s["expiry_back"]]}
        if s.get("iv_far") is not None:
            far = event_jump_far(s["iv_front"], s["expiry_front"], s["iv_back"], s["expiry_back"], s["iv_far"], s["expiry_far"], inp["asof"])
            out["market_move_low_pct"] = min(far["event_move_pct"], mkt["event_move_pct"])
            out["market_move_pct"] = max(far["event_move_pct"], mkt["event_move_pct"])
            out["forward_vol_pct"] = far["forward_vol_pct"]
            out["expiries"].append(s["expiry_far"])
        for name, p in (("v4", v4), ("v5", v5)):
            m = model_event_move(p, s["iv_front"], excess)
            out[name] = {"model_move_pct": m["event_move_pct"],
                         "ratio": (m["event_move_pct"] / mkt["event_move_pct"]) if mkt["event_move_pct"] > 0 else None}
        hi, lo = out["market_move_pct"], out["market_move_low_pct"]
        mv = [out["v4"]["model_move_pct"], out["v5"]["model_move_pct"]]
        if all(x < lo * (1 - BAND) for x in mv):
            out["read"] = "market looks rich"
        elif all(x > hi * (1 + BAND) for x in mv):
            out["read"] = "market looks cheap"
        else:
            out["read"] = "no clear gap"
        note["event_vol"] = out
    mv = {"cut_50": -2, "cut_25": -1, "hold": 0, "hike_25": 1, "hike_50": 2}
    eh = lambda p: sum(p[k] * mv[k] for k in mv)
    h5 = fc["2026-12-09_v5b"]
    note["expected_hikes"] = {"v4": eh(v4), "v5_fused": eh(v5), "v5_llm_only": eh(clean_probs(h5["llm"]["result"]["decision_probs"])),
                              "v5_history_only": eh(clean_probs(h5["history"]["result"]["decision_probs"])),
                              "market": eh(note["market"]) if note["market"] else None}
    hv = ROOT / "data" / "human_view.json"
    if hv.exists():                       # the analyst's own registered view, shown next to the engines (never fed into them)
        h = json.loads(hv.read_text())
        entry = {"name": h.get("name", "Analyst"), "registered": h.get("registered"), "source": h.get("source"), "call": h.get("call"), "url": h.get("url"), "note": h.get("note"), "call_registered": h.get("call_registered")}
        if h.get("probs"):
            hp = clean_probs(h["probs"])
            entry["probs"] = hp
            entry["expected_hikes"] = eh(hp)
            note["expected_hikes"]["human"] = eh(hp)
        note["human"] = entry
    if inp.get("vix") is not None:
        note["vix"] = inp["vix"]
    if inp.get("vix_percentile"):
        note["vix_percentile"] = inp["vix_percentile"]
    if inp.get("vix9d") is not None:
        note["vix9d"] = inp["vix9d"]
    if inp.get("move_index") is not None:
        note["move_index"] = inp["move_index"]
    if abs(e4 - e5) >= 0.5:
        note["flags"].append(f"The engines disagree on dissents: v4 expects {e4:.1f}, v5 expects {e5:.1f}. Treat the dissent view as uncertain.")
    note["caveats"] = [
        "The history-only model says about an 80% chance of a hike at every meeting this year, including the July and October holds, so it has no signal of its own. Where it lands near the market is not evidence for the market.",
        "Dissent counts did not predict the market reaction in the daily or the intraday test, so the event view uses the decision outcome, not the vote split.",
        "The window between the expiries holds more than the FOMC: with these expiries it also covers the December jobs report and CPI. Closer-in weekly expiries (Dec 8 and 10) would isolate the meeting once they are listed.",
        "Scenario moves come from few meetings, and only a handful of cuts, so the event comparison is rough.",
        "The market beat the model on past decisions, mostly in September, so a gap to WIRP is a question to check, not a trade.",
        "The model side comes from average realized moves, and markets usually charge more than realized moves (a variance premium). So a 'rich' read is the default, not a finding, until we have a history of implied event moves to calibrate against.",
        "Illustrative only: ignores bid/ask, contract mechanics and intermeeting moves. Not a recommendation.",
    ]
    return note


def main():
    note = build()
    (DATA / "desk_note.json").write_text(json.dumps(note, indent=1))
    print("wrote app/data/desk_note.json")
    print("market inputs:", "yes" if note["market"] else "waiting for WIRP", "| event vol:", "yes" if note["event_vol"] else "waiting for SPX vols")
    if note["event_vol"]:
        e = note["event_vol"]
        print(f"event move: market {e['market_move_low_pct']:.2f} to {e['market_move_pct']:.2f}%  model v4 {e['v4']['model_move_pct']:.2f}%  v5 {e['v5']['model_move_pct']:.2f}%  -> {e['read']}")
    for f in note["flags"]:
        print("flag:", f)


if __name__ == "__main__":
    main()
