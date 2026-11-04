"""Event variance: what does the market charge for the FOMC, and what should it cost?

    python src/event_variance.py --selftest
    python src/event_variance.py --iv1 16.2 --t1 2026-12-04 --iv2 17.9 --t2 2026-12-11 --event 2026-12-09 --asof 2026-12-02 \
                                 --probs hold=0.62,hike_25=0.34,hike_50=0.04 --scen-abs hold=60,hike_25=90,hike_50=140

Idea: treat the meeting as a jump on a known date. Total variance to an expiry T is w(T) = sigma^2 * T + J if the expiry is after the event.
With one expiry before and one after the event, the extra variance in the later one beyond ordinary diffusion is the event jump
J_market = w2 - w1 - sigma_base^2 * (T2 - T1), where sigma_base is the ordinary-day vol (here: the front vol).
Its standard deviation, sqrt(J_market), is the move the market is pricing for the event (in return units).

Model side: fair value of a straddle on the event = sum over scenarios of probability times expected absolute move.
Compare it with the market-implied one, sqrt(2/pi) * sqrt(J_market) under a normal jump. Ratio above 1: the market is cheap (buy the event);
below 1: rich (sell). A hypothesis for a trade idea, not a recommendation: check the scenario moves and fees first.
"""
import argparse
import math
from datetime import date


def yearfrac(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days / 365.0


def event_jump(iv1, t1, iv2, t2, event, asof):
    """iv in percent. t1 expires before the event, t2 after. Returns market-implied event move (stdev, percent) and the pieces."""
    T1, T2 = yearfrac(asof, t1), yearfrac(asof, t2)
    s1, s2 = iv1 / 100, iv2 / 100
    w1, w2 = s1 * s1 * T1, s2 * s2 * T2
    base = s1 * s1 * (T2 - T1)          # ordinary diffusion between the expiries at the front vol
    J = w2 - w1 - base
    return {"T1": T1, "T2": T2, "event_variance": J, "event_move_pct": 100 * math.sqrt(max(J, 0.0)),
            "event_straddle_pct": 100 * math.sqrt(2 / math.pi) * math.sqrt(max(J, 0.0))}


def event_jump_far(iv1, t1, iv2, t2, iv3, t3, asof):
    """Same idea with a third expiry after the second. The variance between t2 and t3 has no event in it, so its forward vol
    is used as the ordinary-day vol between t1 and t2. With an upward-sloping vol curve this gives a smaller event than using the front vol."""
    T1, T2, T3 = yearfrac(asof, t1), yearfrac(asof, t2), yearfrac(asof, t3)
    w1, w2, w3 = (iv1 / 100) ** 2 * T1, (iv2 / 100) ** 2 * T2, (iv3 / 100) ** 2 * T3
    fwd_var = (w3 - w2) / (T3 - T2)
    J = w2 - w1 - fwd_var * (T2 - T1)
    return {"forward_vol_pct": 100 * math.sqrt(max(fwd_var, 0.0)), "event_variance": J, "event_move_pct": 100 * math.sqrt(max(J, 0.0))}


def model_straddle(probs, scen_abs):
    """probs and scen_abs are dicts keyed by scenario; scen_abs in the same units you want back (e.g. bp)."""
    tot = sum(probs.values())
    return sum(probs[k] / tot * scen_abs[k] for k in probs)


def selftest():
    # build two vols that contain a known 1.2% event jump on top of 15% ordinary vol, and recover it
    asof, t1, t2, ev = "2026-12-02", "2026-12-04", "2026-12-11", "2026-12-09"
    T1, T2, base, jump = yearfrac(asof, t1), yearfrac(asof, t2), 0.15, 0.012
    iv1 = 100 * base
    iv2 = 100 * math.sqrt((base ** 2 * T2 + jump ** 2) / T2)
    r = event_jump(iv1, t1, iv2, t2, ev, asof)
    assert abs(r["event_move_pct"] - 1.2) < 1e-9, r
    assert abs(model_straddle({"a": 0.5, "b": 0.5}, {"a": 10, "b": 30}) - 20) < 1e-12
    print("selftest ok: recovered an event move of", round(r["event_move_pct"], 3), "% from two implied vols")


def kv(s):
    return {k: float(v) for k, v in (p.split("=") for p in s.split(","))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--iv1", type=float); ap.add_argument("--t1")
    ap.add_argument("--iv2", type=float); ap.add_argument("--t2")
    ap.add_argument("--event"); ap.add_argument("--asof")
    ap.add_argument("--probs"); ap.add_argument("--scen-abs", help="expected absolute move per scenario in bp, e.g. hold=60,hike_25=90")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    r = event_jump(a.iv1, a.t1, a.iv2, a.t2, a.event, a.asof)
    print(f"market-implied event move: {r['event_move_pct']:.2f}%  (straddle value about {r['event_straddle_pct']:.2f}% of spot)")
    if a.probs and a.scen_abs:
        m = model_straddle(kv(a.probs), kv(a.scen_abs)) / 100.0
        print(f"model straddle value: {m:.2f}%   ratio model/market: {m / r['event_straddle_pct']:.2f}  "
              f"({'market looks cheap' if m > r['event_straddle_pct'] else 'market looks rich'})")


if __name__ == "__main__":
    main()
