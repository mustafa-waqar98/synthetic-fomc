"""Macro reaction function: what the economy alone says the Fed does at each meeting. A fourth view, never fed into the committee engines.

    python src/fetch_macro.py      # on the Mac, once
    python src/macro_model.py

Fitted on every FOMC meeting since 2006 (cut / hold / hike), walk forward: each meeting is predicted by a model fitted only
on EARLIER meetings, using only data that had been released by the day before. No market prices are used anywhere.

Features were fixed before looking at December (a short list, one reading of each idea, nothing added or dropped after seeing results):
  taylor_gap   Taylor-rule rate (1 + core PCE inflation + 0.5*(inflation - 2) - (unemployment - natural rate)) minus the current target
  core_gap     core PCE inflation minus 2
  u_gap        unemployment minus the CBO natural rate
  payroll3m    average monthly payroll change over 3 months (in 100k)
  nfci         Chicago Fed financial conditions index (higher is tighter)
  bs_13w       balance sheet, 13 week % change
  oil_30d      WTI, 30 day % change
  momentum     sum of target changes over the last 3 meetings, in 25bp units
Model: multinomial logistic regression, L2 penalty C=0.5, features standardized on the training window.

Point in time: the five revised series (core PCE, unemployment, payrolls, CBO natural rate, NFCI) come from ALFRED vintages as they stood the day before each
meeting (python src/fetch_macro_pit.py). NROU and NFCI vintages start in 2011; earlier meetings use the earliest vintage. The old latest-vintage run is kept
for comparison (0.582 against 0.580 log loss). Caveats: about 25 hikes in 20 years, so wide error bars; the 2026 cycle is unusual. Output: app/data/macro_model.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MAC = ROOT / "data" / "macro"
FEATS = ["taylor_gap", "core_gap", "u_gap", "payroll3m", "nfci", "bs_13w", "oil_30d", "momentum"]
C = 0.5
RSTAR = 1.0


def load(sid):
    s = pd.read_csv(MAC / f"{sid}.csv", parse_dates=["date"]).set_index("date")["value"]
    return s.sort_index()


S = {k: load(k) for k in ["DFEDTAR", "DFEDTARU", "PCEPILFE", "UNRATE", "NROU", "PAYEMS", "WALCL", "NFCI", "DCOILWTICO"]}
TARGET = pd.concat([S["DFEDTAR"][S["DFEDTAR"].index < "2008-12-16"], S["DFEDTARU"][S["DFEDTARU"].index >= "2008-12-16"]]).sort_index()
TARGET = TARGET[~TARGET.index.duplicated()]


PIT_SERIES = ["PCEPILFE", "UNRATE", "PAYEMS", "NROU", "NFCI"]      # the revised ones; see fetch_macro_pit.py
PIT = {}
for _sid in PIT_SERIES:
    _f = ROOT / "data" / "macro_pit" / f"{_sid}.csv.gz"
    if _f.exists():
        _d = pd.read_csv(_f, dtype={"realtime_end": str})
        _d["realtime_end"] = _d["realtime_end"].replace("9999-12-31", "2200-01-01")    # ALFRED's "still current"; 9999 overflows pandas
        for _c in ("date", "realtime_start", "realtime_end"):
            _d[_c] = pd.to_datetime(_d[_c])
        PIT[_sid] = _d
FALLBACK = {"n": 0}       # how often a series had no vintage yet on the meeting date and the earliest one was used


def pit_series(sid, known_on):
    """The series exactly as it stood on known_on: only observations published by then, at the values then published."""
    df, k = PIT[sid], pd.Timestamp(known_on)
    sub = df[(df["realtime_start"] <= k) & (df["realtime_end"] >= k)]
    if sub.empty:                                   # before ALFRED's first vintage of this series (NROU, NFCI: 2011)
        FALLBACK["n"] += 1
        sub = df[df["realtime_start"] == df["realtime_start"].min()]
    return sub.set_index("date")["value"].sort_index()


def at(series, d):
    s = series[series.index <= pd.Timestamp(d)]
    return float(s.iloc[-1])


def month_idx(series, last_ref):
    """Monthly series observations up to and including the reference month last_ref (a Timestamp at month start)."""
    return series[series.index <= last_ref]


def shift_month(d, k):
    d = pd.Timestamp(d)
    return (d.to_period("M") - k).to_timestamp()


def features(asof, target_level, jobs_month=None, pit=False):
    """pit=True: the five revised series are read as they stood on asof, and "latest released" replaces the
    release-timing guesses below. pit=False: latest vintage with those guesses (the earlier version of this model)."""
    asof = pd.Timestamp(asof)
    Sx = {k: (pit_series(k, asof) if pit and k in PIT_SERIES else S[k]) for k in S}
    pce_ref = shift_month(asof, 2)
    jobs_ref = jobs_month or (shift_month(asof, 1) if asof.day >= 8 else shift_month(asof, 2))
    pce = Sx["PCEPILFE"] if pit else month_idx(Sx["PCEPILFE"], pce_ref)
    infl = float((pce.iloc[-1] / pce.iloc[-13] - 1) * 100)
    u_s = Sx["UNRATE"] if pit else month_idx(Sx["UNRATE"], jobs_ref)
    u = float(u_s.iloc[-1])
    ustar = at(Sx["NROU"], asof)
    pay = Sx["PAYEMS"] if pit else month_idx(Sx["PAYEMS"], jobs_ref)
    p3 = float(pay.diff().iloc[-3:].mean() / 100)
    taylor = RSTAR + infl + 0.5 * (infl - 2) - (u - ustar)
    nf = at(Sx["NFCI"], asof - pd.Timedelta(days=6))
    w = S["WALCL"][S["WALCL"].index <= asof - pd.Timedelta(days=1)]
    bs = float((w.iloc[-1] / w.iloc[-14] - 1) * 100)
    o = S["DCOILWTICO"].dropna()
    o = o[o.index <= asof - pd.Timedelta(days=1)]
    oil = float((o.iloc[-1] / o[o.index <= o.index[-1] - pd.Timedelta(days=30)].iloc[-1] - 1) * 100)
    return {"taylor_gap": taylor - target_level, "core_gap": infl - 2, "u_gap": u - ustar, "payroll3m": p3,
            "nfci": nf, "bs_13w": bs, "oil_30d": oil}


def build_table(pit=False):
    meet = pd.to_datetime(pd.read_csv(ROOT / "data" / "events" / "fomc_release_times.csv")["decision_date"])
    rows = []
    for d in meet:
        before = at(TARGET, d - pd.Timedelta(days=1))
        after = at(TARGET, d + pd.Timedelta(days=3))
        ch = after - before
        y = 1 if ch > 0.125 else (-1 if ch < -0.125 else 0)
        try:
            f = features(d - pd.Timedelta(days=1), before, pit=pit)
        except Exception:
            continue
        rows.append({"meeting": d, "target_before": before, "change": ch, "y": y, **f})
    df = pd.DataFrame(rows)
    df = df[df["meeting"] <= pd.Timestamp("2026-11-06")].reset_index(drop=True)   # December has no outcome yet; keep it out of training
    df["momentum"] = df["change"].shift(1).rolling(3, min_periods=1).sum().fillna(0) / 0.25
    return df


def fit_predict(train, x_row):
    sc = StandardScaler().fit(train[FEATS])
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(train[FEATS]), train["y"])
    p = dict(zip(m.classes_, m.predict_proba(sc.transform(pd.DataFrame([x_row])[FEATS]))[0]))
    return {k: float(p.get(k, 0.0)) for k in (-1, 0, 1)}, m, sc


def walk_forward(df):
    """Each meeting from 2013 is predicted by a model fitted on earlier meetings only."""
    ll_m, ll_b, ll_p, rec = [], [], [], []
    for i in range(len(df)):
        d = df.loc[i, "meeting"]
        if d < pd.Timestamp("2013-01-01") or i < 40:
            continue
        tr = df.iloc[:i]
        p, _, _ = fit_predict(tr, df.loc[i, FEATS])
        freq = tr["y"].value_counts(normalize=True)
        base = {k: float(freq.get(k, 0)) * 0.98 + 0.02 / 3 for k in (-1, 0, 1)}
        prev = int(np.sign(df.loc[i - 1, "change"]))
        persist = {k: (0.8 if k == prev else 0.1) for k in (-1, 0, 1)}
        y = int(df.loc[i, "y"])
        ll_m.append(-np.log(max(p[y], 1e-6)))
        ll_b.append(-np.log(base[y]))
        ll_p.append(-np.log(persist[y]))
        rec.append({"meeting": d.strftime("%Y-%m-%d"), "y": y, "p_hike": p[1], "p_hold": p[0], "p_cut": p[-1]})
    rec_df = pd.DataFrame(rec)
    hk = rec_df[rec_df["y"] == 1]
    stats = {"n": len(rec), "log_loss_model": float(np.mean(ll_m)), "log_loss_base_rate": float(np.mean(ll_b)),
             "log_loss_repeat_last": float(np.mean(ll_p)), "avg_p_hike_on_hikes": float(hk["p_hike"].mean()),
             "avg_p_hike_on_holds": float(rec_df[rec_df["y"] == 0]["p_hike"].mean()), "n_hikes": int(len(hk))}
    return rec_df, stats


def live(df, asof, jobs_month=None):
    """December 9 forecast from data known on asof, point in time."""
    target_now = at(TARGET, asof)
    f = features(asof, target_now, jobs_month=jobs_month, pit=True)
    f["momentum"] = float(df["change"].iloc[-3:].sum() / 0.25)
    p, model, sc = fit_predict(df, f)
    return p, model, f, target_now


def main():
    df_latest, df_pit = build_table(pit=False), build_table(pit=True)
    print(f"{len(df_pit)} meetings with point-in-time features (latest-vintage table: {len(df_latest)}); "
          f"series without a vintage yet on a meeting date fell back to their earliest vintage {FALLBACK['n']} times")
    rec_l, st_l = walk_forward(df_latest)
    rec_df, st = walk_forward(df_pit)
    print(f"\nWalk-forward from 2013, log loss (lower is better):")
    print(f"  point-in-time      n={st['n']}  model {st['log_loss_model']:.3f}  base rate {st['log_loss_base_rate']:.3f}  repeat-last {st['log_loss_repeat_last']:.3f}"
          f"   P(hike) on hikes {st['avg_p_hike_on_hikes']:.0%}, on holds {st['avg_p_hike_on_holds']:.0%}")
    print(f"  latest vintage     n={st_l['n']}  model {st_l['log_loss_model']:.3f}  base rate {st_l['log_loss_base_rate']:.3f}  repeat-last {st_l['log_loss_repeat_last']:.3f}"
          f"   P(hike) on hikes {st_l['avg_p_hike_on_hikes']:.0%}, on holds {st_l['avg_p_hike_on_holds']:.0%}")
    mk = pd.read_csv(ROOT / "data" / "market_probs.csv").set_index("meeting")["hike_prob"]
    r26 = rec_df[rec_df["meeting"] >= "2026-01-01"]
    print("\n2026 meetings (actual 1=hike 0=hold): point-in-time P(hike) | latest-vintage P(hike) [market where we have it]")
    lat = rec_l.set_index("meeting")["p_hike"]
    for _, r in r26.iterrows():
        print(f"  {r['meeting']}  actual {int(r['y'])}  {r['p_hike']:.0%} | {lat.get(r['meeting'], float('nan')):.0%}" + (f"   market {mk[r['meeting']]:.0%}" if r["meeting"] in mk.index else ""))

    p6, _, f6, tn6 = live(df_pit, "2026-11-06")
    pn, model, fn, tnn = live(df_pit, "2026-11-30")
    print(f"\nDecember 9, data known Nov 6 : P(hike) {p6[1]:.0%} hold {p6[0]:.0%} cut {p6[-1]:.0%}")
    print(f"December 9, data known Nov 30: P(hike) {pn[1]:.0%} hold {pn[0]:.0%} cut {pn[-1]:.0%}   (target now {tnn:.2f})")
    print("inputs Nov 30: " + ", ".join(f"{k} {v:+.2f}" for k, v in fn.items()))
    coefs = dict(zip(FEATS, model.coef_[list(model.classes_).index(1)]))
    print("hike coefficients (standardized): " + ", ".join(f"{k} {v:+.2f}" for k, v in coefs.items()))
    global C
    sens = {}
    for c in (0.1, 0.5, 2.0):
        C = c
        sens[f"C={c}"] = fit_predict(df_pit, fn)[0][1]
    C = 0.5
    print("sensitivity of December P(hike) to the penalty: " + ", ".join(f"{k} {v:.0%}" for k, v in sens.items()))
    out = {"point_in_time": True,
           "pit_note": "Five revised series (core PCE, unemployment, payrolls, CBO natural rate, NFCI) are read as they stood the day before each meeting, "
                       "from ALFRED vintages. NROU and NFCI vintages start in 2011; earlier meetings use the earliest vintage.",
           "walk_forward": st, "walk_forward_latest_vintage": st_l,
           "meetings_2026": rec_df[rec_df["meeting"] >= "2026-01-01"].to_dict("records"),
           "december": {"p_hike": pn[1], "p_hold": pn[0], "p_cut": pn[-1], "inputs": fn, "coefficients": coefs, "sensitivity": sens,
                        "asof": "2026-11-30"},
           "december_nov6": {"p_hike": p6[1], "p_hold": p6[0], "p_cut": p6[-1], "inputs": f6, "asof": "2026-11-06"}}
    (ROOT / "app" / "data" / "macro_model.json").write_text(json.dumps(out, indent=1, default=float))
    print("\nsaved app/data/macro_model.json")


if __name__ == "__main__":
    main()
