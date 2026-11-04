"""Intraday test (Addendum 1 of PREREGISTRATION_events.md): do dissents predict the size of the move in the 30 minutes after the release?

    python src/event_intraday.py --synthetic          self-test on made-up minute data with a known effect
    python src/event_intraday.py --check-times        which meetings' release time disagrees with the trade-count spike (uses volume only)
    python src/event_intraday.py                      the real test, run once, after the code is frozen in git

Needs data/events/es_minutes/*.csv (from src/databento_es_minutes.py; Addendum 2) or spy_minutes (src/wrds_spy_minutes.py), data/events/fomc_release_times.csv and data/events/prices.csv (for VIX).
Nothing before the release is used as an outcome. Prices before the release only serve as the starting price of the window.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import event_study as es

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "data" / "events"
RNG = np.random.default_rng(9)
M0, M1 = 12 * 60, 15 * 60 + 50            # minute-of-day range pulled


def load_minutes(instrument):
    folder, stem = ("es_minutes", "es_minutes") if instrument == "es" else ("spy_minutes", "spy_minutes")
    files = sorted((EV / folder).glob(f"{stem}_*.csv"))
    if not files:
        raise SystemExit(f"No data/events/{folder}/*.csv. For ES run src/databento_es_minutes.py; for SPY run src/wrds_spy_minutes.py.")
    d = pd.concat([pd.read_csv(f) for f in files])
    cols = range(M0, M1)
    wide = {}
    for v in ("px", "n") + (("iid",) if "iid" in d.columns else ()):
        w = d.pivot_table(index="date", columns="mn", values=v, aggfunc="last")
        w.index = pd.to_datetime(w.index)
        wide[v] = w.reindex(columns=cols)
    iid = wide.get("iid")
    return wide["px"].ffill(axis=1), wide["n"], (iid.ffill(axis=1) if iid is not None else None)


def window(px_row, r, iid_row=None):
    """P_k = price at r + k minutes = last bar labelled r+k-1, k = 0..30. Returns (R30 in bp, RV30 in bp, signed ret30 in bp) or None.
    Windows that span a futures contract roll (instrument id changes) are dropped."""
    p = px_row.loc[r - 1: r + 29].values.astype(float)
    if len(p) != 31 or np.isnan(p).any():
        return None
    if iid_row is not None and iid_row.loc[r - 1: r + 29].nunique() != 1:
        return None
    lr = np.diff(np.log(p))
    return abs(np.log(p[-1] / p[0])) * 1e4, np.sqrt((lr ** 2).sum()) * 1e4, np.log(p[-1] / p[0]) * 1e4


def synthetic(m, cal):
    days = pd.bdate_range("2006-01-03", "2026-10-30")
    px = np.exp(np.cumsum(RNG.standard_normal((len(days), M1 - M0)) * 0.0003, axis=1))
    sc = {}
    for _, r in m.iterrows():
        sc[r["date"]] = (r["dissents"], r["hawk"], r["dove"])
    release = dict(zip(pd.to_datetime(cal["decision_date"]), cal["release_time"]))
    for k, d in enumerate(days):
        if d in sc and d in release:
            h, mm = map(int, release[d].split(":"))
            r = h * 60 + mm - M0
            ds, hw, dv = sc[d]
            noise = RNG.standard_normal(30) * 0.0003 * (1 + 0.6 * ds)
            noise += (dv - hw) * 0.0002 / 30
            base = px[k, r - 2]
            px[k, r - 1: r + 29] = base * np.exp(np.cumsum(noise))
            px[k, r + 29:] = px[k, r + 28]
    pxdf = pd.DataFrame(px * 300, index=days, columns=range(M0, M1))
    return pxdf, pd.DataFrame(1, index=days, columns=pxdf.columns)


def build(px, m, cal, vix, iid=None):
    cal = cal.assign(date=pd.to_datetime(cal["decision_date"]), r=lambda c: c["release_time"].str.slice(0, 2).astype(int) * 60 + c["release_time"].str.slice(3, 5).astype(int))
    mm = m.merge(cal[["date", "r"]], on="date", how="inner")
    meet = set(mm["date"])
    dropped = len(m) - len(mm)
    rows, short = [], 0
    idx = px.index
    for _, r in mm.iterrows():
        if r["date"] not in idx:
            short += 1
            continue
        i = idx.get_loc(r["date"])
        w = window(px.iloc[i], int(r["r"]), iid.iloc[i] if iid is not None else None)
        base = []
        for j in range(i - 1, max(i - 90, 0), -1):          # previous ordinary days, up to 60
            if idx[j] in meet:
                continue
            b = window(px.iloc[j], int(r["r"]), iid.iloc[j] if iid is not None else None)
            if b:
                base.append(b)
            if len(base) == 60:
                break
        if w is None or len(base) < 40:
            short += 1
            continue
        base = np.array(base)
        prev = vix.loc[:r["date"] - pd.Timedelta(days=1)].iloc[-1] if vix is not None else 20.0
        rows.append({"date": r["date"], "dissents": r["dissents"], "hawk": r["hawk"], "dove": r["dove"], "size": r["size"], "state": r["state"],
                     "ex_r30": w[0] - base[:, 0].mean(), "ex_rv30": w[1] - base[:, 1].mean(), "ret30": w[2], "logvix": np.log(prev)})
    return pd.DataFrame(rows), dropped, short


def tests(df):
    z = ((df["logvix"] - df["logvix"].mean()) / df["logvix"].std()).values
    out = {"n": int(len(df))}
    for key, y in (("H4", "ex_r30"), ("H5", "ex_rv30")):
        b, se = es.ols(df[y].values, np.column_stack([df["dissents"], df["size"], z]))
        out[key] = {"coef": float(b[1]), "se": float(se[1]), "t": float(b[1] / se[1]), "mean_y": float(df[y].mean())}
    b, se = es.ols(df["ret30"].values, np.column_stack([df["hawk"], df["dove"], df["size"], z]))
    out["H6"] = {"hawk_coef": float(b[1]), "hawk_t": float(b[1] / se[1]), "dove_coef": float(b[2]), "dove_t": float(b[2] / se[2])}
    return out


CANDIDATES = {"12:30": 12 * 60 + 30, "14:00": 14 * 60, "14:15": 14 * 60 + 15}


def spike_ratio(row, t):
    """Volume in the busiest of the bars labelled t-1..t+2, divided by the median bar volume in the 35 minutes before. Volume only, no prices."""
    spike = row.loc[t - 1: t + 2].max()
    base = row.loc[t - 40: t - 5].median()
    return float(spike / max(base, 1.0)) if pd.notna(spike) and pd.notna(base) else np.nan


def check_times(n, cal, meetings_df):
    """For each meeting: which candidate release time (12:30, 14:00, 14:15) has the sharpest volume spike, versus the listed one.
    status: confirmed (listed time is best, ratio >= 3), changed (another candidate is >= 3 and >= 1.5x the listed one), unclear (otherwise)."""
    cal = cal.set_index(pd.to_datetime(cal["decision_date"]))
    rows = []
    for d in meetings_df["date"]:
        if d not in n.index or d not in cal.index:
            continue
        listed = cal.loc[d, "release_time"]
        cands = CANDIDATES if d < pd.Timestamp("2013-03-01") else {"14:00": CANDIDATES["14:00"]}   # Addendum 4: 14:00 only from March 2013
        ratios = {k: spike_ratio(n.loc[d], v) for k, v in cands.items()}
        best = max(ratios, key=lambda k: -1 if np.isnan(ratios[k]) else ratios[k])
        rl, rb = ratios.get(listed, np.nan), ratios[best]
        if best == listed and rb >= 3:
            status = "confirmed"
        elif best != listed and rb >= 3 and (np.isnan(rl) or rb >= 1.5 * rl):
            status = "changed"
        else:
            status = "unclear"
        rows.append({"decision_date": d.strftime("%Y-%m-%d"), "listed": listed, "best": best, "ratio_listed": rl, "ratio_best": rb, "status": status})
    return pd.DataFrame(rows)


def apply_checked(cal):
    """Use the volume-checked release times if the file exists: 'changed' meetings take the detected time, 'unclear' ones are dropped."""
    f = EV / "release_times_checked.csv"
    if not f.exists():
        return cal
    c = pd.read_csv(f)
    c = c[c["status"] != "unclear"].copy()
    c["release_time"] = np.where(c["status"] == "changed", c["best"], c["listed"])
    return c[["decision_date", "release_time"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--check-times", action="store_true")
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--instrument", choices=["es", "spy"], default="es", help="es: Databento ES futures (default, Addendum 2); spy: WRDS TAQ")
    a = ap.parse_args()
    m = es.meetings()
    cal = pd.read_csv(EV / "fomc_release_times.csv")
    if a.synthetic:
        px, n = synthetic(m, cal)
        iid = None
        vix = None
    else:
        px, n, iid = load_minutes(a.instrument)
        pr = pd.read_csv(EV / "prices.csv", index_col=0, parse_dates=True)
        vix = pr["vix"]
    if a.check_times:
        t = check_times(n, cal, m)
        t.to_csv(EV / "release_times_checked.csv", index=False)
        print(t["status"].value_counts().to_string(), "\n")
        print("changed or unclear meetings (volume spike ratio at the listed time and at the best candidate):")
        for _, r in t[t["status"] != "confirmed"].iterrows():
            print(f"  {r['decision_date']}  listed {r['listed']} (x{r['ratio_listed']:.1f})  best {r['best']} (x{r['ratio_best']:.1f})  {r['status']}")
        print("\nsaved data/events/release_times_checked.csv. The real test uses it automatically: 'changed' takes the detected time, 'unclear' is dropped.")
        return
    if not a.synthetic:
        cal = apply_checked(cal)
    df, dropped, short = build(px, m, cal, vix, iid)
    if a.synthetic:
        df["logvix"] = RNG.normal(3, 0.3, len(df))
    full = tests(df)
    pre, post = tests(df[df["date"] < "2020-01-01"]), tests(df[df["date"] >= "2020-01-01"])
    p = {"H4": es.perm_p(df, "ex_r30", a.perms), "H5": es.perm_p(df, "ex_rv30", a.perms)}
    adj = es.holm(p)
    res = {"synthetic": a.synthetic, "meetings_used": int(len(df)), "dropped_no_calendar": dropped, "dropped_no_data": short,
           "tests": {"all": full, "pre2020": pre, "post2020": post}, "p_perm": p, "p_holm": adj}
    (ROOT / "outputs" / "events").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "events" / ("intraday_synthetic.json" if a.synthetic else "intraday.json")).write_text(json.dumps(res, indent=1, default=float))
    if not a.synthetic:
        (ROOT / "app" / "data" / "events_intraday.json").write_text(json.dumps(res, default=float))
    print(f"{'SYNTHETIC self-test' if a.synthetic else 'REAL DATA'}: {len(df)} meetings used, {dropped} not in the calendar, {short} without enough data\n")
    for label, t in (("all", full), ("2006 to 2019", pre), ("2020 onward", post)):
        print(f"[{label}, n={t['n']}]  mean excess R30 {t['H4']['mean_y']:+.1f}bp, RV30 {t['H5']['mean_y']:+.1f}bp")
        print(f"   H4 dissents -> excess R30   {t['H4']['coef']:+.2f}bp per dissent (t {t['H4']['t']:+.2f})")
        print(f"   H5 dissents -> excess RV30  {t['H5']['coef']:+.2f}bp per dissent (t {t['H5']['t']:+.2f})")
        print(f"   H6 signed return: hawkish dissent {t['H6']['hawk_coef']:+.2f}bp (t {t['H6']['hawk_t']:+.2f}), dovish {t['H6']['dove_coef']:+.2f}bp (t {t['H6']['dove_t']:+.2f})   [exploratory]")
    print(f"\npermutation p (one-sided): H4 {p['H4']:.3f}, H5 {p['H5']:.3f}   Holm: H4 {adj['H4']:.3f}, H5 {adj['H5']:.3f}")


if __name__ == "__main__":
    main()
