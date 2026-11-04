"""Event study: does the split in the Committee predict the size of the market reaction? (see PREREGISTRATION_events.md)

    python src/event_study.py              # real data from data/events/prices.csv (run src/event_data.py first)
    python src/event_study.py --synthetic  # self-test on made-up prices with a known dissent effect

Writes outputs/events/report.md and app/data/events.json.
No signed S&P return before the 2pm release is computed: only absolute moves and the VIX change (the FIN552 test is left untouched).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(5)


def meetings():
    dis = json.loads((ROOT / "app" / "data" / "dissents.json").read_text())
    ideal = json.loads((ROOT / "app" / "data" / "ideal.json").read_text())
    state = dict(zip(ideal["meetings"], ideal["committee_desired_move_steps"]))
    m = pd.DataFrame(dis)
    m["date"] = pd.to_datetime(m["meeting"])
    m["dissents"] = m["hawk"] + m["dove"] + m["other"]
    m["state"] = m["meeting"].map(state)
    m["size"] = m["move_steps"].abs()
    return m[["date", "dissents", "hawk", "dove", "state", "size", "move_steps"]]


def synthetic_prices(m):
    days = pd.bdate_range("2005-06-01", "2026-10-30")
    n = len(days)
    ev = m.set_index("date")["dissents"]
    scale = np.array([1 + 0.35 * ev.get(d, np.nan) if d in ev.index else 1.0 for d in days])
    sp_r = RNG.standard_normal(n) * 0.009 * scale
    y_r = RNG.standard_normal(n) * 0.04 * scale
    vix = 18 + np.cumsum(RNG.standard_normal(n) * 0.5) * 0.15
    vix = np.clip(vix + 6 * np.sin(np.arange(n) / 400), 10, 60)
    for k, d in enumerate(days):
        if d in ev.index:
            vix[k] = vix[k - 1] - 1.2 + 0.5 * ev[d] + RNG.standard_normal() * 0.8   # crush shrinks with dissents
    return pd.DataFrame({"vix": vix, "dgs2": 2 + np.cumsum(y_r), "dgs10": 3 + np.cumsum(y_r * 0.8),
                         "sp": 1000 * np.exp(np.cumsum(sp_r))}, index=days)


def build(prices, m):
    p = prices.copy()
    p["d_sp"] = np.log(p["sp"]).diff().abs() * 1e4
    p["d_y2"] = p["dgs2"].diff().abs() * 100
    p["d_vix"] = p["vix"].diff()
    is_meet = p.index.isin(m["date"])
    ordinary = p[["d_sp", "d_y2"]].mask(pd.Series(is_meet, index=p.index), np.nan)
    base = ordinary.rolling(60, min_periods=40).mean().shift(1)
    med = p["vix"].rolling(252, min_periods=120).median().shift(1)
    rows = []
    for _, r in m.iterrows():
        if r["date"] not in p.index:
            continue
        i = p.index.get_loc(r["date"])
        if i < 61 or i + 1 >= len(p):
            continue
        pi = p.index[i]
        rows.append({"date": pi, "dissents": r["dissents"], "hawk": r["hawk"], "dove": r["dove"], "state": r["state"], "size": r["size"],
                     "ex_sp": p["d_sp"].iloc[i] - base["d_sp"].iloc[i], "ex_y2": p["d_y2"].iloc[i] - base["d_y2"].iloc[i],
                     "d_vix": p["d_vix"].iloc[i], "logvix": np.log(p["vix"].iloc[i - 1]), "anxious": float(p["vix"].iloc[i - 1] > med.iloc[i]),
                     "m_move": r["move_steps"]})
    return pd.DataFrame(rows).dropna(subset=["ex_sp", "ex_y2", "d_vix", "state"])


def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    meat = (X * e[:, None]).T @ (X * e[:, None]) * len(y) / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(XtXi @ meat @ XtXi))
    return b, se


def perm_p(df, ycol, n=10000):
    """One-sided permutation p for the dissent coefficient, shuffling dissent counts inside VIX terciles."""
    X = lambda d: np.column_stack([d["dissents"], d["size"], (d["logvix"] - d["logvix"].mean()) / d["logvix"].std()])  # noqa: E731
    obs = ols(df[ycol].values, X(df))[0][1]
    terc = pd.qcut(df["logvix"], 3, labels=False)
    count = 0
    for _ in range(n):
        d2 = df.copy()
        for t in range(3):
            idx = d2.index[terc == t]
            d2.loc[idx, "dissents"] = RNG.permutation(d2.loc[idx, "dissents"].values)
        count += ols(df[ycol].values, X(d2))[0][1] >= obs
    return (count + 1) / (n + 1)


def run_tests(df, label):
    out = {"label": label, "n": int(len(df))}
    z = lambda c: ((df[c] - df[c].mean()) / df[c].std()).values  # noqa: E731
    base = np.column_stack([df["dissents"], df["size"], z("logvix")])
    for key, ycol, name in (("H1_y2", "ex_y2", "excess |2y move| (bp)"), ("H1_sp", "ex_sp", "excess |S&P move| (bp)"), ("H2_vix", "d_vix", "VIX change (pts)")):
        b, se = ols(df[ycol].values, base)
        out[key] = {"name": name, "coef": float(b[1]), "se": float(se[1]), "t": float(b[1] / se[1]), "mean_y": float(df[ycol].mean())}
    X3 = np.column_stack([df["dissents"], z("state"), df["dissents"] * z("state"), df["size"], z("logvix")])
    b, se = ols(df["d_vix"].values, X3)
    out["H3_vix"] = {"name": "VIX change, dissents x desired move", "coef": float(b[3]), "se": float(se[3]), "t": float(b[3] / se[3])}
    return out


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    adj, run = {}, 0.0
    for k, name in enumerate(order):
        run = max(run, min(1, (len(order) - k) * pvals[name]))
        adj[name] = run
    return adj


def scenarios(df):
    """Average excess move by decision and by dissent bucket, for the straddle valuation."""
    d = df.copy()
    d["decision"] = np.where(d["m_move"] > 0, "hike", np.where(d["m_move"] < 0, "cut", "hold"))
    d["bucket"] = d["dissents"].clip(upper=2).astype(int).astype(str).replace({"2": "2+"})
    out = {}
    for (dec, bk), g in d.groupby(["decision", "bucket"]):
        if len(g) >= 3:
            out[f"{dec}|{bk}"] = {"n": int(len(g)), "abs_sp": float(g["ex_sp"].mean()), "abs_y2": float(g["ex_y2"].mean()), "d_vix": float(g["d_vix"].mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--perms", type=int, default=10000)
    args = ap.parse_args()
    m = meetings()
    if args.synthetic:
        prices = synthetic_prices(m)
    else:
        f = ROOT / "data" / "events" / "prices.csv"
        if not f.exists():
            raise SystemExit("Run python src/event_data.py first (needs the internet and FRED_API_KEY).")
        prices = pd.read_csv(f, index_col=0, parse_dates=True)
    df = build(prices, m)
    full = run_tests(df, "all meetings")
    pre = run_tests(df[df["date"] < "2020-01-01"], "2006 to 2019")
    post = run_tests(df[df["date"] >= "2020-01-01"], "2020 onward")
    p = {"H1_y2": perm_p(df, "ex_y2", args.perms), "H1_sp": perm_p(df, "ex_sp", args.perms)}
    from scipy.stats import norm
    pv = {"H1_y2": p["H1_y2"], "H1_sp": p["H1_sp"], "H2_vix": float(norm.sf(full["H2_vix"]["t"])), "H3_vix": float(norm.sf(full["H3_vix"]["t"]))}
    adj = holm(pv)
    sc = scenarios(df)
    res = {"synthetic": args.synthetic, "meetings_used": int(len(df)), "tests": [full, pre, post], "p_one_sided": pv, "p_holm": adj, "scenarios": sc}
    (ROOT / "outputs" / "events").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "events" / ("report_synthetic.json" if args.synthetic else "report.json")).write_text(json.dumps(res, indent=1, default=float))
    if not args.synthetic:
        (ROOT / "app" / "data" / "events.json").write_text(json.dumps(res, default=float))
    print(f"{'SYNTHETIC self-test' if args.synthetic else 'REAL DATA'}: {len(df)} meetings used\n")
    for t in (full, pre, post):
        print(f"[{t['label']}, n={t['n']}]")
        for k in ("H1_y2", "H1_sp", "H2_vix", "H3_vix"):
            r = t[k]
            print(f"  {k:7} {r['name']:36} coef {r['coef']:+.3f}  (t {r['t']:+.2f})")
    print("\none-sided p (H2, H3 use a normal approximation; H1 are permutation p) and Holm-adjusted:")
    for k in pv:
        print(f"  {k:7} p {pv[k]:.3f}   Holm {adj[k]:.3f}")
    print("\nscenario moves (decision|dissents): n, excess |S&P| bp, excess |2y| bp, VIX change")
    for k, v in sorted(sc.items()):
        print(f"  {k:10} n={v['n']:3}  {v['abs_sp']:+6.1f}  {v['abs_y2']:+5.1f}  {v['d_vix']:+5.2f}")


if __name__ == "__main__":
    main()
