"""A Bayesian hawk-dove model of every FOMC member since 2006 (Martin-Quinn style), fitted by Gibbs sampling.

    python src/ideal_points.py --asof 2026-10-28            # fit with data known before that meeting
    python src/ideal_points.py --asof 2026-12-09 --cutoff 2026-11-03
    python src/ideal_points.py --synthetic                  # fit simulated data with known answers

The idea in one paragraph
  Every member i has a hawkishness theta_i(t) that drifts slowly from meeting to meeting (a random
  walk). Every meeting t has a location kappa_t: where the Committee's adopted policy sits on the
  same scale. kappa moves when the Committee hikes or cuts (by gamma per 25bp) plus a shock for
  everything else (QE, guidance). What a member wants relative to the adopted decision is
      z_it = theta_i(t) - kappa_t + e_it,   e ~ N(0, 1)
  We never see z directly. We see noisy, partial pings of it:
    - the transcript (2006-2020): what they argued in the room, scored -2..+2, which says which
      band z fell in (cutpoints -1.5, -0.5, 0.5, 1.5);
    - the vote: a member dissents (hawkish) only if z > tau_i, (dovish) if z < -tau_i, and
      otherwise votes yes. tau_i is that member's DISSENT THRESHOLD, estimated from their record,
      with members' thresholds drawn from a common distribution (partial pooling), so a new member
      with a short record borrows strength from the other 60-odd members since 2006;
    - speeches: each document's stance scores (policy bias, inflation concern, labor concern) are
      noisy linear readings of theta_i(t) - kappa_{t-1}, the move they want from the status quo,
      with loadings and noise levels estimated from the data.
  Gibbs sampling alternates: draw every z given the rest (truncated normals), draw every member's
  whole theta path and the kappa path given the z's (Kalman filter + backward sampling), draw the
  thresholds, loadings, gamma and the volatilities. After burn-in the draws are the posterior.

Output: outputs/ideal/<asof>.npz (posterior draws) and outputs/ideal/<asof>_summary.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import truncnorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_profiles as bp  # noqa: E402

ROOT = bp.ROOT
CENTER = False   # re-centering members each sweep inflated the drift estimate in the synthetic test, so it is off
ERA_SPLIT = "2025-01-01"   # dissent norms are allowed to shift for the current committee (2025 onward)
S2GAP = 0.25     # noise (variance) in how far a named-size dissent sits from gamma * gap
CUTS = np.array([-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf])
SPEECH_DIMS = ["policy_bias", "inflation_concern", "labor_concern"]


# ----------------------------------------------------------------------------- data

def last(name):
    toks = [t for t in re.sub(r",.*$", "", name).replace("Jr.", "").split() if t]
    return toks[-1].lower().strip(".") if toks else name.lower()


def direction(pref, expl=""):
    import ingest_history as ih
    return ih.direction(pref or "", expl or "")


def rate_move(text):
    """Policy rate change in 25bp steps read from a statement; 0 if none found."""
    t = re.sub(r"\s+", " ", text)
    m = re.search(r"decided to (raise|lower|increase|reduce|decrease|maintain|leave|keep)", t)
    if not m or m.group(1) in ("maintain", "leave", "keep"):
        return 0.0
    sign = 1 if m.group(1) in ("raise", "increase") else -1
    seg = t[m.start(): m.start() + 300]
    bpm = re.search(r"(\d+)\s*basis points?", seg)
    if bpm:
        return sign * int(bpm.group(1)) / 25
    for frac, steps in (("3/4", 3), ("1/2", 2), ("1/4", 1)):
        if f"{frac} percentage point" in seg:
            return sign * steps
    if re.search(r"\b1 percentage point|one percentage point", seg):
        return sign * 4
    if re.search(r"to 0 to 1/4|0 to 1/4 percent", seg):
        return sign * 4
    return float(sign)


def preferred_move(pref):
    """Rate move a dissenter said they preferred, in 25bp steps; None if it is not about the rate."""
    t = re.sub(r"\s+", " ", (pref or "").lower())
    if not t or not re.search(r"federal funds|target range|target for the|basis points|percentage point|rate", t):
        return None
    if re.search(r"\b(maintain|leave|keep|no change|unchanged)\b", t) and not re.search(r"\b(raise|lower|increase|reduce|cut)\b", t):
        return 0.0
    m = re.search(r"\b(raise|increase|lower|reduce|cut|decrease)\b", t)
    if not m:
        return None
    sign = 1 if m.group(1) in ("raise", "increase") else -1
    seg = t[m.start(): m.start() + 200]
    b = re.search(r"(\d+)\s*basis points?", seg)
    if b:
        return sign * int(b.group(1)) / 25
    for frac, n in (("3/4", 3), ("1/2", 2), ("1/4", 1)):
        if frac in seg:
            return float(sign * n)
    return float(sign)


def load_votes():
    out = {}
    long = ROOT / "corpus" / "history" / "votes_long.json"
    if long.exists():
        out.update(json.loads(long.read_text()))
    recent = ROOT / "corpus" / "votes.json"
    if recent.exists():
        for d, v in json.loads(recent.read_text()).items():
            if d not in out:
                out[d] = v
    for v in out.values():
        for a in v["against"]:
            if "direction" not in a or a["direction"] == "unclear":
                a["direction"] = a.get("direction") if a.get("direction_source") == "model" else direction(a.get("preferred", ""), a.get("explanation", ""))
    return out


def statement_text(d):
    for f in (ROOT / "corpus" / "history" / "statements" / f"{d}.txt", ROOT / "corpus" / "statements" / f"{d}.txt"):
        if f.exists():
            return f.read_text(encoding="utf-8")
    return ""


def build_data(asof, cutoff):
    """Everything known on `cutoff`, arranged on the meeting grid (all meetings before asof, then asof)."""
    votes = load_votes()
    meetings = sorted(d for d in votes if d < asof and d <= cutoff) + [asof]
    T = len(meetings)
    idx = {d: i for i, d in enumerate(meetings)}
    dr = np.array([rate_move(statement_text(d)) for d in meetings[:-1]] + [0.0])

    obs = []        # (member, t, tlo, thi, vote) vote: 0 yes, 1 hawk dissent, -1 dove dissent, None unknown
    members = set()
    trans = {}
    tdir = ROOT / "profiles" / "transcript_stances"
    for f in sorted(tdir.glob("*.json")) if tdir.exists() else []:
        d = f.stem
        if d in idx and d <= cutoff and d < asof:
            for who, r in json.loads(f.read_text()).items():
                trans[(who, d)] = r["stance"]
    keys = set(trans)
    for d, v in votes.items():
        if d not in idx or d >= asof or d > cutoff:
            continue
        for n in v["for"]:
            keys.add((last(n), d))
        for a in v["against"]:
            keys.add((last(a["name"]), d))
    vote_of, gap = {}, {}
    for d, v in votes.items():
        for n in v["for"]:
            vote_of[(last(n), d)] = 0
        for a in v["against"]:
            vote_of[(last(a["name"]), d)] = {"hawk": 1, "dove": -1}.get(a.get("direction"), None)
            pm = preferred_move(a.get("preferred", ""))
            if pm is not None and d in idx:
                k = pm - dr[idx[d]]
                # keep only gaps consistent with the labelled direction
                if k != 0 and np.sign(k) == {"hawk": 1, "dove": -1}.get(a.get("direction"), 0):
                    gap[(last(a["name"]), d)] = k
    for who, d in sorted(keys):
        s = trans.get((who, d))
        tlo, thi = (CUTS[s + 2], CUTS[s + 3]) if s is not None else (-np.inf, np.inf)
        vote = vote_of.get((who, d), "missing")
        if vote == "missing":
            vote = None if s is not None else "skip"
        if vote == "skip":
            continue
        if vote is None and s is None:
            continue
        obs.append((who, idx[d], tlo, thi, vote, gap.get((who, d), np.nan)))
        members.add(who)

    speech = []     # (member, t, dim, value)
    cdir = ROOT / "profiles" / "claims"
    for mdir in sorted(cdir.glob("*")) if cdir.exists() else []:
        for f in mdir.glob("*.json"):
            doc = json.loads(f.read_text(encoding="utf-8"))
            if not doc.get("complete") or doc["date"] > cutoff or doc["date"] >= asof:
                continue
            nxt = next((i for i, d in enumerate(meetings) if d > doc["date"]), None)
            if nxt is None or nxt == 0:
                continue
            for k, dim in enumerate(SPEECH_DIMS):
                vals = [c["stance"] for c in doc["claims"] if c.get("dimension") == dim and c.get("stance") is not None]
                if vals:
                    speech.append((mdir.name, nxt, k, float(np.mean(vals))))
                    members.add(mdir.name)

    members = sorted(members)
    mi = {m: i for i, m in enumerate(members)}
    O = {"m": np.array([mi[o[0]] for o in obs], int), "t": np.array([o[1] for o in obs], int),
         "tlo": np.array([o[2] for o in obs]), "thi": np.array([o[3] for o in obs]),
         "vote": np.array([np.nan if o[4] is None else o[4] for o in obs], float),
         "k": np.array([o[5] for o in obs], float),
         "era": np.array([int(meetings[o[1]] >= ERA_SPLIT) for o in obs], int)}
    S = {"m": np.array([mi[s[0]] for s in speech], int), "t": np.array([s[1] for s in speech], int),
         "d": np.array([s[2] for s in speech], int), "y": np.array([s[3] for s in speech])}
    first = np.full(len(members), T - 1)
    lastt = np.zeros(len(members), int)
    for arr_m, arr_t in ((O["m"], O["t"]), (S["m"], S["t"])):
        np.minimum.at(first, arr_m, arr_t)
        np.maximum.at(lastt, arr_m, arr_t)
    return {"meetings": meetings, "members": members, "T": T, "dr": dr, "O": O, "S": S,
            "first": first, "last": lastt, "asof": asof, "cutoff": cutoff,
            "n_transcript": int(np.isfinite(O["tlo"]).sum() + np.isfinite(O["thi"]).sum() > 0 and
                                int((np.isfinite(O["tlo"]) | np.isfinite(O["thi"])).sum())),
            "n_sized": int(np.isfinite(O["k"]).sum()),
            "n_votes": int(np.isfinite(O["vote"]).sum()), "n_dissents": int((np.abs(np.nan_to_num(O["vote"])) == 1).sum()),
            "n_speech": len(speech)}


# ----------------------------------------------------------------------------- sampler

def ffbs(Y, P, q, m0, C0, rho=1.0, drift=None, rng=None):
    """Forward filter, backward sample for many independent scalar AR(1)/random-walk states at once.
    x_t = rho * x_{t-1} + drift_t + w_t, w ~ N(0, q).  Observation: Y_t = x_t + v, precision P_t (0 = none)."""
    N, T = Y.shape
    q = np.broadcast_to(q, (N, T))
    d = np.zeros(T) if drift is None else drift
    m = np.empty((N, T))
    C = np.empty((N, T))
    a, R = m0, C0
    for t in range(T):
        if t > 0:
            a, R = rho * m[:, t - 1] + d[t], rho ** 2 * C[:, t - 1] + q[:, t]
        K = np.where(P[:, t] > 0, R * P[:, t] / (1 + R * P[:, t]), 0.0)
        m[:, t] = a + K * (Y[:, t] - a)
        C[:, t] = R * (1 - K)
    x = np.empty((N, T))
    x[:, -1] = m[:, -1] + np.sqrt(C[:, -1]) * rng.standard_normal(N)
    for t in range(T - 2, -1, -1):
        h = rho * C[:, t] / (rho ** 2 * C[:, t] + q[:, t + 1])
        mean = m[:, t] + h * (x[:, t + 1] - d[t + 1] - rho * m[:, t])
        x[:, t] = mean + np.sqrt(np.maximum(C[:, t] * (1 - h * rho), 1e-12)) * rng.standard_normal(N)
    return x


def tn(lo, hi, mu, rng, sd=1.0):
    out = truncnorm.rvs((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd, random_state=rng)
    return np.where(np.isfinite(out), out, np.clip(mu, lo, hi))


def inv_gamma(a, b, rng):
    return b / rng.gamma(a)


def gibbs(D, iters=3000, burn=1000, thin=5, seed=1, verbose=True):
    """Model (all in the same latent units):
        u_i(t)   member i's hawkishness relative to the committee, slow random walk
        c_t      the committee's desired move at meeting t (AR(1) across meetings)
        m_t      the move actually made = gamma * (rate change in 25bp steps) + nu_t
        z_it     = u_i(t) + c_t - m_t + e      what member i wanted relative to the decision
        speech   = alpha_d + lambda_d * (u_i(t) + c_t) + e_d   (the move they want from the status quo)
        vote     yes if |z| <= tau_i, hawkish dissent if z > tau_i, dovish if z < -tau_i
    """
    rng = np.random.default_rng(seed)
    M, T = len(D["members"]), D["T"]
    O, S = D["O"], D["S"]
    om, ot = O["m"], O["t"]
    vote = O["vote"]
    has_vote = np.isfinite(vote)
    dr = D["dr"]
    u = np.zeros((M, T))
    c = np.zeros(T)
    mv = np.zeros(T)
    era = O.get("era", np.zeros(len(om), int))
    tau2 = np.full((M, 2), 1.5)          # threshold per member and era (before 2025, from 2025)
    b = np.zeros(M)
    mu_tau, s2_tau, delta, s2_e = np.log(1.5), 0.25, 0.0, 0.1
    tau = tau2[:, 1]
    alpha, lam, om2 = np.zeros(3), np.array([0.6, 0.4, -0.3]), np.ones(3)
    gamma, s2nu, s2u, s2c, rho = 0.5, 0.05, 0.01, 0.3, 0.8
    active = np.zeros((M, T), bool)
    for i in range(M):
        active[i, D["first"][i]: D["last"][i] + 1] = True
    active[:, -1] = True
    known = np.arange(T) < T - 1          # the final meeting has no votes yet

    keep = {k: [] for k in ("u_T", "c_T", "tau", "tau_old", "delta", "gamma", "s2u", "s2c", "rho", "s2nu", "mu_tau", "s2_tau", "alpha", "lam", "om2")}
    acc = {k: np.zeros((M, T)) for k in ("pos", "pos2")}
    acc_c = np.zeros(T)
    acc_c2 = np.zeros(T)
    n_acc = 0
    t0 = time.time()
    for it in range(iters):
        # 1. z: what each member wanted relative to the decision, inside the band their transcript and vote allow
        mu = u[om, ot] + c[ot] - mv[ot]
        tm = tau2[om, era]
        vlo = np.where(has_vote, np.where(vote == 1, tm, np.where(vote == -1, -np.inf, -tm)), -np.inf)
        vhi = np.where(has_vote, np.where(vote == 1, np.inf, np.where(vote == -1, -tm, tm)), np.inf)
        lo, hi = np.maximum(O["tlo"], vlo), np.minimum(O["thi"], vhi)
        bad = lo >= hi
        lo, hi = np.where(bad, vlo, lo), np.where(bad, vhi, hi)
        # dissents that name the move they wanted (e.g. "a 25bp hike" against a hold) also say how far
        # z sat from the decision: z = gamma * gap + noise. This ties the latent scale to rate steps.
        hk = np.isfinite(O["k"])
        zmu = np.where(hk, (mu + gamma * np.nan_to_num(O["k"]) / S2GAP) / (1 + 1 / S2GAP), mu)
        zsd = np.where(hk, np.sqrt(1 / (1 + 1 / S2GAP)), 1.0)
        z = tn(lo, hi, zmu, rng, zsd)

        ok = np.abs(lam[S["d"]]) > 0.05
        sv = om2[S["d"]] / lam[S["d"]] ** 2
        sval = (S["y"] - alpha[S["d"]]) / lam[S["d"]]       # = u + c + noise

        # 2. member paths u
        Y = np.zeros((M, T))
        P = np.zeros((M, T))
        np.add.at(Y, (om, ot), z - c[ot] + mv[ot])
        np.add.at(P, (om, ot), 1.0)
        np.add.at(Y, (S["m"][ok], S["t"][ok]), ((sval - c[S["t"]]) / sv)[ok])
        np.add.at(P, (S["m"][ok], S["t"][ok]), (1 / sv)[ok])
        Yb = np.divide(Y, P, out=np.zeros_like(Y), where=P > 0)
        u = ffbs(Yb, P, s2u, np.zeros(M), np.full(M, 1.0), rng=rng)

        # 3. committee desired move c (AR(1))
        Yc = np.zeros(T)
        Pc = np.zeros(T)
        np.add.at(Yc, ot, z - u[om, ot] + mv[ot])
        np.add.at(Pc, ot, 1.0)
        np.add.at(Yc, S["t"][ok], ((sval - u[S["m"], S["t"]]) / sv)[ok])
        np.add.at(Pc, S["t"][ok], (1 / sv)[ok])
        Ycb = np.divide(Yc, Pc, out=np.zeros_like(Yc), where=Pc > 0)
        c = ffbs(Ycb[None], Pc[None], s2c, np.zeros(1), np.full(1, 1.0), rho=rho, rng=rng)[0]

        # normalize: members average zero at each meeting (moves the common part into c; likelihood unchanged)
        shift = np.where(active.sum(0) > 0, (u * active).sum(0) / np.maximum(active.sum(0), 1), 0.0)
        if CENTER:
            u -= shift[None, :]
            c += shift

        # 4. actual move m_t: prior gamma * rate change, data from z  (u + c - z = m + e)
        Ym = np.zeros(T)
        Pm = np.zeros(T)
        np.add.at(Ym, ot, u[om, ot] + c[ot] - z)
        np.add.at(Pm, ot, 1.0)
        prec = 1 / s2nu + Pm
        mv = (gamma * dr / s2nu + Ym) / prec + rng.standard_normal(T) / np.sqrt(prec)
        mv[~known] = gamma * dr[~known]

        # 5. gamma and nu
        x, y = dr[known], mv[known]
        kk, zk = O["k"][hk], z[hk]
        p = 1.0 + (x ** 2).sum() / s2nu + (kk ** 2).sum() / S2GAP
        gamma = max(rng.normal((0.5 + (x * y).sum() / s2nu + (kk * zk).sum() / S2GAP) / p, 1 / np.sqrt(p)), 0.02)
        s2nu = inv_gamma(3 + known.sum() / 2, 0.05 + ((y - gamma * x) ** 2).sum() / 2, rng)

        # 6. dissent thresholds, per member and era:  log tau[i, e] = mu + delta * (e is 2025+) + b_i + noise
        #    b_i is the member's own steadiness (shared across eras), delta the shift in dissent norms
        for e in (0, 1):
            L = np.zeros(M)
            U = np.full(M, np.inf)
            inera = era == e
            yes = has_vote & (vote == 0) & inera
            np.maximum.at(L, om[yes], np.abs(z[yes]))
            hd, dd = has_vote & (vote == 1) & inera, has_vote & (vote == -1) & inera
            np.minimum.at(U, om[hd], z[hd])
            np.minimum.at(U, om[dd], -z[dd])
            lo_t = np.log(np.maximum(L, 0.05))
            hi_t = np.log(np.maximum(U, np.exp(lo_t) + 1e-6))
            mean = mu_tau + delta * e + b
            sd = np.sqrt(s2_e)
            tau2[:, e] = np.exp(truncnorm.rvs((lo_t - mean) / sd, (hi_t - mean) / sd, loc=mean, scale=sd, random_state=rng))
        lt = np.log(tau2)
        resid = lt - mu_tau - delta * np.array([0, 1])[None, :]
        pb = 1 / s2_tau + 2 / s2_e
        b = rng.normal((resid.sum(1) / s2_e) / pb, 1 / np.sqrt(pb))
        r1 = lt[:, 1] - mu_tau - b
        pdl = 1 + M / s2_e
        delta = rng.normal((r1.sum() / s2_e) / pdl, 1 / np.sqrt(pdl))
        r0 = lt - delta * np.array([0, 1])[None, :] - b[:, None]
        pm = 1 + 2 * M / s2_e
        mu_tau = rng.normal((np.log(1.5) + r0.sum() / s2_e) / pm, 1 / np.sqrt(pm))
        s2_tau = inv_gamma(3 + M / 2, 0.5 + (b ** 2).sum() / 2, rng)
        e_res = lt - mu_tau - delta * np.array([0, 1])[None, :] - b[:, None]
        s2_e = inv_gamma(3 + M, 0.2 + (e_res ** 2).sum() / 2, rng)
        tau = tau2[:, 1]

        # 7. speech loadings
        xs = u[S["m"], S["t"]] + c[S["t"]]
        for k in range(3):
            sel = S["d"] == k
            if sel.sum() < 5:
                continue
            X = np.column_stack([np.ones(sel.sum()), xs[sel]])
            cov = np.linalg.inv(np.eye(2) + X.T @ X / om2[k])
            a_, l_ = rng.multivariate_normal(cov @ (X.T @ S["y"][sel] / om2[k]), cov)
            if k == 0:
                l_ = max(l_, 0.05)       # policy bias loads positively: fixes the sign of the whole scale
            alpha[k], lam[k] = a_, l_
            r = S["y"][sel] - a_ - l_ * xs[sel]
            om2[k] = inv_gamma(2 + sel.sum() / 2, 0.5 + (r ** 2).sum() / 2, rng)

        # 8. volatilities and persistence
        inc = np.diff(u, axis=1)
        both = active[:, 1:] & active[:, :-1]
        s2u = inv_gamma(3 + both.sum() / 2, 0.02 + (inc[both] ** 2).sum() / 2, rng)
        cp, cn = c[:-1], c[1:]
        rho = float(np.clip(rng.normal((cp * cn).sum() / ((cp ** 2).sum() + 1e-9), np.sqrt(s2c / ((cp ** 2).sum() + 1e-9))), 0, 0.99))
        s2c = inv_gamma(3 + (T - 1) / 2, 0.1 + ((cn - rho * cp) ** 2).sum() / 2, rng)

        if it >= burn and (it - burn) % thin == 0:
            keep["u_T"].append(u[:, -1].copy())
            keep["c_T"].append(c[-1])
            keep["tau"].append(tau.copy())
            keep["tau_old"].append(tau2[:, 0].copy())
            keep["delta"].append(delta)
            for k, val_ in (("gamma", gamma), ("s2u", s2u), ("s2c", s2c), ("rho", rho), ("s2nu", s2nu),
                            ("mu_tau", mu_tau), ("s2_tau", s2_tau)):
                keep[k].append(val_)
            keep["alpha"].append(alpha.copy())
            keep["lam"].append(lam.copy())
            keep["om2"].append(om2.copy())
            acc["pos"] += u
            acc["pos2"] += u ** 2
            acc_c += c
            acc_c2 += c ** 2
            n_acc += 1
        if verbose and (it + 1) % 500 == 0:
            print(f"  iteration {it + 1}/{iters}  gamma {gamma:.2f}  member drift sd {np.sqrt(s2u):.3f}  "
                  f"rho {rho:.2f}  median threshold {np.median(tau):.2f}  era shift {delta:+.2f}  ({time.time() - t0:.0f}s)")
    post = {k: np.array(v) for k, v in keep.items()}
    post["u_mean"] = acc["pos"] / n_acc
    post["u_sd"] = np.sqrt(np.maximum(acc["pos2"] / n_acc - post["u_mean"] ** 2, 0))
    post["c_mean"] = acc_c / n_acc
    post["c_sd"] = np.sqrt(np.maximum(acc_c2 / n_acc - post["c_mean"] ** 2, 0))
    return post


# ----------------------------------------------------------------------------- synthetic check

def synthetic(seed=3, M=30, T=120):
    """Simulate data from the model with known parameters, so we can check the sampler recovers them."""
    rng = np.random.default_rng(seed)
    gamma, s_u, rho, s_c = 0.6, 0.06, 0.8, 0.5
    tau = np.exp(rng.normal(np.log(1.3), 0.4, M))
    c = np.zeros(T)
    for t in range(1, T):
        c[t] = rho * c[t - 1] + rng.normal(0, s_c)
    # the committee mostly delivers what it wants, in 25bp steps
    dr = np.clip(np.round(c / gamma + rng.normal(0, 0.5, T)), -2, 2)
    dr[-1] = 0
    mv = gamma * dr + rng.normal(0, 0.1, T)
    u = np.cumsum(rng.normal(0, s_u, (M, T)), 1) + rng.normal(0, 0.8, (M, 1))
    first = rng.integers(0, T // 2, M)
    lastt = np.minimum(first + rng.integers(30, 90, M), T - 2)
    obs, speech = [], []
    for i in range(M):
        for t in range(first[i], lastt[i] + 1):
            if rng.random() < 0.8:
                zz = u[i, t] + c[t] - mv[t] + rng.standard_normal()
                vote = 1 if zz > tau[i] else -1 if zz < -tau[i] else 0
                if t < T * 0.6:
                    s = int(np.digitize(zz, CUTS[1:-1])) - 2
                    tlo, thi = CUTS[s + 2], CUTS[s + 3]
                else:
                    tlo, thi = -np.inf, np.inf
                kk = np.nan
                if vote != 0 and rng.random() < 0.5:
                    kk = float(np.sign(zz) * max(1, round(abs(zz) / gamma)))
                    zz_obs = zz  # noqa: F841
                obs.append((i, t, tlo, thi, vote, kk))
            if rng.random() < 0.3:
                x = u[i, t] + c[t]
                for k, (a, l) in enumerate([(0.1, 0.7), (0.5, 0.4), (0.2, -0.3)]):
                    speech.append((i, t, k, float(np.clip(np.round(a + l * x + rng.normal(0, 0.6)), -2, 2))))
    O = {"m": np.array([o[0] for o in obs]), "t": np.array([o[1] for o in obs]),
         "tlo": np.array([o[2] for o in obs]), "thi": np.array([o[3] for o in obs]),
         "vote": np.array([o[4] for o in obs], float), "k": np.array([o[5] for o in obs], float)}
    S = {"m": np.array([s[0] for s in speech]), "t": np.array([s[1] for s in speech]),
         "d": np.array([s[2] for s in speech]), "y": np.array([s[3] for s in speech])}
    D = {"members": [f"m{i}" for i in range(M)], "T": T, "dr": dr, "O": O, "S": S,
         "first": first, "last": lastt, "meetings": [str(t) for t in range(T)]}
    act = np.zeros((M, T), bool)
    for i in range(M):
        act[i, first[i]: lastt[i] + 1] = True
    act[:, -1] = True
    shift = (u * act).sum(0) / act.sum(0)
    truth = {"gamma": gamma, "tau": tau, "u": u - shift, "c": c + shift, "s_u": s_u, "rho": rho, "act": act}
    return D, truth


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    ap.add_argument("--cutoff", default=None, help="information cutoff, default the day before asof")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--burn", type=int, default=1500)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        D, truth = synthetic()
        post = gibbs(D, iters=args.iters, burn=args.burn)
        q = lambda x: f"{x.mean():.2f} [{np.percentile(x, 5):.2f}, {np.percentile(x, 95):.2f}]"  # noqa: E731
        print(f"\ngamma: true {truth['gamma']:.2f}, posterior {q(post['gamma'])}")
        print(f"member drift sd: true {truth['s_u']:.3f}, posterior {q(np.sqrt(post['s2u']))}")
        print(f"rho: true {truth['rho']:.2f}, posterior {q(post['rho'])}")
        print(f"thresholds: correlation true vs posterior mean {np.corrcoef(truth['tau'], post['tau'].mean(0))[0, 1]:.2f}; "
              f"90% interval covers truth for {np.mean((np.percentile(post['tau'], 5, 0) <= truth['tau']) & (truth['tau'] <= np.percentile(post['tau'], 95, 0))):.0%}")
        a = truth["act"][:, :-1]
        print(f"member positions u: correlation {np.corrcoef(truth['u'][:, :-1][a], post['u_mean'][:, :-1][a])[0, 1]:.2f}")
        print(f"committee desired move c: correlation {np.corrcoef(truth['c'][:-1], post['c_mean'][:-1])[0, 1]:.2f}")
        return

    from datetime import date, timedelta
    cutoff = args.cutoff or (date.fromisoformat(args.asof) - timedelta(days=1)).isoformat()
    D = build_data(args.asof, cutoff)
    print(f"fit as of {args.asof} (information cutoff {cutoff}): {D['T'] - 1} past meetings "
          f"({D['meetings'][0]} to {D['meetings'][-2]}), {len(D['members'])} people")
    print(f"observations: {len(D['O']['m'])} member-meetings ({D['n_votes']} votes with {D['n_dissents']} dissents of known "
          f"direction, {D['n_transcript']} transcript scores), {D['n_speech']} speech readings")
    print(f"rate moves found in statements: {int((D['dr'] != 0).sum())}; dissents that name the size of the move they wanted: {D['n_sized']}")
    post = gibbs(D, iters=args.iters, burn=args.burn)

    out = ROOT / "outputs" / "ideal"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{args.asof}.npz", members=np.array(D["members"]), meetings=np.array(D["meetings"]),
                        **{k: v for k, v in post.items()})
    cur = [m for m in bp.VOTERS if m in D["members"]]
    g = post["gamma"]
    summ = {"asof": args.asof, "cutoff": cutoff, "meetings": D["meetings"],
            "gamma": [float(g.mean()), *np.percentile(g, [5, 95]).tolist()],
            "member_drift_sd": float(np.sqrt(post["s2u"]).mean()), "rho": float(post["rho"].mean()),
            "loadings": dict(zip(SPEECH_DIMS, post["lam"].mean(0).round(3).tolist())),
            "committee_desired_move_steps": (post["c_mean"] / g.mean()).round(3).tolist(),
            "members": {}}
    cT = post["c_T"] / g
    print(f"\ngamma (latent units per 25bp move): {summ['gamma'][0]:.2f} [{summ['gamma'][1]:.2f}, {summ['gamma'][2]:.2f}]; "
          f"member drift sd per meeting {summ['member_drift_sd']:.3f}; persistence of the committee's desired move {summ['rho']:.2f}")
    print(f"speech loadings {summ['loadings']}")
    print(f"committee's desired move at {args.asof}, from speeches up to {cutoff}: {cT.mean():+.2f} steps of 25bp "
          f"[{np.percentile(cT, 5):+.2f}, {np.percentile(cT, 95):+.2f}]")
    print(f"\n{'member':10} {'hawkishness vs committee (steps)':>34} {'dissent threshold (steps)':>26} {'past dissents':>14}")
    votes = load_votes()
    for name in sorted(D["members"], key=lambda n: -post["u_T"][:, D["members"].index(n)].mean()):
        i = D["members"].index(name)
        rel = post["u_T"][:, i] / g
        tau = post["tau"][:, i] / g
        nd = sum(1 for d, v in votes.items() if d < args.asof for a_ in v["against"] if last(a_["name"]) == name)
        summ["members"][name] = {"u_steps": [float(rel.mean()), *np.percentile(rel, [5, 95]).tolist()],
                                 "tau_steps": [float(tau.mean()), *np.percentile(tau, [5, 95]).tolist()],
                                 "dissents": nd, "path_mean": (post["u_mean"][i] / g.mean()).round(3).tolist(),
                                 "path_sd": (post["u_sd"][i] / g.mean()).round(3).tolist(),
                                 "first": D["meetings"][D["first"][i]], "last_obs": D["meetings"][D["last"][i]]}
        if name in cur:
            print(f"{name:10} {rel.mean():+14.2f} [{np.percentile(rel, 5):+.2f}, {np.percentile(rel, 95):+.2f}]"
                  f"{tau.mean():>14.2f} [{np.percentile(tau, 5):.2f}, {np.percentile(tau, 95):.2f}]{nd:>10}")
    (out / f"{args.asof}_summary.json").write_text(json.dumps(summ))
    print(f"\nsaved outputs/ideal/{args.asof}.npz and _summary.json")


if __name__ == "__main__":
    main()
