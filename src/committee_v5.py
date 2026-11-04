"""v5 committee simulation: the 20-year Bayesian model plus this month's LLM reading, combined.

    python src/committee_v5.py --asof 2026-10-28 --llm-tag _nohedge
    python src/committee_v5.py --asof 2026-12-09 --llm-tag _nohedge --register

For each voter there are two forecasts of the move they want (in 25bp steps):
  history  from ideal_points.py: their hawkishness relative to the committee, plus the committee's
           desired move read from everyone's speeches up to the cutoff, plus meeting noise. This
           knows their 20-year track record but has not "read" the latest data pack.
  LLM      from elicit.py: the model read their evidence card and the data pack and gave a
           probability for each action. This knows this month's data but is a single, noisy reader.
The two are combined per member by precision weighting (each weighted by how certain it is), which
is the Bayesian answer when two independent forecasts of the same quantity disagree.

Votes then follow the same rules the history model was fitted with: a member dissents only if the
decision is further from what they want than their own dissent threshold (estimated from 20 years
of votes and transcripts). The Chair proposes his own preferred action if a majority would back it,
otherwise moves one step toward the median until one would.

Three versions are always written so the sources can be compared: history only, LLM only, fused.
Output: outputs/mc5_<asof>_<source>.json   (+ forecasts/<asof>_v5.json with --register)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import committee_mc as mc4  # noqa: E402
import simulate as sim  # noqa: E402

ROOT = sim.ROOT
ACTIONS = sim.ACTIONS
STEP = np.array([-2, -1, 0, 1, 2])


def load_history(asof):
    f = ROOT / "outputs" / "ideal" / f"{asof}.npz"
    if not f.exists():
        sys.exit(f"No fitted model for {asof}. Run: python src/ideal_points.py --asof {asof}")
    z = np.load(f, allow_pickle=False)
    H = {k: z[k] for k in z.files}
    # guardrail: a fit made by an older version of ideal_points.py lacks newer fields; refuse to mix versions
    need = {"delta", "tau_old", "u_T", "c_T", "gamma", "tau", "s2nu"}
    if need - set(H):
        sys.exit(f"{f.name} was fitted by an older version of the model (missing {sorted(need - set(H))}). "
                 f"Refit: python src/ideal_points.py --asof {asof}" + (" --cutoff <date>" if asof >= "2026-12" else ""))
    return H


def code_version():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def history_draws(H, members, n_per, rng):
    """Per posterior draw: each voter's conviction z0 = u + c_T + e (latent units, relative to no change),
    their dissent threshold tau (latent), and the common non-rate shock nu (latent)."""
    names = list(H["members"])
    S = len(H["gamma"])
    z0 = np.empty((S, n_per, len(members)))
    tau = np.empty((S, len(members)))
    for j, m in enumerate(members):
        if m in names:
            i = names.index(m)
            u, t = H["u_T"][:, i], H["tau"][:, i]
        else:   # no record at all: draw from the population of members
            u = rng.normal(0, 1, S)
            t = np.exp(rng.normal(H["mu_tau"] + H["delta"], np.sqrt(H["s2_tau"])))
        z0[:, :, j] = u[:, None] + H["c_T"][:, None] + rng.standard_normal((S, n_per))
        tau[:, j] = t
    nu = rng.normal(0, 1, (S, n_per)) * np.sqrt(H["s2nu"])[:, None]
    return z0, tau, nu


def llm_draws(store, members, shape, rng):
    """Continuous 'wanted move' draws (25bp steps) from the elicited action probabilities."""
    out = np.empty(shape + (len(members),))
    means, vars_ = {}, {}
    for j, m in enumerate(members):
        smp = np.array([[s["probs"][a] for a in ACTIONS] for s in store["members"][m]])
        p = smp.mean(0)
        means[m] = float((p * STEP).sum())
        vars_[m] = float((p * (STEP - means[m]) ** 2).sum() + 1 / 12)
        k = rng.integers(0, len(smp), shape)
        cdf = smp[k].cumsum(-1)
        a = np.minimum((rng.random(shape + (1,)) > cdf).sum(-1), 4)
        out[..., j] = STEP[a] + rng.uniform(-0.5, 0.5, shape)
    return out, means, vars_


def vote(want, conv, gamma, tau, nu, chair):
    """want: (N, M) wanted move in steps. conv: (N, M) latent conviction about the decision that would be
    at 'no change' (z if the Committee held). Distance from decision a in latent units = conv - gamma*a - nu.
    A member votes yes on a if that distance is within their threshold tau, or if a is their own preference."""
    N, M = want.shape
    pref = np.clip(np.rint(want), -2, 2).astype(int) + 2
    dist = conv[:, :, None] - gamma[:, None, None] * STEP[None, None, :] - nu[:, None, None]
    support = np.abs(dist) <= tau[:, :, None]
    support |= pref[:, :, None] == np.arange(5)[None, None, :]
    support[:, chair, :] = True
    nsup = support.sum(1)
    maj = M // 2 + 1
    c = pref[:, chair]
    srt = np.sort(pref, 1)
    target = np.clip(c, srt[:, (M - 1) // 2], srt[:, M // 2])
    step = np.sign(target - c)
    dec = np.full(N, -1)
    rows = np.arange(N)
    for k in range(5):
        cand = c + step * np.minimum(k, np.abs(target - c))
        ok = (dec < 0) & ((nsup[rows, cand] >= maj) | (cand == target))
        dec[ok] = cand[ok]
    dissent = ~support[rows[:, None], np.arange(M)[None, :], dec[:, None]]
    dissent[:, chair] = False
    return dec, dissent, pref


def run(source, H, store, members, chair, n_per, rng):
    z0, tau, nu = history_draws(H, members, n_per, rng)
    S = z0.shape[0]
    g = np.broadcast_to(H["gamma"][:, None], (S, n_per))
    want_h = z0 / g[..., None]
    weights = {m: 0.0 for m in members}
    if source == "history":
        want, conv = want_h, z0
    else:
        want_l, lm, lv = llm_draws(store, members, (S, n_per), rng)
        if source == "llm":
            want = want_l
            weights = {m: 1.0 for m in members}
        else:
            hv = want_h.reshape(-1, len(members)).var(0)
            w = np.array([hv[j] / (hv[j] + lv[m]) for j, m in enumerate(members)])
            want = (1 - w) * want_h + w * want_l
            weights = dict(zip(members, w.round(3).tolist()))
        # conviction: the wanted move on the latent scale, plus the member-meeting conviction noise
        # the history model estimated (e ~ N(0, 1)), which is what makes some members dissent and others not
        conv = g[..., None] * want + rng.standard_normal(want.shape)
    tau_b = np.broadcast_to(tau[:, None, :], want.shape)
    dec, dis, pref = vote(want.reshape(-1, len(members)), conv.reshape(-1, len(members)), g.reshape(-1),
                          tau_b.reshape(-1, len(members)), nu.reshape(-1), chair)
    res = mc4.summarize(dec, dis, members)
    grp = np.array_split(np.arange(S), 20)
    dec_s = dec.reshape(S, n_per)
    dis_s = dis.reshape(S, n_per, -1).sum(-1)
    gp = np.array([[(dec_s[g_] == a).mean() for a in range(5)] + [(dec_s[g_] >= 3).mean(), dis_s[g_].mean()] for g_ in grp])
    q = lambda col: [float(np.percentile(gp[:, col], 5)), float(np.percentile(gp[:, col], 95))]  # noqa: E731
    res["decision_ci90"] = {a: q(i) for i, a in enumerate(ACTIONS)}
    res["p_hike_ci90"] = q(5)
    res["expected_dissents_ci90"] = q(6)
    pr = pref.reshape(S * n_per, -1)
    res["member_pref"] = {m: {a: float((pr[:, j] == i).mean()) for i, a in enumerate(ACTIONS)} for j, m in enumerate(members)}
    res["member_tau_latent"] = {m: float(np.median(tau[:, j])) for j, m in enumerate(members)}
    res["llm_weight"] = weights
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", required=True)
    ap.add_argument("--llm-tag", default="_nohedge", help="which elicitation to fuse (matches elicit.py tags)")
    ap.add_argument("--per-draw", type=int, default=60, help="simulated meetings per posterior draw")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--name", default="v5", help="label for the registered file, forecasts/<asof>_<name>.json")
    args = ap.parse_args()

    H = load_history(args.asof)
    store, fname = mc4.load(args.asof, args.llm_tag)
    members = store["meta"]["members"]
    chair = members.index(store["meta"]["chair"])
    rng = np.random.default_rng(args.seed)
    out_all = {}
    print(f"{args.asof}: {len(H['gamma'])} posterior draws x {args.per_draw} meetings each, {len(members)} voters\n")
    print(f"{'source':8} {'hold':>6} {'hike25':>7} {'hike50':>7} {'cut25':>6}   P(hike) [90%]       dissents")
    for source in ("history", "llm", "fused"):
        r = run(source, H, store, members, chair, args.per_draw, rng)
        out = {"meta": {"asof": args.asof, "source": source, "elicitation_file": fname,
                        "model_fit": f"outputs/ideal/{args.asof}.npz", "computed": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "cutoff": store["meta"]["cutoff"], "code_version": code_version(),
                        "fit": {"gamma": float(H["gamma"].mean()), "era_shift": float(H["delta"].mean()),
                                "draws": int(len(H["gamma"]))}}, "result": r}
        (ROOT / "outputs" / f"mc5_{args.asof}_{source}.json").write_text(json.dumps(out, indent=1))
        out_all[source] = out
        p = r["decision_probs"]
        print(f"{source:8} {p['hold']:6.0%} {p['hike_25']:7.0%} {p['hike_50']:7.0%} {p['cut_25']:6.0%}   "
              f"{r['p_hike']:.0%} [{r['p_hike_ci90'][0]:.0%}, {r['p_hike_ci90'][1]:.0%}]   "
              f"{r['expected_dissents']:.1f} [{r['expected_dissents_ci90'][0]:.1f}, {r['expected_dissents_ci90'][1]:.1f}]")
    f = out_all["fused"]["result"]
    print("\nfused, most likely dissenters:", ", ".join(f"{m} {v:.0%}" for m, v in sorted(f["dissent_rate"].items(), key=lambda x: -x[1])[:5]))
    print("weight on the LLM reading, by member:", f["llm_weight"])
    if args.register:
        reg = ROOT / "forecasts" / f"{args.asof}_{args.name}.json"
        reg.parent.mkdir(exist_ok=True)
        if reg.exists():
            sys.exit(f"{reg.relative_to(ROOT)} already exists; registered forecasts are never overwritten.")
        body = json.dumps(out_all, indent=1, sort_keys=True)
        reg.write_text(body)
        print(f"\nREGISTERED {reg.relative_to(ROOT)}  sha256 {hashlib.sha256(body.encode()).hexdigest()[:16]}. Commit and push it now.")


if __name__ == "__main__":
    main()
