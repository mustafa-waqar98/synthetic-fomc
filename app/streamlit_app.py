"""Synthetic FOMC dashboard.   streamlit run app/streamlit_app.py

Reads only app/data/*.json (written by src/export_results.py), so it runs anywhere, including
Streamlit Community Cloud, without API keys.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
ACTIONS = ["cut_50", "cut_25", "hold", "hike_25", "hike_50"]
LABEL = {"cut_50": "Cut 50", "cut_25": "Cut 25", "hold": "Hold", "hike_25": "Hike 25", "hike_50": "Hike 50"}

# palette (validated categorical slots 1-3, diverging blue/red, ink)
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e9e8e4", "#fcfcfb"
ENGINE_COLOR = {"v4": BLUE, "v5": ORANGE, "market": AQUA}

st.set_page_config(page_title="Synthetic FOMC", page_icon="🏛️", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .hero {font-size: 2.6rem; font-weight: 650; line-height: 1.05; color: #0b0b0b;}
  .hero-sub {color: #52514e; font-size: 0.9rem;}
  .quote {border-left: 3px solid #d9d8d3; padding: 0.2rem 0 0.2rem 0.9rem; color: #2b2a28; margin: 0.4rem 0;}
  .tag {display: inline-block; font-size: 0.75rem; padding: 0.05rem 0.45rem; border-radius: 999px;
        background: #f0efec; color: #52514e; margin-right: 0.3rem;}
  .ok {background: #e3f4e3; color: #0a6e0a;}
  .muted {color: #8a8984; font-size: 0.85rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def style(fig, height=320, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
                      font=dict(color=INK2, size=13), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)),
                      hoverlabel=dict(bgcolor="white", font_color=INK))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK2))
    return fig


fc = load("forecasts")
hold = load("holdouts")
mem = load("members_live")
ideal = load("ideal")
trans = load("transcripts")
dis = load("dissents")
status = load("status")
v4 = fc["2026-12-09"]["result"]
v5 = fc["2026-12-09_v5b"]["fused"]["result"]
v5h = fc["2026-12-09_v5b"]["history"]["result"]
members = mem["meta"]["members"]

st.title("Synthetic FOMC")
st.markdown("A committee of AI agents, one per FOMC voter, each grounded only in that person's own speeches, "
            "votes and (where they exist) words in the meeting room, plus a 20-year Bayesian model of how every member "
            "since 2006 has actually behaved. It forecasts the **December 9, 2026** decision and who will dissent.")
st.markdown(f"<span class='muted'>Information cutoff {mem['meta']['cutoff']} · forecasts registered in git before the meeting · "
            f"data exported {status['exported']}</span>", unsafe_allow_html=True)

tabs = st.tabs(["December call", "The committee", "Twenty years", "Track record", "Trade ideas", "Method and limits"])

# ------------------------------------------------------------------ December call
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='hero'>{v4['decision_probs']['hold']:.0%}</div><div class='hero-sub'>Hold (main engine, v4)</div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='hero'>{v4['p_hike']:.0%}</div><div class='hero-sub'>Any hike (v4)</div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='hero'>{v5['p_hike']:.0%}</div><div class='hero-sub'>Any hike (v5, with the 20-year model)</div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='hero'>{v4['expected_dissents']:.1f}</div><div class='hero-sub'>Expected dissents (v4)</div>", unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Decision probabilities")
        fig = go.Figure()
        for name, r, col in (("v4 · LLM committee", v4, BLUE), ("v5 · plus 20-year model", v5, ORANGE)):
            ys = [r["decision_probs"][a] for a in ACTIONS]
            lo = [r["decision_probs"][a] - r["decision_ci90"][a][0] for a in ACTIONS]
            hi = [r["decision_ci90"][a][1] - r["decision_probs"][a] for a in ACTIONS]
            fig.add_bar(x=[LABEL[a] for a in ACTIONS], y=ys, name=name, marker_color=col, marker_line_width=0,
                        error_y=dict(type="data", array=hi, arrayminus=lo, color=INK2, thickness=1, width=4),
                        text=[f"{y:.0%}" if y >= 0.05 else "" for y in ys], textposition="outside",
                        textfont=dict(color=INK2), hovertemplate="%{x}: %{y:.1%}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(style(fig, 340), use_container_width=True)
        st.caption("Bars: probability of each decision. Whiskers: 90% interval from resampling the model's inputs "
                   "(measures how stable the forecast is, not whether it is right). Market pricing is added when "
                   "the Bloomberg WIRP pull is in.")
    with right:
        st.subheader("Who is most likely to dissent")
        order = sorted(members, key=lambda m: -(v4["dissent_rate"].get(m, 0) + v5["dissent_rate"].get(m, 0)))[:8][::-1]
        fig = go.Figure()
        for name, r, col in (("v4", v4, BLUE), ("v5", v5, ORANGE)):
            xs = [r["dissent_rate"].get(m, 0) for m in order]
            fig.add_bar(y=[mem["members"][m]["name"] for m in order], x=xs, orientation="h", name=name,
                        marker_color=col, marker_line_width=0, text=[f"{x:.0%}" for x in xs], textposition="outside",
                        textfont=dict(color=INK2), hovertemplate="%{y}: %{x:.0%}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group", bargap=0.3)
        fig.update_xaxes(tickformat=".0%", range=[0, max(0.5, max(v4["dissent_rate"].values()) + 0.1)])
        st.plotly_chart(style(fig, 340), use_container_width=True)
        st.caption("Probability that each voter formally dissents in December.")
    try:
        track = load("track")
    except FileNotFoundError:
        track = []
    if len(track) >= 2:
        st.subheader("How the call has moved since it was registered")
        fig = go.Figure()
        for key, name, col in (("v4", "v4", BLUE), ("v5", "v5 fused", ORANGE)):
            fig.add_scatter(x=[t["date"] for t in track], y=[t[key]["hike_25"] + t[key]["hike_50"] for t in track],
                            mode="lines+markers", name=f"P(hike), {name}", line=dict(color=col, width=2), marker=dict(size=8),
                            hovertemplate="%{x}: %{y:.0%}<extra>" + name + "</extra>")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(style(fig, 280), use_container_width=True)
        st.caption("Re-run every night with that day's speeches and data (GitHub Actions). The registered forecasts above do not change.")
    st.info("**Reading it.** Both engines lean toward a hold, with a meaningful chance of a 25bp hike. The likely dissenters "
            "are the same hawks who dissented in July and October (Hammack, Kashkari, Logan) plus Cook. The 20-year model "
            "alone (no reading of this month's data) would call for a hike: speeches in 2026 are far more hawkish than the "
            f"Committee's actions ({v5h['p_hike']:.0%} hike on speeches alone). That gap between talk and action is one of the findings.")

# ------------------------------------------------------------------ The committee
with tabs[1]:
    pick = st.selectbox("Voter", members, format_func=lambda m: f"{mem['members'][m]['name']} ({mem['members'][m]['role']})")
    info = mem["members"][pick]
    a, b = st.columns([1, 1.2])
    with a:
        st.subheader(info["name"])
        st.markdown(f"<span class='tag'>{info['role']}</span>", unsafe_allow_html=True)
        fig = go.Figure(go.Bar(x=[LABEL[x] for x in ACTIONS], y=[info["pref_probs"][x] for x in ACTIONS], marker_color=BLUE,
                               marker_line_width=0, text=[f"{info['pref_probs'][x]:.0%}" for x in ACTIONS], textposition="outside",
                               textfont=dict(color=INK2), hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
        st.markdown("**What they want in December** (LLM reading of their record and the data pack)")
        st.plotly_chart(style(fig, 240, legend=False), use_container_width=True)
        evq = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}\)\s*$", "", info["evidence"]).strip().strip('"“”').strip()
        badge = "<span class='tag ok'>quote verified word for word</span>" if info["evidence_verified"] else "<span class='tag'>quote not verified</span>"
        st.markdown(f"<div class='quote'>“{evq}”</div>{badge}", unsafe_allow_html=True)
        st.markdown(f"<p class='muted'>{info['rationale']}</p>", unsafe_allow_html=True)
        d4, d5 = v4["dissent_rate"].get(pick, 0), v5["dissent_rate"].get(pick, 0)
        st.markdown(f"Dissent probability in December: **{d4:.0%}** (v4), **{d5:.0%}** (v5)")
    with b:
        im = ideal["members"].get(pick)
        if im:
            st.markdown("**Hawkishness relative to the committee, 2006 to now** (posterior mean, 90% band; in 25bp steps)")
            mt = ideal["meetings"]
            obs = set(im["observed"])
            x = [mt[i] for i in range(len(mt))]
            mean = [im["path_mean"][i] if i in obs else None for i in range(len(mt))]
            lo = [im["path_mean"][i] - 1.645 * im["path_sd"][i] if i in obs else None for i in range(len(mt))]
            hi = [im["path_mean"][i] + 1.645 * im["path_sd"][i] if i in obs else None for i in range(len(mt))]
            fig = go.Figure()
            # draw the band one observed stretch at a time, so it never bridges years off the Committee
            idx = sorted(obs)
            segs, cur = [], []
            for i in idx:
                if cur and i != cur[-1] + 1:
                    segs.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                segs.append(cur)
            for sg in segs:
                xs = [mt[i] for i in sg]
                fig.add_scatter(x=xs + xs[::-1], y=[hi[i] for i in sg] + [lo[i] for i in sg][::-1], fill="toself", mode="lines",
                                fillcolor="rgba(42,120,214,0.15)", line=dict(width=0), hoverinfo="skip", showlegend=False)
            fig.add_scatter(x=x, y=mean, mode="lines", line=dict(color=BLUE, width=2), name="hawkishness", connectgaps=False,
                            hovertemplate="%{x}: %{y:+.2f} steps<extra></extra>")
            fig.add_hline(y=0, line_color=MUTED, line_width=1)
            st.plotly_chart(style(fig, 260, legend=False), use_container_width=True)
            t = im["tau_steps"]
            st.markdown(f"Dissent threshold: **{t[0]:.1f}** (90%: {t[1]:.1f} to {t[2]:.1f}), in the model's conviction units "
                        f"converted to 25bp steps. Lower means quicker to dissent. Past dissents on record: **{im['dissents']}**.")
        hl = trans.get(pick, [])
        if hl:
            st.markdown("**In the meeting room** (FOMC transcripts, released with a 5-year lag)")
            for h in hl[-4:]:
                lean = {-2: "argued for much easier policy", -1: "leaned easier", 1: "leaned tighter", 2: "argued for much tighter policy"}.get(h["stance"], "supported")
                st.markdown(f"<div class='quote'>“{h['quote']}”</div><span class='muted'>{h['date']} · {lean}"
                            f"{' · voiced disagreement' if h['disagreed'] else ''}</span>", unsafe_allow_html=True)

# ------------------------------------------------------------------ Twenty years
with tabs[2]:
    st.subheader("How the Committee has moved, 2006 to 2026")
    st.markdown("Each member's hawkishness relative to the rest of the Committee, estimated jointly from votes, transcripts and "
                "speeches by a Bayesian dynamic ideal-point model (the Martin-Quinn method used for Supreme Court justices), "
                "fitted by Gibbs sampling.")
    choices = sorted(ideal["members"], key=lambda m: -ideal["members"][m]["n_obs"])
    default = [m for m in ["warsh", "powell", "hoenig", "hammack", "bowman"] if m in ideal["members"]]
    sel = st.multiselect("Members (up to 6)", choices, default=default, max_selections=6)
    palette = [BLUE, ORANGE, AQUA, "#eda100", "#e87ba4", "#6250d6"]
    fig = go.Figure()
    mt = ideal["meetings"]
    for k, m in enumerate(sel):
        im = ideal["members"][m]
        obs = set(im["observed"])
        y = [im["path_mean"][i] if i in obs else None for i in range(len(mt))]
        fig.add_scatter(x=mt, y=y, name=m.title(), mode="lines", line=dict(color=palette[k], width=2), connectgaps=False,
                        hovertemplate=m.title() + " %{x}: %{y:+.2f}<extra></extra>")
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.update_yaxes(title="hawkish  ↑   (25bp steps vs committee)   ↓  dovish")
    st.plotly_chart(style(fig, 380), use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.markdown("**Dissents at every meeting since 2006**")
        df = pd.DataFrame(dis)
        fig = go.Figure()
        fig.add_bar(x=df.meeting, y=df.hawk, name="wanted tighter", marker_color=RED, marker_line_width=0,
                    hovertext=[", ".join(n) for n in df.names], hovertemplate="%{x}: %{y} hawkish<br>%{hovertext}<extra></extra>")
        fig.add_bar(x=df.meeting, y=-df.dove, name="wanted easier", marker_color=BLUE, marker_line_width=0,
                    hovertext=[", ".join(n) for n in df.names], hovertemplate="%{x}: %{customdata} dovish<br>%{hovertext}<extra></extra>",
                    customdata=df.dove)
        fig.update_layout(barmode="relative", bargap=0.1)
        fig.update_yaxes(title="dissents (hawkish up, dovish down)")
        st.plotly_chart(style(fig, 320), use_container_width=True)
    with b:
        st.markdown("**Dissent thresholds**: how far from the decision a member must be before dissenting")
        tm = [(m, v["tau_steps"]) for m, v in ideal["members"].items() if v["n_obs"] >= 8]
        tm = sorted(tm, key=lambda x: x[1][0])[:18][::-1]
        cur = set(members)
        fig = go.Figure()
        fig.add_scatter(x=[t[1][0] for t in tm], y=[t[0].title() for t in tm], mode="markers",
                        marker=dict(size=9, color=[ORANGE if t[0] in cur else BLUE for t in tm], line=dict(color="white", width=2)),
                        error_x=dict(type="data", array=[t[1][2] - t[1][0] for t in tm], arrayminus=[t[1][0] - t[1][1] for t in tm],
                                     color=MUTED, thickness=1, width=0),
                        hovertemplate="%{y}: %{x:.1f}<extra></extra>", showlegend=False)
        fig.update_xaxes(type="log", title="threshold (log scale, lower = dissents more easily)",
                         tickvals=[1, 2, 5, 10, 20, 50], ticktext=["1", "2", "5", "10", "20", "50"])
        fig.update_yaxes(tickmode="array", tickvals=[t[0].title() for t in tm])
        st.plotly_chart(style(fig, 470, legend=False), use_container_width=True)
        st.caption("18 lowest thresholds; orange = on the Committee now. Thresholds for 2025 onward are estimated "
                   "separately and came out about 40% lower: dissent norms have loosened.")

# ------------------------------------------------------------------ Track record
with tabs[3]:
    st.subheader("Validation on meetings the model could not have memorized")
    st.markdown("July, September and October 2026 are after the model's June 2026 knowledge cutoff. Three meetings is a "
                "tiny sample, and the engines were chosen on these same meetings, so treat this as validation, not a test. "
                "The clean test is December, registered before the meeting.")
    rows = []
    names = {"v4": "v4 · LLM committee (main)", "v5_llm": "v5 · LLM + 20-yr dissent model", "v5_fused": "v5 · fused",
             "v5_history": "v5 · 20-yr model only"}
    for e, label in names.items():
        ll = [h["engines"][e]["logloss"] for h in hold if e in h["engines"]]
        br = [h["engines"][e]["brier"] for h in hold if e in h["engines"]]
        if ll:
            rows.append({"engine": label, "decision log loss": np.mean(ll), "dissent Brier": np.mean(br)})
    rows.append({"engine": "Market (news-reported FedWatch)", "decision log loss": np.mean([h["market_logloss"] for h in hold if "market_logloss" in h]), "dissent Brier": np.nan})
    rows.append({"engine": "Baseline: nobody dissents", "decision log loss": np.nan, "dissent Brier": np.mean([h["brier_none"] for h in hold])})
    rows.append({"engine": "Baseline: each member's own dissent history", "decision log loss": np.nan, "dissent Brier": np.mean([h["brier_history"] for h in hold])})
    st.dataframe(pd.DataFrame(rows).style.format({"decision log loss": "{:.2f}", "dissent Brier": "{:.3f}"}, na_rep="n/a"),
                 hide_index=True, use_container_width=True)
    st.caption("Lower is better for both. Log loss 0.69 is a coin flip between two outcomes.")
    fig = go.Figure()
    xs = [f"{h['meeting']}<br>actual: {LABEL[h['actual']]}" for h in hold]
    fig.add_bar(x=xs, y=[h["engines"].get("v4", {}).get("probs", {}).get(h["actual"], 0) for h in hold], name="v4", marker_color=BLUE, marker_line_width=0)
    fig.add_bar(x=xs, y=[h["engines"].get("v5_fused", {}).get("probs", {}).get(h["actual"], 0) for h in hold], name="v5 fused", marker_color=ORANGE, marker_line_width=0)
    fig.add_bar(x=xs, y=[(h["market_hike"] if h["actual"].startswith("hike") else 1 - h["market_hike"]) for h in hold],
                name="market", marker_color=AQUA, marker_line_width=0)
    fig.update_layout(barmode="group", bargap=0.35)
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title="probability given to what actually happened")
    st.plotly_chart(style(fig, 330), use_container_width=True)
    st.markdown("**Honest read.** The market beat every version on the decision, mainly in September, when it priced a hike "
                "at 91% and the models sat near a coin flip. In July the model was better than the market. On dissents the "
                "models beat 'nobody dissents' and roughly tie each member's own history, and they put the real dissenters "
                "near the top. The market has no view on dissents at all, which is where this adds information.")

# ------------------------------------------------------------------ Trade ideas
with tabs[4]:
    st.subheader("From disagreement to an options view (illustrative)")
    st.markdown("Where the model and the market disagree about December, the gap can be expressed with a defined-risk structure. "
                "Example: a 25bp-wide put spread on the fed funds future that settles on the post-meeting average rate pays "
                "about 25bp if the Committee hikes 25 and nothing if it holds. Its fair price is roughly P(hike) × 25bp, "
                "so its value under the model versus its cost at market pricing is the edge, if the model is right.")
    c1, c2, c3 = st.columns(3)
    mkt = c1.slider("Market P(hike in December)", 0.0, 1.0, 0.30, 0.01,
                    help="Enter from Bloomberg WIRP or fed funds futures on the day.")
    eng = c2.radio("Model", ["v4", "v5 fused"], horizontal=True)
    r = v4 if eng == "v4" else v5
    width = c3.number_input("Spread width (bp)", 5, 50, 25, 5)
    p25, p50 = r["decision_probs"]["hike_25"], r["decision_probs"]["hike_50"]
    model_val = (p25 + p50) * width
    cost = mkt * width
    edge = model_val - cost
    a, b, c = st.columns(3)
    a.metric("Value under the model", f"{model_val:.1f} bp")
    b.metric("Cost at market pricing", f"{cost:.1f} bp")
    c.metric("Model edge per spread", f"{edge:+.1f} bp", help="Positive: model says buy the hike spread. Negative: model says the market overprices a hike (sell it / buy the opposite).")
    scen = ["Cut 25", "Hold", "Hike 25", "Hike 50"]
    pay = [0, 0, width, width]
    probs = [r["decision_probs"]["cut_25"], r["decision_probs"]["hold"], p25, p50]
    fig = go.Figure()
    fig.add_bar(x=scen, y=[p - cost for p in pay], marker_color=[RED if p - cost < 0 else AQUA for p in pay], marker_line_width=0,
                text=[f"{p - cost:+.1f}bp<br>model prob {q:.0%}" for p, q in zip(pay, probs)], textposition="outside",
                textfont=dict(color=INK2), hovertemplate="%{x}: P&L %{y:+.1f}bp<extra></extra>")
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.update_yaxes(title="P&L at expiry, bp per spread (long the hike spread)")
    st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)
    st.markdown("**A second idea: the size of the split.** The model's dissent count is a read on how divided the Committee is. "
                f"It expects {v4['expected_dissents']:.1f} dissents in December (v4). A visibly split vote tends to come with a "
                "less predictable statement and press conference, which argues against selling short-dated rates volatility "
                "into the meeting even if the decision itself looks priced.")
    st.caption("Illustrative only: ignores bid/ask, the exact settlement mechanics of the contract chosen, and the "
               "possibility of an intermeeting move. Not a recommendation.")

# ------------------------------------------------------------------ Method and limits
with tabs[5]:
    st.subheader("How it works")
    st.markdown("""
1. **Corpus.** FOMC statements, minutes, press conferences, transcripts (2006-2020), every vote since 2006, Board and
   Reserve Bank speeches. All public, all dated.
2. **Claims.** An LLM pulls each speaker's stated views from each document as scored claims with an exact quote.
   Every quote is checked word for word against the source; unverified quotes are thrown away (about 99% pass).
3. **Transcripts.** For 1,249 member-meetings the LLM scored what each person argued for in the room, relative to what
   the Committee adopted, with a verified quote. This is where private disagreement shows up (Warsh on QE2 in 2010).
4. **20-year Bayesian model.** Each member's hawkishness drifts slowly; the Committee has a desired move at each meeting;
   votes, transcript scores and speech scores are noisy readings of these. Every member has a dissent threshold, pooled
   across about 60 people, with a separate level for 2025 onward. Gibbs sampling, checked on simulated data with known
   answers before being trusted.
5. **This month.** For each voter, an LLM reads their evidence card and the pre-meeting data pack and gives a probability
   for each action, eight independent times.
6. **The vote.** 20,000+ simulated meetings: the Chair proposes his preference if a majority would back it, otherwise
   moves toward the median; members dissent when the decision is beyond their threshold.
""")
    st.subheader("Guardrails")
    st.markdown("""
- Leakage scan: no text dated after the information cutoff can reach the model; holdouts are after the model's knowledge cutoff.
- Market blinding: the model never sees market odds, so model vs. market is a real comparison.
- Input fingerprints, validated replies, a spend ledger with a hard cap, a version guard on model fits.
- Baselines in every scorecard, and forecasts registered in git before the meeting; registered files are never edited.
""")
    st.subheader("Limits")
    st.markdown(f"""
- Three validation meetings is a tiny sample; the market was better on decisions.
- Speech tone is a weak guide to action in 2026 (talk is more hawkish than the votes).
- Reserve Bank presidents' records are thinner than Governors'; transcripts stop in 2020.
- LLM API spend logged by the ledger: ${status['ledger_spend']:.2f} (plus earlier runs logged in the console).
""")
