"""Synthetic FOMC dashboard.   streamlit run app/streamlit_app.py

Reads only app/data/*.json (written by src/export_results.py), so it runs anywhere, including
Streamlit Community Cloud, without API keys.
"""
import json
import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# True when src/build_site.py runs this file against a stand-in for streamlit, to make the GitHub Pages version.
STATIC = hasattr(st, "IS_STATIC")

DATA = Path(__file__).parent / "data"
ACTIONS = ["cut_50", "cut_25", "hold", "hike_25", "hike_50"]
LABEL = {"cut_50": "Cut 50", "cut_25": "Cut 25", "hold": "Hold", "hike_25": "Hike 25", "hike_50": "Hike 50"}
STEPS = {"cut_50": -2, "cut_25": -1, "hold": 0, "hike_25": 1, "hike_50": 2}

# Navy theme. Series colors are the dataviz skill's dark-mode categorical slots, validated on this surface.
BG, CARD, CARD2, BORDER = "#0b1220", "#111b2e", "#15233b", "#1f2d47"
TEXT, TEXT2, MUTED = "#e6ebf5", "#a9b6cf", "#6f7f9c"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, RED = "#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#9085e9", "#e66767"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET]

st.set_page_config(page_title="Synthetic FOMC", page_icon="🏛️", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"""
<style>
  #MainMenu, footer, header [data-testid="stToolbar"], [data-testid="stDecoration"] {{display: none;}}
  .stApp {{background: radial-gradient(1200px 500px at 15% -10%, #14264a 0%, {BG} 60%); color: {TEXT};}}
  .block-container {{padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1240px;}}
  h1, h2, h3, h4 {{color: {TEXT}; letter-spacing: -0.01em;}}
  p, li, label, .stMarkdown {{color: {TEXT2};}}
  .stMarkdown strong {{color: {TEXT};}}
  hr {{border-color: {BORDER};}}

  .topbar {{display: flex; align-items: center; gap: .6rem; color: {MUTED}; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase;}}
  .dot {{width: 8px; height: 8px; border-radius: 50%; background: {AQUA}; box-shadow: 0 0 10px {AQUA};}}
  .title {{font-size: 2.5rem; font-weight: 700; color: {TEXT}; line-height: 1.1; margin: .3rem 0 .4rem;}}
  .lede {{color: {TEXT2}; font-size: 1.02rem; max-width: 62rem; line-height: 1.55;}}
  .pills {{margin: .9rem 0 1.1rem;}}
  .pill {{display: inline-block; border: 1px solid {BORDER}; background: {CARD}; color: {TEXT2}; font-size: .78rem;
          padding: .2rem .7rem; border-radius: 999px; margin: 0 .4rem .4rem 0;}}
  .pill b {{color: {TEXT}; font-weight: 600;}}

  .verdict {{background: linear-gradient(135deg, #16315e 0%, {CARD} 70%); border: 1px solid #284a82; border-radius: 14px;
             padding: 1.1rem 1.4rem; margin: .4rem 0 1.1rem; display: flex; gap: 1.6rem; align-items: center; flex-wrap: wrap;}}
  .verdict .big {{font-size: 2.1rem; font-weight: 700; color: {TEXT};}}
  .verdict .txt {{color: {TEXT2}; font-size: .98rem; flex: 1; min-width: 260px; line-height: 1.5;}}

  .kpi {{background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: .95rem 1.1rem; height: 100%;}}
  .kpi .l {{color: {MUTED}; font-size: .74rem; text-transform: uppercase; letter-spacing: .1em;}}
  .kpi .v {{font-size: 2rem; font-weight: 700; color: {TEXT}; line-height: 1.15; margin-top: .15rem;}}
  .kpi .s {{color: {TEXT2}; font-size: .8rem; margin-top: .1rem;}}
  .kpi .bar {{height: 3px; border-radius: 3px; margin-bottom: .6rem;}}

  .sec {{margin: 1.4rem 0 .2rem; font-size: 1.15rem; font-weight: 650; color: {TEXT};}}
  .sub {{color: {MUTED}; font-size: .85rem; margin-bottom: .5rem;}}
  .note {{background: {CARD}; border: 1px solid {BORDER}; border-left: 3px solid {BLUE}; border-radius: 8px;
          padding: .85rem 1.1rem; color: {TEXT2}; font-size: .93rem; line-height: 1.55; margin: .8rem 0;}}
  .note.warn {{border-left-color: {YELLOW};}}
  .note b {{color: {TEXT};}}
  .quote {{border-left: 3px solid {BLUE}; background: {CARD}; padding: .55rem .9rem; color: {TEXT}; margin: .5rem 0 .3rem;
           border-radius: 0 8px 8px 0; font-size: .93rem; line-height: 1.5;}}
  .tag {{display: inline-block; font-size: .72rem; padding: .05rem .55rem; border-radius: 999px; background: {CARD2};
         color: {TEXT2}; margin-right: .3rem; border: 1px solid {BORDER};}}
  .tag.ok {{background: #0f2b27; color: #4fd1a5; border-color: #1b4d44;}}
  .muted {{color: {MUTED}; font-size: .85rem;}}

  table.t {{width: 100%; border-collapse: collapse; font-size: .9rem; margin: .4rem 0;}}
  table.t th {{color: {MUTED}; font-weight: 500; text-align: right; padding: .5rem .8rem; border-bottom: 1px solid {BORDER};
               font-size: .74rem; text-transform: uppercase; letter-spacing: .08em;}}
  table.t th:first-child, table.t td:first-child {{text-align: left;}}
  table.t td {{padding: .55rem .8rem; border-bottom: 1px solid #172540; text-align: right; color: {TEXT2};
               font-variant-numeric: tabular-nums;}}
  table.t td:first-child {{color: {TEXT};}}
  table.t td.best {{color: #4fd1a5; font-weight: 650;}}
  table.t tr:hover td {{background: #0f1b31;}}

  .step {{background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 1rem 1.1rem; height: 100%;}}
  .step .n {{color: {BLUE}; font-weight: 700; font-size: .8rem; letter-spacing: .1em;}}
  .step .h {{color: {TEXT}; font-weight: 650; margin: .15rem 0 .3rem;}}
  .step .b {{color: {TEXT2}; font-size: .88rem; line-height: 1.5;}}

  .stTabs [data-baseweb="tab-list"] {{gap: .3rem; border-bottom: 1px solid {BORDER};}}
  .stTabs [data-baseweb="tab"] {{background: transparent; color: {MUTED}; padding: .6rem 1rem; border-radius: 8px 8px 0 0;}}
  .stTabs [aria-selected="true"] {{color: {TEXT} !important; background: {CARD};}}
  .stTabs [data-baseweb="tab-highlight"] {{background-color: {BLUE};}}
  [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div {{background: {CARD}; border-color: {BORDER};}}
  [data-testid="stMetric"] {{background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: .8rem 1rem;}}
  [data-testid="stMetricLabel"] p {{color: {MUTED};}}
  .stCaption, [data-testid="stCaptionContainer"] {{color: {MUTED};}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def style(fig, height=320, legend=True):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=24, b=8), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=TEXT2, size=13), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=TEXT2), bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#0b1220", bordercolor=BORDER, font_color=TEXT))
    fig.update_xaxes(gridcolor=BORDER, zeroline=False, linecolor=BORDER, tickfont=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=BORDER, zeroline=False, linecolor=BORDER, tickfont=dict(color=TEXT2))
    return fig


def show(fig, height=320, legend=True):
    st.plotly_chart(style(fig, height, legend), width="stretch", config={"displayModeBar": False})


def kpi(col, label, value, sub, color=BLUE):
    col.markdown(f"<div class='kpi'><div class='bar' style='background:{color}'></div><div class='l'>{label}</div>"
                 f"<div class='v'>{value}</div><div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f"<div class='sec'>{title}</div>" + (f"<div class='sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


def table(header, rows, best_cols=()):
    """HTML table. rows: list of lists of strings or (text, raw_number). best_cols: column indexes where the lowest raw number is highlighted."""
    best = {}
    for c in best_cols:
        vals = [r[c][1] for r in rows if isinstance(r[c], tuple) and r[c][1] is not None and not np.isnan(r[c][1])]
        best[c] = min(vals) if vals else None
    out = "<table class='t'><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>"
    for r in rows:
        out += "<tr>"
        for j, v in enumerate(r):
            txt, raw = (v if isinstance(v, tuple) else (v, None))
            cls = " class='best'" if j in best and best[j] is not None and raw is not None and abs(raw - best[j]) < 1e-12 else ""
            out += f"<td{cls}>{txt}</td>"
        out += "</tr>"
    return out + "</table>"


fc = load("forecasts")
hold = load("holdouts")
mem = load("members_live")
ideal = load("ideal")
trans = load("transcripts")
dis = load("dissents")
status = load("status")
try:
    track = load("track")
except FileNotFoundError:
    track = []
v4 = fc["2026-12-09"]["result"]
v5 = fc["2026-12-09_v5b"]["fused"]["result"]
v5h = fc["2026-12-09_v5b"]["history"]["result"]
v5l = fc["2026-12-09_v5b"]["llm"]["result"]
members = mem["meta"]["members"]
latest = track[-1] if track else None
try:
    mkt = load("market_track")      # derived nightly from CME fed funds futures + FRED DFF (src/market_implied.py)
except FileNotFoundError:
    mkt = None
mlast = mkt["rows"][-1] if mkt and mkt["rows"] else None
top = max(ACTIONS, key=lambda a: v4["decision_probs"][a])

# ------------------------------------------------------------------ header
st.markdown("<div class='topbar'><span class='dot'></span>Live forecast · FOMC meeting of December 8 to 9, 2026</div>", unsafe_allow_html=True)
st.markdown("<div class='title'>Synthetic FOMC</div>", unsafe_allow_html=True)
st.markdown("<div class='lede'>One AI agent per FOMC voter, each grounded only in that person's own speeches, votes and (where they exist) "
            "words in the meeting room, combined with a 20-year Bayesian model of how every member since 2006 has actually behaved. "
            "The committee is simulated tens of thousands of times to get a distribution for the decision and for who dissents.</div>",
            unsafe_allow_html=True)
st.markdown(f"<div class='pills'><span class='pill'>Live forecast as of <b>{latest['date'] if latest else mem['meta']['cutoff']}</b></span>"
            f"<span class='pill'>Locked forecast registered <b>Nov 3</b></span>"
            f"<span class='pill'>Chair <b>{mem['meta']['chair'].title()}</b></span>"
            f"<span class='pill'>Forecast registered in git <b>before the meeting</b></span>"
            f"<span class='pill'>Data exported <b>{status['exported']}</b></span></div>", unsafe_allow_html=True)

_all = st.tabs(["Desk note", "December call", "The committee", "Twenty years", "Track record", "Trade ideas", "Method and limits"])
desk, tabs = _all[0], _all[1:]

# ------------------------------------------------------------------ Desk note
with desk:
    try:
        dn = load("desk_note")
    except Exception:
        dn = None
    if not dn:
        st.info("The desk note has not been built yet.")
    else:
        OUTS = [("cut_50", "Cut 50"), ("cut_25", "Cut 25"), ("hold", "Hold"), ("hike_25", "Hike 25"), ("hike_50", "Hike 50")]
        m4, m5, mk = dn["model"]["v4"], dn["model"]["v5"], dn.get("market")
        ph4, ph5 = m4["hike_25"] + m4["hike_50"], m5["hike_25"] + m5["hike_50"]
        st.markdown("<div class='note'><b>What this is.</b> One page for the December 9 meeting, in the order a desk needs it: what the market prices, "
                    "whether the event is priced right in options, who on the Committee is likely to break ranks, and where a careful read of the voters "
                    "disagrees with the price. It rebuilds from the registered forecasts and the market numbers entered by hand.</div>",
                    unsafe_allow_html=True)
        f0 = lambda v: f"{v:.0%}"  # noqa: E731
        try:
            mk6 = load("market_nov6")
        except Exception:
            mk6 = None
        try:
            pn = load("post_nfp")
        except Exception:
            pn = None
        hu = dn.get("human")
        eh_ = dn.get("expected_hikes") or {}

        # 1 what the market prices
        section("1. What the market prices for December 9", "Fed funds futures. The models never see these numbers")
        a, b, c, d = st.columns(4)
        if mk:
            pm = mk["hike_25"] + mk["hike_50"]
            kpi(a, "P(hike), Bloomberg WIRP", f"{pm:.0%}", "read Nov 4, 12:30 ET", ORANGE)
        else:
            kpi(a, "P(hike), Bloomberg WIRP", "waiting", "needs WIRP", MUTED)
        if mk6:
            kpi(b, "P(hike), CME FedWatch", f"{mk6['fedwatch_nov6']:.0%}", f"Nov 6 after the jobs report (Nov 4: {mk6['fedwatch_nov4']:.0%})", ORANGE)
        if eh_.get("market") is not None:
            kpi(c, "25bp hikes priced", f"{eh_['market']:+.2f}", "WIRP, for the Dec 9 meeting", ORANGE)
        if hu and hu.get("probs"):
            kpi(d, f"{hu['name']}'s own view", f"{hu['probs']['hike_25'] + hu['probs']['hike_50']:.0%}", f"registered {hu['registered']}, never fed to the models", YELLOW)
        st.markdown("<div class='note'>The market moved very little on the strong Nov 6 jobs report, because a hike was already priced: it has been between 69% and 84% since mid-September.</div>", unsafe_allow_html=True)

        # 2 is the event priced right
        section("2. Is the meeting priced right in options?", "The extra variance in the S&P expiry after Dec 9, against what the outcome probabilities imply")
        ev_ = dn.get("event_vol")
        if ev_:
            a, b, c, d = st.columns(4)
            lo_, hi_ = ev_["market_move_low_pct"], ev_["market_move_pct"]
            kpi(a, "Market-implied event move", f"{lo_:.2f} to {hi_:.2f}%" if hi_ - lo_ > 0.005 else f"{hi_:.2f}%", "S&P 500; range depends on the baseline vol used", ORANGE)
            kpi(b, "Model event move, v4", f"{ev_['v4']['model_move_pct']:.2f}%", "inside the market range" if lo_ <= ev_['v4']['model_move_pct'] <= hi_ else ("below the market range" if ev_['v4']['model_move_pct'] < lo_ else "above the market range"), BLUE)
            kpi(c, "Model event move, v5", f"{ev_['v5']['model_move_pct']:.2f}%", "inside the market range" if lo_ <= ev_['v5']['model_move_pct'] <= hi_ else ("below the market range" if ev_['v5']['model_move_pct'] < lo_ else "above the market range"), AQUA)
            kpi(d, "Read", ev_["read"].capitalize(), "called only if both are 25% outside the range", YELLOW)
            st.markdown("<div class='note'>Today's expiries straddle the jobs report and CPI as well as the meeting, so the range is wide. "
                        "On December 7 or 8 there are expiries on either side of the meeting alone, and this is re-read then.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='note'>Waiting for the S&P implied vols for the expiries on either side of December 9.</div>", unsafe_allow_html=True)
        if dn.get("vix") is not None:
            a, b, c, d = st.columns(4)
            vp = dn.get("vix_percentile")
            kpi(a, "VIX", f"{dn['vix']:.2f}", (f"about the {vp['5y']}th percentile of the last 5 years" if vp else "30-day S&P implied vol"), BLUE)
            if dn.get("vix9d") is not None:
                kpi(b, "VIX9D", f"{dn['vix9d']:.2f}", "9-day; December 9 enters its window about a week and a half before", AQUA)
                kpi(c, "VIX9D minus VIX", f"{dn['vix9d'] - dn['vix']:+.2f}", "negative is normal; it flips when a near event is priced", YELLOW)
            if dn.get("move_index") is not None:
                kpi(d, "MOVE", f"{dn['move_index']:.1f}", "Treasury implied vol", ORANGE)

        # 3 who breaks ranks
        section("3. Who is likely to break ranks", "Probability each voter formally dissents, from the registered forecast. The market has no price for this")
        top_d = sorted(members, key=lambda m: -v4["dissent_rate"].get(m, 0))[:4]
        cols_ = st.columns(4)
        for col_, m_ in zip(cols_, top_d):
            kpi(col_, mem["members"][m_]["name"], f"{v4['dissent_rate'].get(m_, 0):.0%}", f"v5 says {v5['dissent_rate'].get(m_, 0):.0%}", AQUA)
        st.markdown(f"<div class='note'>Expected dissents: {v4['expected_dissents']:.1f} (v4) and {v5['expected_dissents']:.1f} (v5). "
                    "Cook and Hammack dissented for a hike in October. On the three past meetings the dissent forecast beat \"nobody dissents\" and roughly tied each member's own history. "
                    "Full detail is on the December call and Committee tabs.</div>", unsafe_allow_html=True)

        # 4 where the committee model disagrees
        section("4. Where the committee model disagrees with the price, and why", "Twelve AI voters plus a committee simulation, registered before the meeting")
        a, b, c, d = st.columns(4)
        kpi(a, "P(hike), v4 registered", f"{ph4:.0%}", "data to Nov 3", BLUE)
        kpi(b, "P(hike), v5 registered", f"{ph5:.0%}", "adds the 20-year model", AQUA)
        if pn:
            kpi(c, "P(hike), after jobs report", f"{pn['post_nfp']['p_hike']:.0%}", "v4 rerun with Nov 6 data, not registered", BLUE)
            kpi(d, "The Chair's own reading", f"{pn['post_nfp']['chair_p_hike']:.0%}", f"the other eleven average {pn['post_nfp']['others_p_hike']:.0%}", YELLOW)
        st.markdown("<div class='note'><b>Why it sits below the market.</b> In the simulation the Chair decides, and the AI reads Warsh as reluctant to commit. "
                    "It is not stale news, not the prompt (seven wordings gave 34% to 47%), and not missing macro data (a separate macro model fitted on every meeting since 2006 is even lower). "
                    "The market is pricing what the Committee has signaled between meetings, which a model built from speeches and data cannot fully read. "
                    "The market has beaten the model on the three meetings I can check, so the working assumption is that the model is the one that is off. "
                    "Every test is on the Method and limits tab.</div>", unsafe_allow_html=True)
        if pn:
            ra, rb = pn["registered"], pn["post_nfp"]
            rows_ = [["Committee P(hike) (v4)", f0(ra["p_hike"]), f0(rb["p_hike"])],
                     ["The Chair's own P(hike)", f0(ra["chair_p_hike"]), f0(rb["chair_p_hike"])],
                     ["The other eleven voters, average", f0(ra["others_p_hike"]), f0(rb["others_p_hike"])],
                     ["Expected dissents", f"{ra['e_dissents']:.1f}", f"{rb['e_dissents']:.1f}"]]
            if mk6:
                rows_.insert(1, ["Market P(hike), CME FedWatch (not an input)", f0(mk6["fedwatch_nov4"]) + " (Nov 4)", f0(mk6["fedwatch_nov6"]) + " (Nov 6)"])
            st.markdown(table(["After the Nov 6 jobs report", "Registered (data to Nov 3)", "Rerun (data to Nov 6)"], rows_), unsafe_allow_html=True)
        fig = go.Figure()
        labels = [l for _, l in OUTS]
        fig.add_bar(name="v4", x=labels, y=[m4[o] for o, _ in OUTS], marker_color=BLUE, marker_line_width=0)
        fig.add_bar(name="v5 fused", x=labels, y=[m5[o] for o, _ in OUTS], marker_color=AQUA, marker_line_width=0)
        if hu and hu.get("probs"):
            fig.add_bar(name=hu["name"] + " (own view)", x=labels, y=[hu["probs"][o] for o, _ in OUTS], marker_color=YELLOW, marker_line_width=0)
        if mk:
            fig.add_bar(name="Market (WIRP)", x=labels, y=[mk[o] for o, _ in OUTS], marker_color=ORANGE, marker_line_width=0)
        fig.update_layout(barmode="group", bargap=0.35)
        fig.update_yaxes(title="Probability", tickformat=".0%")
        show(fig, 300, legend=True)

        # 5 own view
        if hu and hu.get("probs"):
            st.markdown(f"<div class='note'><b>{hu['name']}'s own view: {hu['probs']['hike_25'] + hu['probs']['hike_50']:.0%} for a hike.</b> "
                        "The direction call was published " + str(hu.get("call_registered", hu["registered"])) + " ("
                        + (f"<a href='{hu['url']}' target='_blank' style='color:#3987e5'>MM #8 on Substack</a>" if hu.get("url") else "published")
                        + f"); the number was set {hu['registered']}, after the market price and the jobs report were visible, so it is a view, not a blind forecast. "
                        + (str(hu["note"]) + " " if hu.get("note") else "")
                        + "It is never fed into the models, so December 9 grades the market, the model and the analyst separately.</div>",
                        unsafe_allow_html=True)
        for f_ in dn.get("flags", []):
            st.markdown(f"<div class='note'><b>Flag.</b> {f_}</div>", unsafe_allow_html=True)
        section("Limits you should know before using this")
        st.markdown("".join(f"<div class='note'>{c_}</div>" for c_ in dn.get("caveats", [])), unsafe_allow_html=True)
        st.caption(f"Built {dn['built']} · information cutoff {dn['cutoff']}")

# ------------------------------------------------------------------ December call
with tabs[0]:
    def hk(d):
        return d["hike_25"] + d["hike_50"]
    if latest:
        # the live nightly forecast leads; the registered 3 Nov forecast is shown below, labelled as locked
        lv4, lv5 = latest["v4"], latest["v5"]
        ltop = max(ACTIONS, key=lambda a_: lv4[a_])
        st.markdown(f"<div class='verdict'><div class='big'>Live forecast, {latest['date']} · {LABEL[ltop]} {lv4[ltop]:.0%}</div><div class='txt'>"
                    f"Re-run every night on the newest speeches, data and FOMC minutes. A hike of any size has a <b>{hk(lv4):.0%}</b> chance (v4) "
                    f"to <b>{hk(lv5):.0%}</b> (v5, which adds the 20-year model). Expect about <b>{latest['v4_dissents']:.1f}</b> dissents."
                    f"</div></div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        kpi(c1, "Hold · live", f"{lv4['hold']:.0%}", f"v4, {latest['date']}", BLUE)
        kpi(c2, "Any hike · v4 · live", f"{hk(lv4):.0%}", "LLM committee, refreshed nightly", BLUE)
        kpi(c3, "Any hike · v5 · live", f"{hk(lv5):.0%}", "adds the 20-year model", ORANGE)
        kpi(c4, "Expected dissents · live", f"{latest['v4_dissents']:.1f}", f"v5 says {latest['v5_dissents']:.1f}", AQUA)
        if mlast:
            st.markdown(f"<div class='muted' style='margin-top:.6rem'><b>Market, {mlast['date']}</b> (derived from CME fed funds futures, never shown to the models): "
                        f"25bp hike {mlast['hike_25']:.0%}, 50bp {mlast['hike_50']:.0%}, implied change {mlast['expected_bp']:.1f}bp. "
                        f"Like for like, the model's 25bp hike is {lv4['hike_25']:.0%} (v4) and {lv5['hike_25']:.0%} (v5).</div>", unsafe_allow_html=True)
        st.markdown("<div class='muted' style='margin:.9rem 0 .3rem'><b>Locked on Nov 3, before the meeting.</b> "
                    "This is the forecast that gets scored on Dec 9. It never changes, so it is not the current estimate.</div>",
                    unsafe_allow_html=True)
    else:
        p_top = v4["decision_probs"][top]
        st.markdown(f"<div class='verdict'><div class='big'>{LABEL[top]} · {p_top:.0%}</div><div class='txt'>"
                    f"Base case from the main engine. A hike of any size has a <b>{v4['p_hike']:.0%}</b> chance (v4) to <b>{v5['p_hike']:.0%}</b> "
                    f"(v5). Expect about <b>{v4['expected_dissents']:.1f}</b> dissents.</div></div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Hold · locked", f"{v4['decision_probs']['hold']:.0%}", f"90% range {v4['decision_ci90']['hold'][0]:.0%} to {v4['decision_ci90']['hold'][1]:.0%}", MUTED)
    kpi(c2, "Any hike · v4 · locked", f"{v4['p_hike']:.0%}", "registered Nov 3", MUTED)
    kpi(c3, "Any hike · v5 · locked", f"{v5['p_hike']:.0%}", "registered Nov 3", MUTED)
    kpi(c4, "Expected dissents · locked", f"{v4['expected_dissents']:.1f}", f"v5 says {v5['expected_dissents']:.1f}", MUTED)

    left, right = st.columns([1.15, 1])
    with left:
        section("Decision probabilities", "Whiskers show the 90% interval from resampling the model's inputs")
        fig = go.Figure()
        for name, r, col in (("v4 · LLM committee", v4, BLUE), ("v5 · with 20-year model", v5, ORANGE)):
            ys = [r["decision_probs"][a] for a in ACTIONS]
            lo = [r["decision_probs"][a] - r["decision_ci90"][a][0] for a in ACTIONS]
            hi = [r["decision_ci90"][a][1] - r["decision_probs"][a] for a in ACTIONS]
            fig.add_bar(x=[LABEL[a] for a in ACTIONS], y=ys, name=name, marker_color=col, marker_line_width=0,
                        error_y=dict(type="data", array=hi, arrayminus=lo, color=MUTED, thickness=1, width=4),
                        text=[f"{y:.0%}" if y >= 0.03 else "" for y in ys], textposition="outside",
                        textfont=dict(color=TEXT2), hovertemplate="%{x}: %{y:.1%}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        show(fig, 340)
    with right:
        section("Who is most likely to dissent", "Probability each voter formally dissents")
        order = sorted(members, key=lambda m: -(v4["dissent_rate"].get(m, 0) + v5["dissent_rate"].get(m, 0)))[:8][::-1]
        fig = go.Figure()
        for name, r, col in (("v4", v4, BLUE), ("v5", v5, ORANGE)):
            xs = [r["dissent_rate"].get(m, 0) for m in order]
            fig.add_bar(y=[mem["members"][m]["name"].split()[-1] for m in order], x=xs, orientation="h", name=name,
                        marker_color=col, marker_line_width=0, text=[f"{x:.0%}" for x in xs], textposition="outside",
                        textfont=dict(color=TEXT2), hovertemplate="%{y}: %{x:.0%}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group", bargap=0.3)
        fig.update_xaxes(tickformat=".0%", range=[0, max(0.5, max(v4["dissent_rate"].values()) + 0.1)])
        show(fig, 340)

    section("Outcome table", "Both engines side by side, plus what each source says on its own")
    rows = []
    for a in ["hold", "hike_25", "hike_50", "cut_25"]:
        rows.append([LABEL[a], f"{v4['decision_probs'][a]:.0%}", f"{v4['decision_ci90'][a][0]:.0%} to {v4['decision_ci90'][a][1]:.0%}",
                     f"{v5['decision_probs'][a]:.0%}", f"{v5l['decision_probs'][a]:.0%}", f"{v5h['decision_probs'][a]:.0%}"])
    rows.append(["Expected dissents", f"{v4['expected_dissents']:.1f}", "", f"{v5['expected_dissents']:.1f}",
                 f"{v5l['expected_dissents']:.1f}", f"{v5h['expected_dissents']:.1f}"])
    st.markdown(table(["Outcome", "v4", "v4 90% range", "v5 fused", "v5 LLM only", "v5 20-yr model only"], rows), unsafe_allow_html=True)

    if len(track) >= 2:
        section("How the call has moved since registration", "Re-run every night with that day's speeches and data")
        fig = go.Figure()
        for key, name, col in (("v4", "v4", BLUE), ("v5", "v5 fused", ORANGE)):
            fig.add_scatter(x=[t["date"] for t in track], y=[t[key]["hike_25"] + t[key]["hike_50"] for t in track],
                            mode="lines+markers", name=f"P(hike), {name}", line=dict(color=col, width=2), marker=dict(size=8, line=dict(color=BG, width=2)),
                            hovertemplate="%{x}: %{y:.0%}<extra>" + name + "</extra>")
        if mkt and mkt["rows"]:
            fig.add_scatter(x=[r["date"] for r in mkt["rows"]], y=[r["p_hike"] for r in mkt["rows"]], mode="lines", name="P(hike), market (futures-implied)",
                            line=dict(color=MUTED, width=2, dash="dot"), hovertemplate="%{x}: %{y:.0%}<extra>market</extra>")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        show(fig, 280)
        st.markdown("<div class='muted'>Before 30 Nov the nightly run read stale inputs: a misnamed secret kept the data step from running, so numbers stayed at their Nov 3 values "
                    "and only new Fed speeches changed. The step-up on 30 Nov is the data fix and the FOMC minutes, not the model changing its mind.</div>", unsafe_allow_html=True)

    st.markdown(f"<div class='note'><b>Reading it.</b> Both engines lean toward a hold with a meaningful chance of a 25bp hike. "
                f"The likely dissenters are the same hawks who dissented in July and October, plus Cook. The 20-year model on its own, "
                f"which has not read this month's data, says a hike ({v5h['p_hike']:.0%}), but it also said about 80% at every 2026 meeting, "
                f"including the July and October holds, so it carries little signal by itself. The market was at about 80% for a hike when this was registered and is near 94% for a 25bp hike now, so it sits well "
                f"above both engines; the desk note tab shows the gap.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ The committee
with tabs[1]:
    section("Committee map", "Each voter's probability of preferring each action in December, with their dissent probability")
    order = sorted(members, key=lambda m: -sum(mem["members"][m]["pref_probs"][a] * STEPS[a] for a in ACTIONS))
    z = [[mem["members"][m]["pref_probs"][a] for a in ACTIONS] for m in order]
    ylab = [f"{mem['members'][m]['name'].split()[-1]}" for m in order]
    fig = go.Figure(go.Heatmap(z=z, x=[LABEL[a] for a in ACTIONS], y=ylab, zmin=0, zmax=1,
                               colorscale=[[0, "#0e1a30"], [0.35, "#184f95"], [0.7, "#3987e5"], [1, "#9ec5f4"]],
                               text=[[f"{v:.0%}" if v >= 0.04 else "" for v in row] for row in z], texttemplate="%{text}",
                               textfont=dict(color=TEXT, size=12), xgap=3, ygap=3, showscale=False,
                               hovertemplate="%{y}: %{x} %{z:.0%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig2 = go.Figure(go.Bar(y=ylab, x=[v4["dissent_rate"].get(m, 0) for m in order], orientation="h", marker_color=AQUA, marker_line_width=0,
                            text=[f"{v4['dissent_rate'].get(m, 0):.0%}" for m in order], textposition="outside", textfont=dict(color=TEXT2),
                            hovertemplate="%{y}: %{x:.0%} dissent<extra></extra>"))
    fig2.update_yaxes(autorange="reversed", showticklabels=False)
    fig2.update_xaxes(tickformat=".0%", range=[0, 0.5])
    a, b = st.columns([2.2, 1])
    with a:
        show(fig, 430, legend=False)
        st.caption("Sorted from most hawkish (top) to least, by expected preferred move.")
    with b:
        show(fig2, 430, legend=False)
        st.caption("Dissent probability (v4).")

    section("Voter profile")
    def voter_panel(pick):
        info = mem["members"][pick]
        a, b = st.columns([1, 1.2])
        with a:
            st.markdown(f"<div style='font-size:1.4rem;font-weight:650;color:{TEXT}'>{info['name']}</div><span class='tag'>{info['role']}</span>"
                        f"<span class='tag'>{info['samples']} independent readings</span>", unsafe_allow_html=True)
            fig = go.Figure(go.Bar(x=[LABEL[x] for x in ACTIONS], y=[info["pref_probs"][x] for x in ACTIONS], marker_color=BLUE,
                                   marker_line_width=0, text=[f"{info['pref_probs'][x]:.0%}" for x in ACTIONS], textposition="outside",
                                   textfont=dict(color=TEXT2), hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
            fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
            st.markdown("<div class='sub' style='margin-top:.8rem'>What they want in December, per the AI reading of their record and the data pack</div>", unsafe_allow_html=True)
            show(fig, 230, legend=False)
            evq = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}\)\s*$", "", info["evidence"]).strip().strip('"“”').strip()
            badge = "<span class='tag ok'>quote verified word for word</span>" if info["evidence_verified"] else "<span class='tag'>quote not verified</span>"
            st.markdown(f"<div class='quote'>“{evq}”</div>{badge}", unsafe_allow_html=True)
            st.markdown(f"<p class='muted' style='margin-top:.6rem'>{info['rationale']}</p>", unsafe_allow_html=True)
            d4, d5 = v4["dissent_rate"].get(pick, 0), v5["dissent_rate"].get(pick, 0)
            st.markdown(f"Dissent probability in December: **{d4:.0%}** (v4), **{d5:.0%}** (v5)")
        with b:
            im = ideal["members"].get(pick)
            if im:
                st.markdown("<div class='sub'>Hawkishness relative to the committee, 2006 to now (posterior mean and 90% band, in 25bp steps)</div>", unsafe_allow_html=True)
                mt = ideal["meetings"]
                obs = set(im["observed"])
                mean = [im["path_mean"][i] if i in obs else None for i in range(len(mt))]
                lo = [im["path_mean"][i] - 1.645 * im["path_sd"][i] for i in range(len(mt))]
                hi = [im["path_mean"][i] + 1.645 * im["path_sd"][i] for i in range(len(mt))]
                fig = go.Figure()
                segs, cur = [], []
                for i in sorted(obs):
                    if cur and i != cur[-1] + 1:
                        segs.append(cur)
                        cur = []
                    cur.append(i)
                if cur:
                    segs.append(cur)
                for sg in segs:
                    xs = [mt[i] for i in sg]
                    fig.add_scatter(x=xs + xs[::-1], y=[hi[i] for i in sg] + [lo[i] for i in sg][::-1], fill="toself", mode="lines",
                                    fillcolor="rgba(57,135,229,0.18)", line=dict(width=0), hoverinfo="skip", showlegend=False)
                fig.add_scatter(x=mt, y=mean, mode="lines", line=dict(color=BLUE, width=2), name="hawkishness", connectgaps=False,
                                hovertemplate="%{x}: %{y:+.2f} steps<extra></extra>")
                fig.add_hline(y=0, line_color=MUTED, line_width=1)
                show(fig, 260, legend=False)
                t = im["tau_steps"]
                st.markdown(f"Dissent threshold: **{t[0]:.1f}** (90% range {t[1]:.1f} to {t[2]:.1f}), in 25bp steps. Lower means quicker to dissent. "
                            f"Past dissents on record: **{im['dissents']}**.")
            hl = trans.get(pick, [])
            if hl:
                st.markdown("<div class='sub' style='margin-top:.8rem'>In the meeting room (FOMC transcripts, released with a 5-year lag)</div>", unsafe_allow_html=True)
                for h in hl[-4:]:
                    lean = {-2: "argued for much easier policy", -1: "leaned easier", 1: "leaned tighter", 2: "argued for much tighter policy"}.get(h["stance"], "supported")
                    st.markdown(f"<div class='quote'>“{h['quote']}”</div><span class='muted'>{h['date']} · {lean}"
                                f"{' · voiced disagreement' if h['disagreed'] else ''}</span>", unsafe_allow_html=True)

    voter_label = lambda m: f"{mem['members'][m]['name']} ({mem['members'][m]['role']})"  # noqa: E731
    if STATIC:  # a static page cannot re-run on a click, so draw every voter and switch between them in the browser
        st.switch([(m, voter_label(m), (lambda m=m: voter_panel(m))) for m in members])
    else:
        voter_panel(st.selectbox("Voter", members, format_func=voter_label, label_visibility="collapsed"))

# ------------------------------------------------------------------ Twenty years
with tabs[2]:
    n_meet = len(ideal["meetings"])
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Meetings modelled", f"{n_meet}", f"{ideal['meetings'][0][:4]} to {ideal['meetings'][-1][:4]}", BLUE)
    kpi(c2, "People", f"{len(ideal['members'])}", "voters and non-voting participants", ORANGE)
    kpi(c3, "Committee persistence", f"{ideal['rho']:.2f}", "how long a desired move lasts", AQUA)
    kpi(c4, "Desired move now", f"{ideal['committee_desired_move_steps'][-1]:+.1f}",
        "steps of 25bp, from speeches", YELLOW)

    section("How the Committee has moved, 2006 to 2026",
            "Each member's hawkishness relative to the rest, estimated jointly from votes, transcripts and speeches "
            "by a Bayesian dynamic ideal-point model (the Martin-Quinn method used for Supreme Court justices)")
    choices = sorted(ideal["members"], key=lambda m: -ideal["members"][m]["n_obs"])
    default = [m for m in ["warsh", "powell", "hoenig", "hammack", "bowman"] if m in ideal["members"]]
    if STATIC:  # start with the default few; click a name in the legend to show or hide the others
        sel = (default + [m for m in choices if m not in default])[:24]
    else:
        sel = st.multiselect("Members (up to 6)", choices, default=default, max_selections=6, label_visibility="collapsed")
    fig = go.Figure()
    mt = ideal["meetings"]
    for k, m in enumerate(sel):
        im = ideal["members"][m]
        obs = set(im["observed"])
        y = [im["path_mean"][i] if i in obs else None for i in range(len(mt))]
        fig.add_scatter(x=mt, y=y, name=m.title(), mode="lines", line=dict(color=SERIES[k % len(SERIES)], width=2.2), connectgaps=False,
                        visible=True if (not STATIC or m in default) else "legendonly",
                        hovertemplate=m.title() + " %{x}: %{y:+.2f}<extra></extra>")
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.update_yaxes(title="hawkish up · dovish down (25bp steps vs committee)")
    show(fig, 380)

    a, b = st.columns(2)
    with a:
        section("Dissents at every meeting since 2006", "Red: wanted tighter. Blue: wanted easier.")
        meet = [d["meeting"] for d in dis]
        hawk = [d["hawk"] for d in dis]
        dove = [d["dove"] for d in dis]
        names = [", ".join(d["names"]) for d in dis]
        fig = go.Figure()
        fig.add_bar(x=meet, y=hawk, name="wanted tighter", marker_color=RED, marker_line_width=0, hovertext=names,
                    hovertemplate="%{x}: %{y} hawkish<br>%{hovertext}<extra></extra>")
        fig.add_bar(x=meet, y=[-d for d in dove], name="wanted easier", marker_color=BLUE, marker_line_width=0, hovertext=names,
                    customdata=dove, hovertemplate="%{x}: %{customdata} dovish<br>%{hovertext}<extra></extra>")
        fig.update_layout(barmode="relative", bargap=0.1)
        fig.update_yaxes(title="dissents")
        show(fig, 330)
    with b:
        section("Dissent thresholds", "How far from the decision a member must be before dissenting (lower = dissents sooner)")
        tm = [(m, v["tau_steps"]) for m, v in ideal["members"].items() if v["n_obs"] >= 8]
        tm = sorted(tm, key=lambda x: x[1][0])[:18][::-1]
        cur = set(members)
        fig = go.Figure()
        fig.add_scatter(x=[t[1][0] for t in tm], y=[t[0].title() for t in tm], mode="markers",
                        marker=dict(size=10, color=[ORANGE if t[0] in cur else BLUE for t in tm], line=dict(color=BG, width=2)),
                        error_x=dict(type="data", array=[t[1][2] - t[1][0] for t in tm], arrayminus=[t[1][0] - t[1][1] for t in tm],
                                     color=MUTED, thickness=1, width=0),
                        hovertemplate="%{y}: %{x:.1f}<extra></extra>", showlegend=False)
        fig.update_xaxes(type="log", title="threshold (log scale)", tickvals=[1, 2, 5, 10, 20, 50], ticktext=["1", "2", "5", "10", "20", "50"])
        fig.update_yaxes(tickmode="array", tickvals=[t[0].title() for t in tm])
        show(fig, 330, legend=False)
        st.caption("18 lowest thresholds. Orange: on the Committee now. Thresholds from 2025 onward are estimated separately and "
                   "came out about 40% lower: dissent norms have loosened.")

# ------------------------------------------------------------------ Track record
with tabs[3]:
    st.markdown("<div class='note warn'><b>How to read this.</b> July, September and October 2026 are after the model's knowledge "
                "cutoff, so it cannot have memorised them. Three meetings is a tiny sample and the engines were chosen on these same "
                "meetings, so treat it as validation, not a test. The clean test is December, registered before the meeting.</div>", unsafe_allow_html=True)
    names = {"v4": "v4 · LLM committee (main)", "v5_llm": "v5 · LLM + 20-year dissent model", "v5_fused": "v5 · fused",
             "v5_history": "v5 · 20-year model only"}
    rows = []
    for e, label in names.items():
        ll = [h["engines"][e]["logloss"] for h in hold if e in h["engines"]]
        br = [h["engines"][e]["brier"] for h in hold if e in h["engines"]]
        if ll:
            rows.append([label, (f"{np.mean(ll):.2f}", float(np.mean(ll))), (f"{np.mean(br):.3f}", float(np.mean(br)))])
    ml = [h["market_logloss"] for h in hold if "market_logloss" in h]
    if ml:
        rows.append(["Market (Bloomberg WIRP, day before)", (f"{np.mean(ml):.2f}", float(np.mean(ml))), ("n/a", None)])
    rows.append(["Baseline: nobody dissents", ("n/a", None), (f"{np.mean([h['brier_none'] for h in hold]):.3f}", float(np.mean([h['brier_none'] for h in hold])))])
    rows.append(["Baseline: each member's own dissent history", ("n/a", None), (f"{np.mean([h['brier_history'] for h in hold]):.3f}", float(np.mean([h['brier_history'] for h in hold])))])
    section("Scorecard", "Lower is better. The best score in each column is highlighted. A decision log loss of 0.69 is a coin flip.")
    st.markdown(table(["Engine", "Decision log loss", "Dissent Brier"], rows, best_cols=(1, 2)), unsafe_allow_html=True)

    section("Probability given to what actually happened", "Higher is better, one group per meeting")
    fig = go.Figure()
    xs = [f"{h['meeting']}<br>actual: {LABEL[h['actual']]}" for h in hold]
    fig.add_bar(x=xs, y=[h["engines"].get("v4", {}).get("probs", {}).get(h["actual"], 0) for h in hold], name="v4", marker_color=BLUE, marker_line_width=0)
    fig.add_bar(x=xs, y=[h["engines"].get("v5_fused", {}).get("probs", {}).get(h["actual"], 0) for h in hold], name="v5 fused", marker_color=ORANGE, marker_line_width=0)
    fig.add_bar(x=xs, y=[(h["market_hike"] if h["actual"].startswith("hike") else 1 - h["market_hike"]) if h.get("market_hike") is not None else 0 for h in hold],
                name="market", marker_color=AQUA, marker_line_width=0)
    fig.update_layout(barmode="group", bargap=0.35)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    show(fig, 330)
    st.markdown("<div class='note'><b>Honest read.</b> The market beat every version on the decision, mainly in September, when it priced a "
                "hike at 91% and the models sat near a coin flip. In July the model was better than the market. On dissents the models "
                "beat 'nobody dissents' and roughly tie each member's own history, and they put the real dissenters near the top. "
                "The market has no view on dissents at all, which is where this adds information.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ Trade ideas
with tabs[4]:
    st.markdown("<div class='note'><b>From disagreement to an options view (illustrative).</b> Where the model and the market disagree about "
                "December, the gap can be expressed with a defined-risk structure. A 25bp-wide put spread on the fed funds future that settles on "
                "the post-meeting average rate pays about 25bp if the Committee hikes 25 and nothing if it holds. Its fair price is roughly "
                "P(hike) times 25bp, so its value under the model versus its cost at market pricing is the edge, if the model is right.</div>", unsafe_allow_html=True)
    if STATIC:  # the sliders become a small script in the page; same arithmetic as below
        st.spread_calculator(v4["decision_probs"], v5["decision_probs"], dict(BLUE=BLUE, ORANGE=ORANGE, AQUA=AQUA, YELLOW=YELLOW, RED=RED, MUTED=MUTED, TEXT2=TEXT2),
                             json.loads(style(go.Figure(), 320, False).to_json())["layout"])
    else:
        c1, c2, c3 = st.columns(3)
        mkt = c1.slider("Market P(hike in December)", 0.0, 1.0, 0.30, 0.01, help="Enter from Bloomberg WIRP or fed funds futures on the day.")
        eng = c2.radio("Model", ["v4", "v5 fused"], horizontal=True)
        r = v4 if eng == "v4" else v5
        width = c3.number_input("Spread width (bp)", 5, 50, 25, 5)
        p25, p50 = r["decision_probs"]["hike_25"], r["decision_probs"]["hike_50"]
        model_val = (p25 + p50) * width
        cost = mkt * width
        edge = model_val - cost
        a, b, c, d = st.columns(4)
        kpi(a, "Value under the model", f"{model_val:.1f} bp", f"P(hike) {p25 + p50:.0%}", BLUE)
        kpi(b, "Cost at market pricing", f"{cost:.1f} bp", f"P(hike) {mkt:.0%}", ORANGE)
        kpi(c, "Edge per spread", f"{edge:+.1f} bp", "positive: model says buy the hike spread", AQUA if edge >= 0 else RED)
        kpi(d, "Chance the spread pays", f"{p25 + p50:.0%}", f"worth buying only if P(hike) is above {mkt:.0%}", YELLOW)
        scen = ["Cut 25", "Hold", "Hike 25", "Hike 50"]
        pay = [0, 0, width, width]
        probs = [r["decision_probs"]["cut_25"], r["decision_probs"]["hold"], p25, p50]
        section("Payoff at expiry", "Long the hike spread, in bp per spread, with the model's probability of each outcome")
        fig = go.Figure()
        fig.add_bar(x=scen, y=[p - cost for p in pay], marker_color=[RED if p - cost < 0 else AQUA for p in pay], marker_line_width=0,
                    text=[f"{p - cost:+.1f}bp<br>model prob {q:.0%}" for p, q in zip(pay, probs)], textposition="outside",
                    textfont=dict(color=TEXT2), hovertemplate="%{x}: P&L %{y:+.1f}bp<extra></extra>")
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        fig.update_yaxes(title="P&L, bp per spread")
        show(fig, 320, legend=False)
    st.markdown(f"<div class='note'><b>A second idea: the size of the split.</b> The model expects {v4['expected_dissents']:.1f} dissents in "
                "December (v4). A visibly split vote tends to come with a less predictable statement and press conference, which argues against "
                "selling short-dated rates volatility into the meeting even if the decision itself looks priced.</div>", unsafe_allow_html=True)
    st.caption("Illustrative only: ignores bid/ask, the exact settlement mechanics of the contract chosen, and the possibility of an "
               "intermeeting move. Not a recommendation.")

# ------------------------------------------------------------------ Method and limits
with tabs[5]:
    section("How it works")
    steps = [("01", "Corpus", "FOMC statements, minutes, press conferences, transcripts (2006 to 2020), every vote since 2006, and Board and Reserve Bank speeches. All public and dated."),
             ("02", "Claims", "An LLM pulls each speaker's stated views as scored claims with an exact quote. Every quote is checked word for word against the source; unverified quotes are dropped."),
             ("03", "Transcripts", "For about 1,250 member-meetings the LLM scored what each person argued for in the room, relative to what the Committee adopted. This is where private disagreement shows up."),
             ("04", "20-year model", "Each member's hawkishness drifts slowly, the Committee has a desired move at each meeting, and votes, transcripts and speeches are noisy readings of both. Every member has a dissent threshold. Gibbs sampling, tested on simulated data with known answers."),
             ("05", "This month", "For each voter, an LLM reads their evidence card and the pre-meeting data pack and gives a probability for each action, several independent times."),
             ("06", "The vote", "Tens of thousands of simulated meetings. The Chair proposes his preference if a majority would back it, otherwise moves toward the median. Members dissent when the decision is beyond their threshold.")]
    for row in (steps[:3], steps[3:]):
        cols = st.columns(3)
        for col, (n, h, bd) in zip(cols, row):
            col.markdown(f"<div class='step'><div class='n'>{n}</div><div class='h'>{h}</div><div class='b'>{bd}</div></div>", unsafe_allow_html=True)
        st.write("")
    a, b = st.columns(2)
    with a:
        section("Guardrails")
        st.markdown("- **Leakage scan:** no text dated after the information cutoff reaches the model, and validation meetings are after its knowledge cutoff.\n"
                    "- **Market blinding:** the model never sees market odds, so model versus market is a real comparison.\n"
                    "- **Reproducibility:** input fingerprints, validated replies, a spend ledger with a hard cap, a version guard on model fits.\n"
                    "- **Honesty:** baselines in every scorecard, and forecasts registered in git before the meeting. Registered files are never edited.")
    with b:
        section("Limits")
        st.markdown("- Three validation meetings is a tiny sample, and the market was better on decisions.\n"
                    "- Speech tone is a weak guide to action in 2026: talk is more hawkish than the votes.\n"
                    "- Reserve Bank presidents' records are thinner than Governors', and transcripts stop in 2020.\n"
                    f"- LLM spend logged by the ledger: ${status['ledger_spend']:.2f} (earlier runs are in the API console).")

    # ---------------------------------------------------------------- stress tests
    try:
        sx = load("stress")
    except Exception:
        sx = None
    if sx:
        section("Stress tests", "Same December forecast, one thing changed at a time. No new AI calls, nothing registered or overwritten")
        ok = [r for r in sx["run_to_run"] if not r.get("failed")]
        bad = [r for r in sx["run_to_run"] if r.get("failed")]
        pct = lambda v: f"{v:.0%}"  # noqa: E731
        fw, bt = sx["fusion_weight"], sx["beta"]
        hit = sx["what_it_takes"]["reaches_market_at"]
        pv = sx["pivotal"]["delta_if_voter_forced_to_hike"]
        rows = [
            ["Same prompts, different runs (v4)", " / ".join(pct(r["p_hike"]) for r in ok), f"{len(ok)} runs agree within {100 * (max(r['p_hike'] for r in ok) - min(r['p_hike'] for r in ok)):.0f} points" + (f"; {len(bad)} failed run rejected by the validator" if bad else "")],
            ["Committee-wide shock 0 / 0.5 / 1.0 (v4)", " / ".join(pct(bt[k]["p_hike"]) for k in ("0.0", "0.5", "1.0")), "Barely matters"],
            ["Weight on the AI reading, 0 / 50 / 75 / 93 / 100% (v5)", " / ".join(pct(fw[k]["p_hike"]) for k in ("0.0", "0.5", "0.75", "0.93", "1.0")), "The v5 number is very sensitive to this weight"],
            [f"Chair ({sx['chair']['chair'].title()}) forced to hike / hold", f"{pct(sx['chair']['forced']['hike']['p_hike'])} / {pct(sx['chair']['forced']['hold']['p_hike'])}", f"His own reading is {pct(sx['chair']['own_reading_p_hike'])} for a hike"],
            ["Any one other voter forced to hike", f"+{max(0, max(pv.values())) * 100:.0f} points at most", "No other single voter moves the decision"],
        ]
        if hit:
            rows.append(["Every voter's reading shifted toward hawkish until it matches the market", f"{sx['what_it_takes']['base_avg_voter_move_steps']:+.1f} to {hit['avg_voter_move_steps']:+.1f} steps", "The average wanted move would have to roughly double (a step is 25bp)"])
        st.markdown(table(["Test", "P(hike)", "Read"], rows), unsafe_allow_html=True)
        st.markdown(f"<div class='note'><b>What this says.</b> The decision in the model is mostly the Chair. The AI reads {sx['chair']['chair'].title()} at about "
                    f"{pct(sx['chair']['own_reading_p_hike'])} for a hike, steadily across its samples ({pct(sx['chair']['chair_sample_range'][0])} to {pct(sx['chair']['chair_sample_range'][1])}), "
                    f"while the other eleven voters' readings average about {pct(sx['chair']['others_mean_p_hike'])}. "
                    "So the gap to the market is largely the gap in how the AI reads one person, and the v5 headline depends heavily on how much weight the "
                    "20-year model gets. Those are the two places to look first when December comes in.</div>", unsafe_allow_html=True)
        try:
            pvx = load("prompt_variants")
        except Exception:
            pvx = None
        if pvx:
            st.markdown("**Prompt wording test (new AI calls, Chair only).** Same evidence, seven ways of asking, 12 samples each. The other eleven voters are held fixed.")
            prow = [[r["what"], pct(r["warsh_hike"]), pct(r["committee_p_hike"])] for r in pvx["rows"] if "warsh_hike" in r]
            st.markdown(table(["Wording", f"{sx['chair']['chair'].title()} P(hike)", "Committee P(hike)"], prow), unsafe_allow_html=True)
            lo, hi = pvx["range_committee"]
            st.markdown(f"<div class='note'><b>What this says.</b> Wording moves the committee number between {pct(lo)} and {pct(hi)}. "
                        f"That is a real band of about {100 * (hi - lo):.0f} points, so the point forecast should be read with it, but no wording got near the market's 79.5% at the time, or the roughly 94% it is now. "
                        "The gap to the market is not a prompt artifact. The largest shift came from the shorter, neutral system prompt, which drops the research-forecast framing.</div>", unsafe_allow_html=True)
        try:
            mm = load("macro_model")
        except Exception:
            mm = None
        if mm:
            wf, dc = mm["walk_forward"], mm["december"]
            st.markdown("**Macro reaction function (a second, independent engine).** Fitted on every FOMC meeting since 2006 from inflation, unemployment, payrolls, financial conditions, the balance sheet, oil and a Taylor-rule gap. "
                        "Walk forward, so each meeting is predicted from earlier meetings only. It never sees market prices or the AI readings.")
            mk_ = {}
            try:
                import pandas as _pd
                mk_ = _pd.read_csv("data/market_probs.csv").set_index("meeting")["hike_prob"].to_dict()
            except Exception:
                pass
            rows_m = [[r["meeting"], "hike" if r["y"] == 1 else "hold", f"{r['p_hike']:.0%}", (f"{mk_[r['meeting']]:.0%}" if r["meeting"] in mk_ else "")] for r in mm["meetings_2026"][-3:]]
            rows_m.append(["2026-12-09", "not yet known", f"{dc['p_hike']:.0%}", (f"{mlast['hike_25'] + mlast['hike_50']:.0%} (futures-implied, {mlast['date']})" if mlast else "about 77 to 80%")])
            st.markdown(table(["Meeting", "Outcome", "Macro model P(hike)", "Market P(hike)"], rows_m), unsafe_allow_html=True)
            st.markdown(f"<div class='note'><b>What this says.</b> Over {wf['n']} meetings since 2013 it beats a base-rate guess (log loss {wf['log_loss_model']:.2f} against {wf['log_loss_base_rate']:.2f}), "
                        f"but it gave only {wf['avg_p_hike_on_hikes']:.0%} on average to the {wf['n_hikes']} hikes, and it missed September 2026 ({[r['p_hike'] for r in mm['meetings_2026'] if r['meeting'] == '2026-09-16'][0]:.0%}). "
                        f"For December it says {dc['p_hike']:.0%}, below the AI committee. Macro data alone do not explain why the market prices a hike. The likely missing piece is what the Committee has signaled, "
                        "which a macro rule cannot read. About 25 hikes in 20 years, so wide error bars. It is not fused into any forecast.</div>", unsafe_allow_html=True)
            if mm.get("point_in_time"):
                wl = mm["walk_forward_latest_vintage"]
                st.markdown(f"<div class='muted'><b>Point in time.</b> Core PCE, unemployment, payrolls, the CBO natural rate and the financial conditions index are revised after release, "
                            f"so each meeting here sees them as they stood the day before, from ALFRED vintages, not today's revised values. Log loss {wf['log_loss_model']:.3f} point in time "
                            f"against {wl['log_loss_model']:.3f} on latest-vintage data: revision leakage does not drive the result. The natural rate and the financial conditions index only have vintages from 2011, "
                            f"so earlier meetings use their earliest vintage. The December figure uses data known {dc['asof']}.</div>", unsafe_allow_html=True)
