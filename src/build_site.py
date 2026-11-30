"""Build the static GitHub Pages version of the dashboard.

    python src/build_site.py            # writes site/index.html

Runs app/streamlit_app.py unchanged against a small stand-in for the streamlit module and writes one
self-contained HTML page (charts drawn by Plotly.js). The page and the Streamlit app share one source,
so they cannot drift apart. Needs only numpy and plotly: no streamlit, no API keys.

Where the app uses a widget that needs a server, the app has a STATIC branch:
  voter dropdown      -> every voter is drawn, a <select> shows one at a time      (st.switch)
  member multiselect  -> every member is drawn, click a name in the legend to hide  (plain plotly)
  spread calculator   -> sliders become a small script with the same arithmetic    (st.spread_calculator)
"""
import html
import json
import re
import runpy
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app" / "streamlit_app.py"
OUT = ROOT / "site" / "index.html"

# Pinned, with its integrity hash, so the CDN cannot change what the page runs.
PLOTLY = ("https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.0/plotly.min.js",
          "sha384-TAqBiqItCr14J//ULLD26bSQ8Z6uPnlisSwkvWaqP8SCSiDkgR8jNknuAv8uxSOT")


# ------------------------------------------------------------------ page elements
class Box:
    """A vertical stack. Supports `with box:` and box.markdown(...) like a streamlit container."""

    def __init__(self, cls="box", attrs=""):
        self.cls, self.attrs, self.parts = cls, attrs, []

    def add(self, part):
        self.parts.append(part)

    def render(self):
        inner = "".join(p if isinstance(p, str) else p.render() for p in self.parts)
        return f'<div class="{self.cls}"{self.attrs}>{inner}</div>'

    def __enter__(self):
        STACK.append(self)
        return self

    def __exit__(self, *exc):
        STACK.pop()

    def markdown(self, body, unsafe_allow_html=False, **kw):
        if not unsafe_allow_html or not body.lstrip().startswith("<style"):
            self.add(el(md(body, unsafe_allow_html)))
        else:
            CSS.append(re.sub(r"</?style>", "", body))

    def caption(self, body, **kw):
        self.add(el(f'<div class="cap">{inline(html.escape(body, quote=False))}</div>'))

    def plotly_chart(self, fig, **kw):
        self.add(el(plot_div(fig)))


class Grid:
    def __init__(self, widths):
        self.widths = widths
        self.cols = [Box("col") for _ in widths]

    def render(self):
        tpl = " ".join(f"minmax(0,{w}fr)" for w in self.widths)
        return f'<div class="grid" style="grid-template-columns:{tpl}">' + "".join(c.render() for c in self.cols) + "</div>"


class Tabs:
    def __init__(self, labels):
        self.labels = labels
        self.panels = [Box("box tabpanel", f' data-i="{i}"' + ("" if i == 0 else " hidden")) for i in range(len(labels))]

    def render(self):
        bar = "".join(f'<button class="tabbtn" data-i="{i}" aria-selected="{"true" if i == 0 else "false"}">{html.escape(t)}</button>'
                      for i, t in enumerate(self.labels))
        return f'<div class="tabs"><div class="tabbar">{bar}</div>' + "".join(p.render() for p in self.panels) + "</div>"


class Switch:
    """A <select> that shows one pre-drawn panel at a time."""

    def __init__(self, items):
        self.items = []
        for k, label, fn in items:
            box = Box("box swp", f' data-k="{html.escape(k)}"' + ("" if not self.items else " hidden"))
            with box:
                fn()
            self.items.append((k, label, box))

    def render(self):
        opts = "".join(f'<option value="{html.escape(k)}">{html.escape(label)}</option>' for k, label, _ in self.items)
        return (f'<div class="switch box"><select class="sw" aria-label="Voter">{opts}</select>'
                + "".join(b.render() for _, _, b in self.items) + "</div>")


STACK, CSS, PLOTS = [], [], []
META = {"title": "Synthetic FOMC"}
CALC = {}


def cur():
    return STACK[-1]


def el(s):
    return f'<div class="el">{s}</div>'


def inline(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2" rel="noopener">\1</a>', s)


def md(body, unsafe=False):
    """Raw HTML passes through. Plain markdown gets bold, code, links, paragraphs and bullet lists."""
    if unsafe:  # wide tables scroll sideways inside their own box instead of widening the page on a phone
        body = re.sub(r"(<table.*?</table>)", r'<div class="scroll">\1</div>', body, flags=re.S)
        return f'<div class="stMarkdown">{body}</div>'
    out, items = [], []

    def flush():
        if items:
            out.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")
            items.clear()

    for line in body.strip("\n").split("\n"):
        line = line.rstrip()
        if line.startswith("- "):
            items.append(inline(html.escape(line[2:], quote=False)))
        elif line.strip():
            flush()
            out.append(f"<p>{inline(html.escape(line, quote=False))}</p>")
    flush()
    return f'<div class="stMarkdown">{"".join(out)}</div>'


def plot_div(fig):
    pid = f"p{len(PLOTS)}"
    PLOTS.append((pid, fig.to_json()))
    return f'<div class="plot" id="{pid}" style="height:{int(fig.layout.height or 320)}px"></div>'


# ------------------------------------------------------------------ stand-in for streamlit
def make_streamlit():
    st = types.ModuleType("streamlit")
    st.IS_STATIC = True
    st.set_page_config = lambda page_title="Synthetic FOMC", **kw: META.update(title=page_title)
    st.cache_data = lambda f=None, **kw: (f if f else (lambda g: g))
    st.markdown = lambda body, unsafe_allow_html=False, **kw: cur().markdown(body, unsafe_allow_html)
    st.caption = lambda body, **kw: cur().caption(body)
    st.write = lambda body="", **kw: cur().add(el('<div class="gap"></div>' if not body else md(str(body))))
    st.info = lambda body, **kw: cur().add(el(f'<div class="note">{html.escape(body, quote=False)}</div>'))
    st.plotly_chart = lambda fig, **kw: cur().plotly_chart(fig)

    def tabs(labels):
        t = Tabs(labels)
        cur().add(t)
        return t.panels

    def columns(spec, **kw):
        g = Grid([1] * spec if isinstance(spec, int) else list(spec))
        cur().add(g)
        return g.cols

    def switch(items):
        cur().add(Switch(items))

    def spread_calculator(m4, m5, colors, layout):
        CALC.update(models={"v4": m4, "v5": m5}, colors=colors, layout=layout)
        cur().add(el(CALC_HTML))

    st.tabs, st.columns, st.switch, st.spread_calculator = tabs, columns, switch, spread_calculator

    def missing(name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise NotImplementedError(f"st.{name} has no static version. Add a STATIC branch to the app and support it in src/build_site.py.")

    st.__getattr__ = missing
    return st


CALC_HTML = """
<div class="grid" style="grid-template-columns:repeat(3,minmax(0,1fr))">
  <div class="col"><label class="lab" for="c-mkt">Market P(hike in December): <b id="c-mktv">0.30</b></label>
    <input type="range" id="c-mkt" min="0" max="1" step="0.01" value="0.30">
    <div class="cap">Enter from Bloomberg WIRP or fed funds futures on the day.</div></div>
  <div class="col"><span class="lab">Model</span>
    <div><label><input type="radio" name="c-eng" value="v4" checked> v4</label>&nbsp;&nbsp;<label><input type="radio" name="c-eng" value="v5"> v5 fused</label></div></div>
  <div class="col"><label class="lab" for="c-w">Spread width (bp)</label><input type="number" id="c-w" min="5" max="50" step="5" value="25"></div>
</div>
<div id="c-kpis" class="grid" style="grid-template-columns:repeat(4,minmax(0,1fr));margin:1rem 0 1.4rem"></div>
<div class="sec">Payoff at expiry</div><div class="sub">Long the hike spread, in bp per spread, with the model's probability of each outcome</div>
<div class="plot" id="calcplot" style="height:320px"></div>
"""

CALC_JS = """
function calc(){
  const C=CALC.colors, r=CALC.models[document.querySelector('input[name=c-eng]:checked').value];
  const mkt=+document.getElementById('c-mkt').value, w=+document.getElementById('c-w').value||25;
  document.getElementById('c-mktv').textContent=mkt.toFixed(2);
  const p25=r.hike_25, p50=r.hike_50, mv=(p25+p50)*w, cost=mkt*w, edge=mv-cost;
  const pct=v=>Math.round(v*100)+'%', sg=v=>(v>=0?'+':'')+v.toFixed(1);
  const k=(label,val,sub,col)=>`<div class='kpi'><div class='bar' style='background:${col}'></div><div class='l'>${label}</div><div class='v'>${val}</div><div class='s'>${sub}</div></div>`;
  document.getElementById('c-kpis').innerHTML=
    k('Value under the model',mv.toFixed(1)+' bp','P(hike) '+pct(p25+p50),C.BLUE)+
    k('Cost at market pricing',cost.toFixed(1)+' bp','P(hike) '+pct(mkt),C.ORANGE)+
    k('Edge per spread',sg(edge)+' bp','positive: model says buy the hike spread',edge>=0?C.AQUA:C.RED)+
    k('Chance the spread pays',pct(p25+p50),'worth buying only if P(hike) is above '+pct(mkt),C.YELLOW);
  const pay=[0,0,w,w], probs=[r.cut_25,r.hold,p25,p50], y=pay.map(p=>p-cost);
  const L=JSON.parse(JSON.stringify(CALC.layout));
  L.yaxis=Object.assign({},L.yaxis,{title:{text:'P&L, bp per spread'}});
  L.margin={l:60,r:12,t:48,b:40};
  const hi=Math.max(...y,0), lo=Math.min(...y,0), pad=((hi-lo)||1)*0.3;
  L.yaxis.range=[lo<0?lo-pad:0, hi>0?hi+pad:pad]; L.yaxis.autorange=false;
  L.shapes=[{type:'line',xref:'paper',x0:0,x1:1,yref:'y',y0:0,y1:0,line:{color:C.MUTED,width:1}}];
  Plotly.react('calcplot',[{type:'bar',x:['Cut 25','Hold','Hike 25','Hike 50'],y:y,marker:{color:y.map(v=>v<0?C.RED:C.AQUA),line:{width:0}},
    text:y.map((v,i)=>sg(v)+'bp<br>model prob '+pct(probs[i])),textposition:'outside',cliponaxis:false,textfont:{color:C.TEXT2},
    hovertemplate:'%{x}: P&L %{y:+.1f}bp<extra></extra>'}],L,{displayModeBar:false,responsive:true});
}
"""

PAGE_JS = """
function initPlots(){
  document.querySelectorAll('.plot:not([data-done])').forEach(function(el){
    if(el.offsetParent===null) return;
    el.dataset.done=1;
    if(el.id==='calcplot'){ calc(); return; }
    var f=PLOTS[el.id]; Plotly.newPlot(el,f.data,f.layout,{displayModeBar:false,responsive:true});
  });
}
function showTab(i){
  document.querySelectorAll('.tabbtn').forEach(function(b){b.setAttribute('aria-selected',b.dataset.i==i?'true':'false');});
  document.querySelectorAll('.tabpanel').forEach(function(p){p.hidden=p.dataset.i!=i;});
  try{history.replaceState(null,'','#tab-'+i);}catch(e){}
  initPlots();
}
document.querySelectorAll('.tabbtn').forEach(function(b){b.onclick=function(){showTab(b.dataset.i);};});
document.querySelectorAll('select.sw').forEach(function(s){
  s.onchange=function(){
    s.closest('.switch').querySelectorAll(':scope>.swp').forEach(function(p){p.hidden=p.dataset.k!==s.value;});
    initPlots();
  };
});
['c-mkt','c-w'].forEach(function(id){var e=document.getElementById(id); if(e) e.oninput=function(){ if(document.getElementById('calcplot').dataset.done) calc(); };});
document.querySelectorAll('input[name=c-eng]').forEach(function(e){e.onchange=function(){ if(document.getElementById('calcplot').dataset.done) calc(); };});
var m=/^#tab-(\\d+)$/.exec(location.hash); showTab(m?+m[1]:0);
"""


def base_css(c):
    return f"""
*,*::before,*::after{{box-sizing:border-box;}}
html,body{{margin:0;background:{c['BG']};}}
body{{font-family:"Source Sans Pro","Source Sans 3",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:16px;line-height:1.5;color:{c['TEXT']};}}
.stApp{{min-height:100vh;}}
.block-container{{box-sizing:border-box;width:100%;margin-left:auto;margin-right:auto;padding-left:1.2rem;padding-right:1.2rem;}}
[hidden]{{display:none !important;}}
.box,.col{{display:flex;flex-direction:column;gap:1rem;min-width:0;}}
.col>.el:only-child{{flex:1;}}
.el{{min-width:0;}}
.grid{{display:grid;gap:1rem;}}
.stMarkdown p{{margin:0 0 .5rem;}} .stMarkdown p:last-child{{margin-bottom:0;}}
.stMarkdown ul{{margin:0;padding-left:1.3rem;}} .stMarkdown li{{margin:.15rem 0;}}
.stMarkdown code, code{{background:{c['CARD']};padding:.05rem .3rem;border-radius:4px;font-size:.88em;}}
a{{color:{c['BLUE']};}}
.cap{{color:{c['MUTED']};font-size:.85rem;}}
.gap{{height:.5rem;}}
.lab{{color:{c['TEXT2']};font-size:.9rem;}}
.tabbar{{display:flex;gap:.3rem;border-bottom:1px solid {c['BORDER']};overflow-x:auto;margin:.4rem 0 1rem;}}
.tabbtn{{background:transparent;border:0;border-bottom:2px solid transparent;color:{c['MUTED']};padding:.6rem 1rem;border-radius:8px 8px 0 0;font:inherit;cursor:pointer;white-space:nowrap;}}
.tabbtn:hover{{color:{c['TEXT']};}}
.tabbtn[aria-selected=true]{{color:{c['TEXT']};background:{c['CARD']};border-bottom-color:{c['BLUE']};}}
select.sw,input[type=number]{{background:{c['CARD']};color:{c['TEXT']};border:1px solid {c['BORDER']};border-radius:8px;padding:.5rem .7rem;font:inherit;max-width:100%;}}
select.sw{{width:100%;max-width:26rem;}}
input[type=range]{{width:100%;accent-color:{c['BLUE']};}}
.plot{{width:100%;}}
.scroll{{overflow-x:auto;max-width:100%;}}
.stMarkdown{{min-width:0;}}
.sw-note{{color:{c['MUTED']};font-size:.8rem;}}
@media (max-width:760px){{.grid{{grid-template-columns:minmax(0,1fr) !important;}} .block-container{{padding-top:2rem !important;}} .title{{font-size:2rem !important;}}}}
"""


def main():
    st = make_streamlit()
    sys.modules["streamlit"] = st
    root = Box("box")
    STACK.append(root)
    ns = runpy.run_path(str(APP), run_name="static_build")
    colors = {k: ns[k] for k in ("BG", "CARD", "BORDER", "TEXT", "TEXT2", "MUTED", "BLUE")}
    body = root.render()
    plots = ",".join(f'"{pid}":{j}' for pid, j in PLOTS).replace("</", "<\\/")
    calc = json.dumps(CALC).replace("</", "<\\/") if CALC else "null"
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    icon = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%F0%9F%8F%9B%3C/text%3E%3C/svg%3E"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(META['title'])}</title><link rel="icon" href="{icon}">
<style>{"".join(CSS)}{base_css(colors)}</style>
<script src="{PLOTLY[0]}" integrity="{PLOTLY[1]}" crossorigin="anonymous"></script>
</head><body>
<div class="stApp"><div class="block-container">{body}
<div class="cap" style="margin-top:2rem">Static page built {built}. The forecast refreshes nightly; the call registered on 3 Nov is never edited.</div>
</div></div>
<script>
const PLOTS={{{plots}}};
const CALC={calc};
{CALC_JS}
{PAGE_JS}
</script></body></html>"""
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  {len(page) / 1e6:.2f} MB, {len(PLOTS)} charts")


if __name__ == "__main__":
    main()
