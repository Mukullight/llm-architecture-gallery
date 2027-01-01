"""Build the GitHub Pages site: a release-calendar index plus one page per architecture.

    python3 scripts/build_site.py [out-dir]      (default: _site)

index.html shows 2024, 2025 and 2026 as month calendars (only months that had a
release), with 2019 in its own block. Each day that had a release links to that architecture's page (a day
with several releases opens a small list). Every architecture page renders the
folder's README.md in the browser: marked for Markdown, KaTeX for the math, Mermaid for the layer flowcharts
overview section only, so dollar amounts elsewhere in the text stay plain.

The imitation-game/ film is a single self-contained page, copied across as it is.
"""
import glob
import html
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALENDAR_YEARS = [2024, 2025, 2026]

CDN = """<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>"""

STYLE = """
:root{--bg:#fbfaf7;--fg:#1d1d1f;--muted:#6b6b70;--line:#e4e1da;--card:#fff;
--l1:#d8e8f7;--l2:#8fbde6;--l3:#3d86c6;--l4:#1c5a94;--accent:#1c5a94}
:root[data-theme=dark]{--bg:#141416;--fg:#ececef;--muted:#9a9aa2;--line:#2c2c31;--card:#1c1c20;
--l1:#1d3247;--l2:#24527c;--l3:#3479b5;--l4:#64a6e0;--accent:#7db6ea;color-scheme:dark}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141416;--fg:#ececef;--muted:#9a9aa2;--line:#2c2c31;--card:#1c1c20;
--l1:#1d3247;--l2:#24527c;--l3:#3479b5;--l4:#64a6e0;--accent:#7db6ea;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Helvetica,Arial,sans-serif}
a{color:var(--accent)}
.wrap{max-width:1180px;margin:0 auto;padding:32px 20px 64px}
"""

INDEX_CSS = """
.wrap{padding-top:40px}
header{position:relative;padding-right:56px}
header h1,header .lede,.eyebrow{max-width:860px}
.eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 10px;font-weight:600}
header h1{font-size:clamp(28px,4vw,40px);line-height:1.12;margin:0 0 12px;letter-spacing:-.02em}
header p.lede{margin:0;color:var(--muted);font-size:16.5px;line-height:1.6}
#theme{position:absolute;top:0;right:0;width:40px;height:40px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--fg);font-size:18px;line-height:1;cursor:pointer}
#theme:hover{border-color:var(--accent)}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:22px 0 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:150px}
.stat b{display:block;font-size:20px;letter-spacing:-.01em;font-variant-numeric:tabular-nums}
.stat span{font-size:12.5px;color:var(--muted)}
.bar{position:sticky;top:0;z-index:5;margin:26px -20px 0;padding:10px 20px;background:color-mix(in srgb,var(--bg) 88%,transparent);
backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.jump{display:flex;gap:6px;flex-wrap:wrap}
.jump a{font-size:13px;text-decoration:none;color:var(--fg);border:1px solid var(--line);background:var(--card);border-radius:999px;padding:4px 11px}
.jump a:hover{border-color:var(--accent);color:var(--accent)}
.jump a small{color:var(--muted);margin-left:4px;font-size:11.5px}
.legend{display:flex;gap:10px;align-items:center;color:var(--muted);font-size:12.5px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:3px}
.search{margin-left:auto}
.search input{font:inherit;font-size:14px;padding:7px 12px;border:1px solid var(--line);border-radius:9px;background:var(--card);color:var(--fg);width:260px}
.search input:focus{outline:2px solid var(--accent);outline-offset:0;border-color:transparent}
section.year{margin-top:44px;scroll-margin-top:70px}
section.year h2{margin:0 0 16px;display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
section.year h2 .yr{font-size:34px;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
section.year h2 small{font-size:14px;color:var(--muted);font-weight:400}
.months{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:16px}
.month{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 14px 12px;transition:opacity .15s}
.month.dim{opacity:.35}
.month h3{font-size:15px;margin:0 0 10px;font-weight:650;display:flex;justify-content:space-between;align-items:center}
.pill{font-size:11.5px;font-weight:600;color:var(--accent);background:var(--l1);border-radius:999px;padding:2px 9px}
.grid{display:grid;grid-template-columns:repeat(7,1fr);gap:3px}
.dow{font-size:10px;color:var(--muted);text-align:center;padding-bottom:3px;font-weight:600;letter-spacing:.03em}
.dow.we{opacity:.6}
.day{aspect-ratio:1;display:flex;align-items:center;justify-content:center;font-size:12px;border-radius:7px;color:var(--muted);position:relative;font-variant-numeric:tabular-nums;opacity:.7}
.day.has{opacity:1;color:#0b2540;font-weight:650;cursor:pointer;text-decoration:none;transition:transform .08s}
.day.c1{background:var(--l1)}.day.c2{background:var(--l2)}.day.c3{background:var(--l3);color:#fff}.day.c4{background:var(--l4);color:#fff}
:root[data-theme=dark] .day.has{color:#fff}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .day.has{color:#fff}}
.day.has:hover,.day.has:focus-visible,.day.hl{outline:2px solid var(--accent);outline-offset:1px;transform:scale(1.06)}
.day.dim{opacity:.15}
.day sup{position:absolute;top:2px;right:3px;font-size:8.5px;font-weight:700}
ul.rel{list-style:none;margin:12px 0 0;padding:10px 0 0;border-top:1px solid var(--line);font-size:13px}
ul.rel li{display:flex;gap:8px;align-items:baseline;padding:2px 0}
ul.rel li.more-hidden{display:none}
.month.open ul.rel li.more-hidden{display:flex}
ul.rel .dd{flex:0 0 22px;text-align:right;color:var(--muted);font-variant-numeric:tabular-nums;font-size:12px}
ul.rel a{color:var(--fg);text-decoration:none;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0}
ul.rel a:hover{color:var(--accent);text-decoration:underline}
ul.rel .co{color:var(--muted);font-size:11.5px;white-space:nowrap}
button.more{margin-top:4px;font:inherit;font-size:12px;color:var(--accent);background:none;border:0;padding:2px 0 0 30px;cursor:pointer}
.solo{grid-template-columns:minmax(270px,320px)}
#pop{position:absolute;z-index:10;background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:0 10px 32px rgba(0,0,0,.2);padding:8px;min-width:260px;display:none}
#pop b{display:block;font-size:12px;color:var(--muted);padding:2px 8px 6px}
#pop a{display:block;padding:6px 8px;border-radius:7px;text-decoration:none;color:var(--fg);font-size:14px}
#pop a:hover,#pop a:focus{background:var(--l1);outline:none}
#pop a span{color:var(--muted);font-size:12px;margin-left:4px}
#tip{position:fixed;pointer-events:none;z-index:11;background:#1d1d1f;color:#fff;font-size:12.5px;line-height:1.45;padding:7px 10px;border-radius:8px;display:none;max-width:340px;box-shadow:0 6px 20px rgba(0,0,0,.25)}
#tip span{opacity:.65}
section.all h2{font-size:22px;margin:0 0 4px}
section.all p{margin:0 0 8px;color:var(--muted);font-size:14px}
table.list{width:100%;border-collapse:collapse;font-size:14px}
table.list td,table.list th{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
table.list th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.05em}
table.list tbody tr:hover{background:var(--card)}
table.list td.d{white-space:nowrap;color:var(--muted);font-variant-numeric:tabular-nums}
table.list td a{text-decoration:none;font-weight:550}
footer{margin-top:48px;padding-top:16px;border-top:1px solid var(--line);color:var(--muted);font-size:13px}
@media (max-width:640px){.search{margin-left:0;width:100%}.search input{width:100%}.legend{display:none}}
"""

PAGE_CSS = """
.wrap{max-width:900px}
nav.top{display:flex;justify-content:space-between;gap:10px;font-size:13.5px;margin-bottom:18px;flex-wrap:wrap}
nav.top a{text-decoration:none}
article img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff}
article table{border-collapse:collapse;display:block;overflow-x:auto;font-size:14px;margin:12px 0}
article th,article td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
article th{background:var(--card)}
article blockquote{margin:12px 0;padding:4px 14px;border-left:3px solid var(--l2);color:var(--muted)}
article h1{font-size:30px;letter-spacing:-.01em;margin:6px 0 8px}
article h2{margin-top:34px;padding-bottom:6px;border-bottom:1px solid var(--line)}
article h3{margin-top:26px}
article code{background:var(--card);border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:90%}
article pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;overflow-x:auto;line-height:1.45}
article pre code{background:none;border:0;padding:0;font-size:13px;white-space:pre}
.katex-display{overflow-x:auto;overflow-y:hidden;padding:4px 0}
.flow{overflow-x:auto;margin:14px 0;padding:14px;border:1px solid var(--line);border-radius:10px;background:var(--card);text-align:center}
.flow svg{max-width:100%;height:auto}
"""


def load(root):
    items = []
    for meta in sorted(glob.glob(os.path.join(root, "[0-9][0-9][0-9]_*", "metadata.json"))):
        folder = os.path.basename(os.path.dirname(meta))
        m = json.load(open(meta))
        items.append({
            "n": int(folder[:3]), "folder": folder, "name": m["name"], "date": m["date"],
            "company": m.get("company", ""), "decoder": m.get("decoder", ""), "scale": m.get("scale", ""),
            "readme": open(os.path.join(root, folder, "README.md")).read(),
        })
    return items


def js_json(obj):
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH = ["January", "February", "March", "April", "May", "June", "July", "August",
         "September", "October", "November", "December"]


def nice(date):
    y, m, d = date.split("-")
    return f"{int(d)} {MON[int(m) - 1]} {y}"


def stats(items):
    from collections import Counter
    days = Counter(it["date"] for it in items)
    months = Counter(it["date"][:7] for it in items)
    bd, bdn = days.most_common(1)[0]
    bm, bmn = months.most_common(1)[0]
    y, m = bm.split("-")
    return [
        (str(len(items)), "architectures"),
        (str(len(days)), "release days"),
        (nice(bd), f"busiest day: {bdn} releases"),
        (f"{MONTH[int(m) - 1]} {y}", f"busiest month: {bmn} releases"),
    ]


def index_html(items):
    data = [{k: it[k] for k in ("n", "folder", "name", "date", "company", "decoder", "scale")} for it in items]
    rows = "\n".join(
        f'<tr data-q="{html.escape((it["name"] + " " + it["company"] + " " + it["decoder"]).lower())}">'
        f'<td class="d">{nice(it["date"])}</td><td><a href="a/{it["folder"]}.html">{html.escape(it["name"])}</a></td>'
        f'<td>{html.escape(it["company"])}</td><td>{html.escape(it["decoder"])}</td><td>{html.escape(it["scale"])}</td></tr>'
        for it in items)
    first, last = items[0], items[-1]
    stat_html = "".join(f'<div class="stat"><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>' for v, k in stats(items))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<script>try{{const t=localStorage.getItem("theme");if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<title>LLM architectures by release day</title>
<meta name="description" content="{len(items)} LLM architectures from Sebastian Raschka's LLM Architecture Gallery, on a release calendar.">
<style>{STYLE}{INDEX_CSS}</style></head>
<body><div class="wrap">
<header><button id="theme" type="button"></button>
<p class="eyebrow">LLM Architecture Gallery · release calendar</p>
<h1>Every LLM architecture, on the day it was released</h1>
<p class="lede">{len(items)} architectures from Sebastian Raschka's <a href="https://sebastianraschka.com/llm-architecture-gallery/">LLM Architecture Gallery</a>,
from {html.escape(first["name"])} ({nice(first["date"])}) to {html.escape(last["name"])} ({nice(last["date"])}).
Pick a day or a name to open the architecture: its diagram, key specs and the math of every layer.</p>
<div class="stats">{stat_html}</div></header>
<div class="bar"><nav class="jump" id="jump" aria-label="Jump to year"></nav>
<div class="legend" aria-hidden="true">Releases per day <span><i style="background:var(--l1)"></i>1</span><span><i style="background:var(--l2)"></i>2</span>
<span><i style="background:var(--l3)"></i>3</span><span><i style="background:var(--l4)"></i>4+</span></div>
<label class="search"><input id="q" type="search" placeholder="Filter: Qwen, DeepSeek, MoE, hybrid…" aria-label="Filter architectures"></label></div>
<div id="cal"></div>
<section class="year all" id="all"><h2>All {len(items)} architectures</h2><p>Oldest first. The filter above applies here too.</p>
<table class="list"><thead><tr><th>Released</th><th>Architecture</th><th>Company</th><th>Decoder</th><th>Scale</th></tr></thead>
<tbody id="rows">{rows}</tbody></table></section>
<footer>All content and diagrams are by Sebastian Raschka. This is an unofficial index that links back to the
<a href="https://sebastianraschka.com/llm-architecture-gallery/">original gallery</a>.</footer>
</div>
<div id="pop" role="dialog" aria-label="Releases on this day"></div><div id="tip" role="tooltip"></div>
<script>
const DATA={js_json(data)};
const YEARS={json.dumps(CALENDAR_YEARS)};
const MONTHS={json.dumps(MONTH)},MON={json.dumps(MON)};
const DOW=["Mo","Tu","We","Th","Fr","Sa","Su"];
const SHOW=5;
const byDate={{}};DATA.forEach(d=>(byDate[d.date]=byDate[d.date]||[]).push(d));
const pad=n=>String(n).padStart(2,"0");
const nice=k=>{{const [y,m,d]=k.split("-");return `${{+d}} ${{MON[+m-1]}} ${{y}}`}};
const esc=s=>s.replace(/[&<>"]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
const hay=d=>(d.name+" "+d.company+" "+d.decoder).toLowerCase();
function monthEl(y,m){{
  const el=document.createElement("div");el.className="month";
  const days=new Date(y,m+1,0).getDate(),start=(new Date(y,m,1).getDay()+6)%7;
  let cells="",rel=[];
  for(let i=0;i<start;i++)cells+="<div></div>";
  for(let d=1;d<=days;d++){{
    const key=`${{y}}-${{pad(m+1)}}-${{pad(d)}}`,list=byDate[key];
    if(!list){{cells+=`<div class="day">${{d}}</div>`;continue}}
    const c=Math.min(list.length,4),href=list.length===1?`a/${{list[0].folder}}.html`:"#";
    const label=`${{nice(key)}}: ${{list.map(x=>x.name).join(", ")}}`;
    cells+=`<a class="day has c${{c}}" href="${{href}}" data-date="${{key}}" aria-label="${{esc(label)}}">${{d}}${{list.length>1?`<sup>${{list.length}}</sup>`:""}}</a>`;
    list.forEach(x=>rel.push([d,x]));
  }}
  const items=rel.map(([d,x],i)=>`<li class="${{i>=SHOW?"more-hidden":""}}" data-date="${{x.date}}" data-q="${{esc(hay(x))}}"><span class="dd">${{d}}</span>`+
    `<a href="a/${{x.folder}}.html" title="${{esc(x.name)}}">${{esc(x.name)}}</a><span class="co">${{esc(x.company)}}</span></li>`).join("");
  const more=rel.length>SHOW?`<button class="more" type="button">+${{rel.length-SHOW}} more</button>`:"";
  el.innerHTML=`<h3>${{MONTHS[m]}} <span class="pill">${{rel.length}}</span></h3>`+
    `<div class="grid">${{DOW.map((x,i)=>`<div class="dow${{i>4?" we":""}}">${{x}}</div>`).join("")}}${{cells}}</div><ul class="rel">${{items}}</ul>${{more}}`;
  return el;
}}
function yearSection(y,months){{
  const s=document.createElement("section");s.className="year";s.id="y"+y;
  const n=DATA.filter(d=>d.date.startsWith(y+"-")).length;
  s.innerHTML=`<h2><span class="yr">${{y}}</span><small>${{n}} architecture${{n>1?"s":""}} · ${{months.length}} month${{months.length>1?"s":""}} with releases</small></h2>`;
  const g=document.createElement("div");g.className="months";
  months.forEach(m=>g.appendChild(monthEl(y,m)));s.appendChild(g);return s;
}}
const cal=document.getElementById("cal"),jump=document.getElementById("jump");
const monthsWith=y=>[...Array(12).keys()].filter(m=>DATA.some(d=>d.date.startsWith(`${{y}}-${{pad(m+1)}}-`)));
// Years before the first calendar year (2019) get their own compact block.
const early=[...new Set(DATA.map(d=>+d.date.slice(0,4)).filter(y=>y<YEARS[0]))];
[...early,...YEARS].forEach(y=>{{
  const ms=monthsWith(y);if(!ms.length)return;
  const s=yearSection(y,ms);if(early.includes(y))s.querySelector(".months").classList.add("solo");cal.appendChild(s);
  const n=DATA.filter(d=>d.date.startsWith(y+"-")).length;
  jump.insertAdjacentHTML("beforeend",`<a href="#y${{y}}">${{y}}<small>${{n}}</small></a>`);
}});
jump.insertAdjacentHTML("beforeend",`<a href="#all">All</a>`);
const themeBtn=document.getElementById("theme"),mq=matchMedia("(prefers-color-scheme: dark)");
const curTheme=()=>document.documentElement.dataset.theme||(mq.matches?"dark":"light");
function paintBtn(){{const d=curTheme()==="dark";themeBtn.textContent=d?"☀":"☾";
  themeBtn.title=themeBtn.ariaLabel=d?"Switch to light mode":"Switch to dark mode"}}
themeBtn.addEventListener("click",()=>{{const t=curTheme()==="dark"?"light":"dark";
  document.documentElement.dataset.theme=t;try{{localStorage.setItem("theme",t)}}catch(e){{}}paintBtn()}});
mq.addEventListener("change",paintBtn);paintBtn();
const pop=document.getElementById("pop"),tip=document.getElementById("tip");
document.addEventListener("click",e=>{{
  const b=e.target.closest("button.more");
  if(b){{const m=b.closest(".month"),open=m.classList.toggle("open");
    const n=m.querySelectorAll("li.more-hidden").length;b.textContent=open?"Show fewer":`+${{n}} more`;return}}
  const a=e.target.closest(".day.has");
  if(a&&byDate[a.dataset.date].length>1){{
    e.preventDefault();const list=byDate[a.dataset.date],r=a.getBoundingClientRect();
    pop.innerHTML=`<b>${{nice(a.dataset.date)}} · ${{list.length}} releases</b>`+list.map(d=>`<a href="a/${{d.folder}}.html">${{esc(d.name)}}<span>${{esc(d.company)}}</span></a>`).join("");
    pop.style.display="block";tip.style.display="none";
    pop.style.left=Math.max(10,Math.min(window.scrollX+r.left,window.scrollX+document.documentElement.clientWidth-pop.offsetWidth-10))+"px";
    pop.style.top=(window.scrollY+r.bottom+6)+"px";pop.querySelector("a").focus();return;
  }}
  if(!e.target.closest("#pop"))pop.style.display="none";
}});
document.addEventListener("keydown",e=>{{if(e.key==="Escape")pop.style.display="none"}});
let hl=null;
document.addEventListener("mouseover",e=>{{
  const li=e.target.closest("ul.rel li");
  if(hl)hl.classList.remove("hl");hl=null;
  if(li){{hl=document.querySelector(`.day.has[data-date="${{li.dataset.date}}"]`);if(hl)hl.classList.add("hl")}}
  const a=e.target.closest(".day.has");if(!a||pop.style.display==="block"){{tip.style.display="none";return}}
  tip.innerHTML=`<b>${{nice(a.dataset.date)}}</b><br>`+byDate[a.dataset.date].map(d=>`${{esc(d.name)}} <span>· ${{esc(d.company)}}</span>`).join("<br>");tip.style.display="block";
}});
document.addEventListener("mousemove",e=>{{tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+"px";tip.style.top=(e.clientY+16)+"px"}});
document.getElementById("q").addEventListener("input",e=>{{
  const q=e.target.value.trim().toLowerCase();
  document.querySelectorAll(".day.has").forEach(a=>a.classList.toggle("dim",!!q&&!byDate[a.dataset.date].some(d=>hay(d).includes(q))));
  document.querySelectorAll(".month").forEach(m=>{{
    let any=!q;m.querySelectorAll("ul.rel li").forEach(li=>{{const hit=!q||li.dataset.q.includes(q);li.style.display=q?(hit?"flex":"none"):"";any=any||hit}});
    m.classList.toggle("dim",!any);const b=m.querySelector("button.more");if(b)b.style.display=q?"none":""}});
  document.querySelectorAll("#rows tr").forEach(r=>r.style.display=!q||r.dataset.q.includes(q)?"":"none");
}});
</script></body></html>
"""


def page_html(it, prev, nxt):
    def link(o, label):
        return f'<a href="{o["folder"]}.html">{label}</a>' if o else "<span></span>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<script>try{{const t=localStorage.getItem("theme");if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<title>{html.escape(it["name"])}: LLM Architecture Gallery</title>
{CDN}
<style>{STYLE}{PAGE_CSS}</style></head>
<body><div class="wrap">
<nav class="top"><a href="../index.html#y{it["date"][:4]}">← Release calendar</a>
<span>{link(prev, "← " + html.escape(prev["name"]) if prev else "")} {" · " if prev and nxt else ""} {link(nxt, html.escape(nxt["name"]) + " →" if nxt else "")}</span></nav>
<article id="doc"><noscript>This page renders its README with JavaScript.</noscript></article>
</div>
<script id="md" type="application/json">{js_json(it["readme"])}</script>
<script>
const md=JSON.parse(document.getElementById("md").textContent);
const S="<!-- math-overview:start -->",E="<!-- math-overview:end -->";
const math=[];
function protect(t){{
  t=t.replace(/\\$\\$\\n([\\s\\S]*?)\\n\\$\\$/g,(_,e)=>`\\n\\n@@M${{math.push([e,true])-1}}@@\\n\\n`);
  return t.replace(/\\$([^$\\n]+?)\\$/g,(_,e)=>`@@M${{math.push([e,false])-1}}@@`);
}}
let src=md;const i=md.indexOf(S),j=md.indexOf(E);
if(i>=0&&j>i)src=md.slice(0,i)+protect(md.slice(i+S.length,j))+md.slice(j+E.length);
let out=marked.parse(src);
out=out.replace(/@@M(\\d+)@@/g,(_,k)=>{{const [e,d]=math[+k];
  try{{return katex.renderToString(e,{{displayMode:d,throwOnError:false}})}}catch(x){{return e}}}});
const doc=document.getElementById("doc");doc.innerHTML=out;
doc.querySelectorAll('a[href^="http"]').forEach(a=>{{a.target="_blank";a.rel="noopener"}});
doc.querySelectorAll("pre > code.language-mermaid").forEach(c=>{{
  const d=document.createElement("div");d.className="flow mermaid";d.textContent=c.textContent;c.parentElement.replaceWith(d)}});
</script>
<script type="module">
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs";
const dark=(document.documentElement.dataset.theme||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"))==="dark";
mermaid.initialize({{startOnLoad:false,theme:dark?"dark":"neutral",securityLevel:"strict",flowchart:{{htmlLabels:true,curve:"basis"}}}});
await mermaid.run({{querySelector:".mermaid"}});
document.body.dataset.mermaid="done";
</script></body></html>
"""


def main(out):
    items = load(ROOT)
    os.makedirs(os.path.join(out, "a"), exist_ok=True)
    with open(os.path.join(out, "index.html"), "w") as fh:
        fh.write(index_html(items))
    for k, it in enumerate(items):
        prev = items[k - 1] if k else None
        nxt = items[k + 1] if k + 1 < len(items) else None
        with open(os.path.join(out, "a", it["folder"] + ".html"), "w") as fh:
            fh.write(page_html(it, prev, nxt))
    film = os.path.join(out, "imitation-game")
    os.makedirs(film, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "imitation-game", "index.html"), film)
    open(os.path.join(out, ".nojekyll"), "w").close()
    print(f"wrote {out}/index.html and {len(items)} architecture pages")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "_site"))
