"""Build the GitHub Pages site: a release-calendar index plus one page per architecture.

    python3 scripts/build_site.py [out-dir]      (default: _site)

index.html shows 2024, 2025 and 2026 as month calendars (only months that had a
release), with 2019 in its own block. Each day that had a release links to that architecture's page (a day
with several releases opens a small list). Every architecture page renders the
folder's README.md in the browser: marked for Markdown, KaTeX for the math
overview section only, so dollar amounts elsewhere in the text stay plain.
"""
import glob
import html
import json
import os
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
header{position:relative;padding-right:56px}
header h1{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}
#theme{position:absolute;top:0;right:0;width:40px;height:40px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--fg);font-size:18px;line-height:1;cursor:pointer}
#theme:hover{border-color:var(--accent)}
header p{margin:0;color:var(--muted);max-width:760px}
.legend{display:flex;gap:14px;align-items:center;margin:18px 0 8px;color:var(--muted);font-size:13px;flex-wrap:wrap}
.legend i{display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:-2px;margin-right:4px}
.search{margin-left:auto}
.search input{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);width:240px}
section.year{margin-top:34px}
section.year h2{font-size:20px;margin:0 0 12px;display:flex;align-items:baseline;gap:10px}
section.year h2 small{font-size:13px;color:var(--muted);font-weight:400}
.months{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
.month{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px 12px}
.month h3{font-size:13px;margin:0 0 6px;font-weight:600;display:flex;justify-content:space-between}
.month h3 span{color:var(--muted);font-weight:400}
.grid{display:grid;grid-template-columns:repeat(7,1fr);gap:3px}
.dow{font-size:10px;color:var(--muted);text-align:center;padding-bottom:2px}
.day{aspect-ratio:1;display:flex;align-items:center;justify-content:center;font-size:11.5px;border-radius:5px;color:var(--muted);position:relative}
.day.has{color:#0b2540;font-weight:600;cursor:pointer;text-decoration:none}
.day.c1{background:var(--l1)}.day.c2{background:var(--l2)}.day.c3{background:var(--l3);color:#fff}.day.c4{background:var(--l4);color:#fff}
:root[data-theme=dark] .day.has{color:#fff}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .day.has{color:#fff}}
.day.has:hover,.day.has:focus{outline:2px solid var(--accent);outline-offset:1px}
.day.dim{opacity:.18}
.day sup{position:absolute;top:1px;right:3px;font-size:8px;font-weight:700}
.solo{max-width:300px}
#pop{position:absolute;z-index:10;background:var(--card);border:1px solid var(--line);border-radius:10px;box-shadow:0 8px 28px rgba(0,0,0,.18);padding:8px;min-width:240px;display:none}
#pop b{display:block;font-size:12px;color:var(--muted);padding:2px 6px 6px}
#pop a{display:block;padding:5px 6px;border-radius:6px;text-decoration:none;color:var(--fg);font-size:13.5px}
#pop a:hover{background:var(--l1)}
#pop a span{color:var(--muted);font-size:12px}
#tip{position:fixed;pointer-events:none;z-index:11;background:#1d1d1f;color:#fff;font-size:12px;padding:5px 8px;border-radius:6px;display:none;max-width:320px}
table.list{width:100%;border-collapse:collapse;margin-top:10px;font-size:13.5px}
table.list td,table.list th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
table.list th{color:var(--muted);font-weight:500;font-size:12px}
table.list td.d{white-space:nowrap;color:var(--muted);font-variant-numeric:tabular-nums}
footer{margin-top:40px;color:var(--muted);font-size:12.5px}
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
.katex-display{overflow-x:auto;overflow-y:hidden;padding:4px 0}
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


def index_html(items):
    data = [{k: it[k] for k in ("n", "folder", "name", "date", "company", "decoder", "scale")} for it in items]
    rows = "\n".join(
        f'<tr data-q="{html.escape((it["name"] + " " + it["company"] + " " + it["decoder"]).lower())}">'
        f'<td class="d">{it["date"]}</td><td><a href="a/{it["folder"]}.html">{html.escape(it["name"])}</a></td>'
        f'<td>{html.escape(it["company"])}</td><td>{html.escape(it["decoder"])}</td><td>{html.escape(it["scale"])}</td></tr>'
        for it in items)
    first, last = items[0]["date"], items[-1]["date"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<script>try{{const t=localStorage.getItem("theme");if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<title>LLM Architecture Gallery: release calendar</title>
<style>{STYLE}{INDEX_CSS}</style></head>
<body><div class="wrap">
<header><button id="theme" type="button"></button><h1>LLM Architecture Gallery: release calendar</h1>
<p>{len(items)} architectures from Sebastian Raschka's <a href="https://sebastianraschka.com/llm-architecture-gallery/">LLM Architecture Gallery</a>,
placed on the day they were released ({first} to {last}). Click a highlighted day to open that architecture: its diagram, specs and a math overview of every layer.</p></header>
<div class="legend"><span><i style="background:var(--l1)"></i>1 release</span><span><i style="background:var(--l2)"></i>2</span>
<span><i style="background:var(--l3)"></i>3</span><span><i style="background:var(--l4)"></i>4+</span>
<label class="search"><input id="q" type="search" placeholder="Filter by name, company, type…" aria-label="Filter architectures"></label></div>
<div id="cal"></div>
<section class="year"><h2>All architectures <small>oldest to newest</small></h2>
<table class="list"><thead><tr><th>Released</th><th>Architecture</th><th>Company</th><th>Decoder</th><th>Scale</th></tr></thead>
<tbody id="rows">{rows}</tbody></table></section>
<footer>All content and diagrams are by Sebastian Raschka; this is an unofficial index that links back to the original gallery.</footer>
</div>
<div id="pop" role="dialog"></div><div id="tip"></div>
<script>
const DATA={js_json(data)};
const YEARS={json.dumps(CALENDAR_YEARS)};
const MONTHS=["January","February","March","April","May","June","July","August","September","October","November","December"];
const DOW=["Mo","Tu","We","Th","Fr","Sa","Su"];
const byDate={{}};DATA.forEach(d=>(byDate[d.date]=byDate[d.date]||[]).push(d));
const pad=n=>String(n).padStart(2,"0");
const esc=s=>s.replace(/[&<>"]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
function monthEl(y,m){{
  const el=document.createElement("div");el.className="month";
  const days=new Date(y,m+1,0).getDate(),start=(new Date(y,m,1).getDay()+6)%7;
  let cnt=0,cells="";
  for(let i=0;i<start;i++)cells+="<div></div>";
  for(let d=1;d<=days;d++){{
    const key=`${{y}}-${{pad(m+1)}}-${{pad(d)}}`,list=byDate[key];
    if(!list){{cells+=`<div class="day">${{d}}</div>`;continue}}
    cnt+=list.length;const c=Math.min(list.length,4);
    const href=list.length===1?`a/${{list[0].folder}}.html`:"#";
    cells+=`<a class="day has c${{c}}" href="${{href}}" data-date="${{key}}">${{d}}${{list.length>1?`<sup>${{list.length}}</sup>`:""}}</a>`;
  }}
  el.innerHTML=`<h3>${{MONTHS[m]}} <span>${{cnt?cnt+" release"+(cnt>1?"s":""):""}}</span></h3><div class="grid">${{DOW.map(x=>`<div class="dow">${{x}}</div>`).join("")}}${{cells}}</div>`;
  return el;
}}
function yearSection(y,months,title){{
  const s=document.createElement("section");s.className="year";s.id="y"+y;
  const n=DATA.filter(d=>d.date.startsWith(y+"-")).length;
  s.innerHTML=`<h2>${{title||y}} <small>${{n}} architecture${{n>1?"s":""}}</small></h2>`;
  const g=document.createElement("div");g.className="months";
  months.forEach(m=>g.appendChild(monthEl(y,m)));s.appendChild(g);return s;
}}
const cal=document.getElementById("cal");
// 2019 stands alone: only the months that had a release.
const early=[...new Set(DATA.filter(d=>+d.date.slice(0,4)<YEARS[0]).map(d=>d.date.slice(0,4)))];
early.forEach(y=>{{const ms=[...new Set(DATA.filter(d=>d.date.startsWith(y)).map(d=>+d.date.slice(5,7)-1))];
  const s=yearSection(+y,ms,y);s.querySelector(".months").classList.add("solo");cal.appendChild(s)}});
// Only months that had at least one release.
const monthsWith=y=>[...Array(12).keys()].filter(m=>DATA.some(d=>d.date.startsWith(`${{y}}-${{pad(m+1)}}-`)));
YEARS.forEach(y=>{{const ms=monthsWith(y);if(ms.length)cal.appendChild(yearSection(y,ms))}});
const themeBtn=document.getElementById("theme"),mq=matchMedia("(prefers-color-scheme: dark)");
const curTheme=()=>document.documentElement.dataset.theme||(mq.matches?"dark":"light");
function paintBtn(){{const d=curTheme()==="dark";themeBtn.textContent=d?"☀":"☾";
  themeBtn.title=themeBtn.ariaLabel=d?"Switch to light mode":"Switch to dark mode"}}
themeBtn.addEventListener("click",()=>{{const t=curTheme()==="dark"?"light":"dark";
  document.documentElement.dataset.theme=t;try{{localStorage.setItem("theme",t)}}catch(e){{}}paintBtn()}});
mq.addEventListener("change",paintBtn);paintBtn();
const pop=document.getElementById("pop"),tip=document.getElementById("tip");
document.addEventListener("click",e=>{{
  const a=e.target.closest(".day.has");
  if(a&&byDate[a.dataset.date].length>1){{
    e.preventDefault();const list=byDate[a.dataset.date],r=a.getBoundingClientRect();
    pop.innerHTML=`<b>${{a.dataset.date}} · ${{list.length}} releases</b>`+list.map(d=>`<a href="a/${{d.folder}}.html">${{esc(d.name)}} <span>${{esc(d.company)}}</span></a>`).join("");
    pop.style.display="block";
    pop.style.left=Math.min(window.scrollX+r.left,window.scrollX+document.documentElement.clientWidth-pop.offsetWidth-10)+"px";
    pop.style.top=(window.scrollY+r.bottom+6)+"px";pop.querySelector("a").focus();return;
  }}
  if(!e.target.closest("#pop"))pop.style.display="none";
}});
document.addEventListener("keydown",e=>{{if(e.key==="Escape")pop.style.display="none"}});
document.addEventListener("mouseover",e=>{{
  const a=e.target.closest(".day.has");if(!a){{tip.style.display="none";return}}
  tip.innerHTML=`<b>${{a.dataset.date}}</b><br>`+byDate[a.dataset.date].map(d=>esc(d.name)).join("<br>");tip.style.display="block";
}});
document.addEventListener("mousemove",e=>{{tip.style.left=(e.clientX+14)+"px";tip.style.top=(e.clientY+14)+"px"}});
document.getElementById("q").addEventListener("input",e=>{{
  const q=e.target.value.trim().toLowerCase();
  document.querySelectorAll(".day.has").forEach(a=>{{
    const hit=!q||byDate[a.dataset.date].some(d=>(d.name+" "+d.company+" "+d.decoder).toLowerCase().includes(q));
    a.classList.toggle("dim",!hit)}});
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
    open(os.path.join(out, ".nojekyll"), "w").close()
    print(f"wrote {out}/index.html and {len(items)} architecture pages")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "_site"))
