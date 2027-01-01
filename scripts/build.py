import html, json, os, re, sys

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
BASE = "https://sebastianraschka.com"
GALLERY = BASE + "/llm-architecture-gallery/"


def text(s):
    s = re.sub(r"<svg.*?</svg>", "", s, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def absu(u):
    u = html.unescape(u)
    return BASE + u if u.startswith("/") else u


def md(s):
    return s.replace("|", "\\|")


models = json.load(open(os.path.join(SCR, "dl/models.json")))
rows = []
for m in models:
    slug = m["href"].rstrip("/").split("/")[-1]
    p = open(os.path.join(SCR, "pages", slug + ".html"), encoding="utf-8").read()
    body = p[p.find('<article class="post-content"'):]
    body = body[: body.find("</article>")]
    summary = ""
    ms = re.search(r"<p>(.*?)</p>", body, re.S)
    if ms:
        summary = text(ms.group(1))
    img = re.search(r'<figure>\s*<a href="([^"]+)"', body)
    img = absu(img.group(1)) if img else ""
    sections, cur = [], None
    for part in re.split(r"(<h2>.*?</h2>)", body, flags=re.S):
        if part.startswith("<h2>"):
            cur = (text(part), [])
            sections.append(cur)
            continue
        if cur is None:
            continue
        for fm in re.finditer(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", part, re.S):
            term = text(fm.group(1)).replace(" info", "").strip()
            dd = fm.group(2)
            dd_nosrc = re.sub(r'<span class="llm-architecture-overview__fact-sources">.*?</span>', "", dd, flags=re.S)
            srcs = [(text(t), absu(u)) for u, t in re.findall(r'<a href="([^"]+)"[^>]*>(.*?)</a>', dd)]
            cur[1].append((term, text(dd_nosrc), srcs))
    concepts = [(text(t), absu(u)) for u, t in re.findall(r'concept-link" href="([^"]+)">(.*?)</a>', body)]
    reading = []
    fr = re.search(r"Further reading and tools\s*</h2>\s*<ul>(.*?)</ul>", body, re.S)
    if fr:
        reading = [(text(t), absu(u)) for u, t in re.findall(r'<a href="([^"]+)"[^>]*>(.*?)</a>', fr.group(1))]
    rows.append(dict(
        slug=slug, name=m["data-sort-label"], date=m["data-sort-date"], company=m.get("data-company", ""),
        decoder=m.get("data-decoder-type", ""), scale=m.get("data-sort-size", ""), summary=summary,
        image=img, sections=sections, concepts=concepts, reading=reading, fact_sheet=absu(m["href"]),
    ))

rows.sort(key=lambda r: (r["date"], r["name"].lower()))
width = len(str(len(rows)))
os.makedirs(OUT, exist_ok=True)
index = []
for i, r in enumerate(rows, 1):
    folder = f"{i:0{width}d}_{r['date']}_{r['slug']}"
    d = os.path.join(OUT, folder)
    os.makedirs(d, exist_ok=True)
    L = [f"# {r['name']}", "", f"**{r['company']}** · Released {r['date']} · #{i} of {len(rows)} (oldest → newest)", ""]
    if r["summary"]:
        L += [f"> {r['summary']}", ""]
    if r["image"]:
        L += [f"[![{r['name']} architecture diagram]({r['image']})]({r['image']})", "",
              "*Diagram © Sebastian Raschka, shown from the original gallery.*", ""]
    for title, facts in r["sections"]:
        if not facts:
            continue
        L += [f"## {title}", "", "| Field | Value |", "|---|---|"]
        for term, val, srcs in facts:
            v = md(val)
            if srcs:
                v += " (" + ", ".join(f"[{md(t)}]({u})" for t, u in srcs) + ")"
            L.append(f"| {md(term)} | {v} |")
        L.append("")
    if r["concepts"]:
        L += ["## Related concepts", "", " · ".join(f"[{t}]({u})" for t, u in r["concepts"]), ""]
    if r["reading"]:
        L += ["## Further reading and tools", ""] + [f"- [{t}]({u})" for t, u in r["reading"]] + [""]
    L += ["---", f"Source: [{r['name']} fact sheet]({r['fact_sheet']}) in Sebastian Raschka's [LLM Architecture Gallery]({GALLERY}).", ""]
    open(os.path.join(d, "README.md"), "w").write("\n".join(L))
    meta = {k: r[k] for k in ("name", "slug", "date", "company", "decoder", "scale", "summary", "image", "fact_sheet")}
    meta["order"] = i
    meta["facts"] = {t: {term: val for term, val, _ in f} for t, f in r["sections"]}
    meta["related_concepts"] = [t for t, _ in r["concepts"]]
    meta["links"] = {t: u for t, u in r["reading"]}
    json.dump(meta, open(os.path.join(d, "metadata.json"), "w"), indent=2, ensure_ascii=False)
    index.append((i, folder, r))

T = ["# LLM Architecture Gallery — chronological index", "",
     f"One folder per architecture in Sebastian Raschka's [LLM Architecture Gallery]({GALLERY}), "
     f"sorted from the oldest release to the newest ({len(rows)} architectures, {rows[0]['date']} → {rows[-1]['date']}).", "",
     "**Browse it as a release calendar:** https://mukullight.github.io/llm-architecture-gallery/ (click a day to open that architecture).", "",
     "Each folder holds a `README.md` (diagram, specs, training facts, a math overview of every layer, links) and a `metadata.json` with the same data.", "",
     "All content and diagrams are by Sebastian Raschka; this repo is an unofficial index that links back to the original. "
     "Folder names are `NNN_release-date_slug`, so they list in release order.", "",
     "| # | Release date | Architecture | Company | Decoder type | Scale |", "|---|---|---|---|---|---|"]
for i, folder, r in index:
    T.append(f"| {i} | {r['date']} | [{md(r['name'])}](./{folder}/) | {md(r['company'])} | {md(r['decoder'])} | {md(r['scale'])} |")
T += ["", "Regenerate with `python3 scripts/build.py <output-dir>` after re-downloading the pages (see `scripts/`).", ""]
open(os.path.join(OUT, "README.md"), "w").write("\n".join(T))
print(len(rows), "folders written")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math_overview  # noqa: E402
math_overview.main(OUT)
