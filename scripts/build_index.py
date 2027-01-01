"""Fill in the generated parts of the top-level README.md (the chronological index).

    python3 scripts/build_index.py [root]      (default: the repo root)

The prose in README.md is written by hand. Only the text between these markers is generated, from
each folder's metadata.json and the concept links in its README.md:

    <!-- index-stats:start --> ... <!-- index-stats:end -->    how many models, over which dates
    <!-- index-ideas:start --> ... <!-- index-ideas:end -->    the first model that uses each idea
    <!-- index-table:start --> ... <!-- index-table:end -->    every model, grouped by period
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# tag in the gallery: (full name, the part of the model it changes, what it does)
IDEAS = {
    "MHA": ("Multi-head attention", "Attention", "Several attention heads run side by side, each with its own queries, keys and values"),
    "RMSNorm": ("RMSNorm", "Decoder", "A simpler LayerNorm: rescales each vector without subtracting its mean"),
    "GQA": ("Grouped-query attention", "Attention", "Groups of query heads share keys and values, so the KV cache shrinks"),
    "RoPE": ("Rotary position embedding", "Attention", "Encodes position by rotating queries and keys instead of adding a position vector"),
    "QK-Norm": ("QK-Norm", "Attention", "Normalizes queries and keys before they are compared, for steadier training"),
    "MLA": ("Multi-head latent attention", "Attention", "Stores a compressed version of the keys and values, so the KV cache shrinks"),
    "MoE": ("Mixture of experts", "Feed-forward", "Many feed-forward networks; a router picks a few for each token"),
    "MTP": ("Multi-token prediction", "Decoder", "Extra heads learn to predict later tokens too; some inference engines use them to draft ahead"),
    "SWA": ("Sliding-window attention", "Attention", "Some layers look only at the most recent tokens"),
    "NoPE": ("No positional embedding", "Attention", "Some layers get no position signal beyond the causal mask"),
    "Gated Attention": ("Gated attention", "Attention", "A learned gate controls how much of the attention output is passed on"),
    "Hybrid Attention": ("Hybrid attention", "Attention", "Most layers use a cheaper recurrent or linear mixer; a few keep standard attention"),
    "Looped Transformer": ("Looped transformer", "Decoder", "Runs the same layers more than once, for more depth without more weights"),
    "ShortConv": ("Short convolution", "Attention", "Mixes each token with the few tokens just before it"),
    "DSA": ("DeepSeek Sparse Attention", "Attention", "A small indexer picks which earlier tokens each token attends to"),
    "LatentMoE": ("Latent MoE", "Feed-forward", "Experts work on a narrower, compressed copy of each token vector"),
    "KV Sharing": ("Cross-layer KV sharing", "Attention", "Later layers reuse the keys and values of earlier layers"),
    "PLE": ("Per-layer embeddings", "Embeddings", "Gives layers their own small token vectors, looked up from a table"),
    "CSA/HCA": ("Compressed attention (CSA/HCA)", "Attention", "Pools groups of older tokens into fewer KV entries"),
    "mHC": ("Manifold-constrained hyper-connections", "Decoder", "Several residual streams side by side, with constrained mixing between them"),
    "Attention Budgeting": ("Layer-wise attention budgeting", "Attention", "Spends more attention compute in some layers than in others"),
    "CCA": ("Compressed convolutional attention", "Attention", "Runs attention itself in a compressed space"),
    "IndexShare": ("IndexShare", "Attention", "Nearby layers reuse the tokens that a sparse-attention indexer picked"),
    "PolyNorm": ("PolyNorm", "Feed-forward", "A trainable activation that replaces SiLU in the feed-forward layer"),
    "Attention Residuals": ("Attention residuals", "Decoder", "Each layer learns how much to take from every earlier layer"),
    "Qwen Sparse Attention": ("Qwen Sparse Attention", "Attention", "Like DeepSeek Sparse Attention, but picks blocks of four tokens"),
    "Gated Residuals": ("Gated residuals", "Decoder", "Four residual streams, read and written through learned gates"),
}
# The gallery only began tagging SiLU in late 2025, although Llama 3 already used it,
# so the first tagged model says nothing about when the idea arrived.
SKIP = {"SiLU"}


def nice(date):
    y, m, d = date.split("-")
    return f"{int(d)}&nbsp;{MON[int(m) - 1]}&nbsp;{y}"


def cell(s):
    return s.replace("|", "\\|")


def period(date):
    """2019 to 2024 share a section, 2025 has one, and later years get one per quarter."""
    y, m = int(date[:4]), int(date[5:7])
    if y <= 2024:
        return "2019 to 2024"
    if y == 2025:
        return "2025"
    q = (m - 1) // 3
    return f"{y}, {MON[3 * q]} to {MON[3 * q + 2]}"


def anchor(heading):
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def load(root):
    models, urls = [], {}
    for meta in sorted(glob.glob(os.path.join(root, "[0-9][0-9][0-9]_*", "metadata.json"))):
        folder = os.path.dirname(meta)
        with open(meta) as fh:
            m = json.load(fh)
        m["folder"] = os.path.basename(folder)
        models.append(m)
        with open(os.path.join(folder, "README.md")) as fh:
            concepts = re.search(r"^## Related concepts\n\n(.+)$", fh.read(), re.M)
        for name, url in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", concepts.group(1) if concepts else ""):
            urls.setdefault(name, url)
    return models, urls


def stats(models):
    return (f"**{len(models)} architectures from {len({m['company'] for m in models})} organizations**, "
            f"released between {nice(models[0]['date'])} and {nice(models[-1]['date'])}.")


def ideas(models, urls):
    first, count = {}, {}
    for m in models:
        for c in m["related_concepts"]:
            first.setdefault(c, m)
            count[c] = count.get(c, 0) + 1
    L = ["| First seen | Idea | Part | What it does | First model here | Models |", "|---|---|---|---|---|---|"]
    for c, m in first.items():
        if c in SKIP:
            continue
        if c not in IDEAS:
            print(f"warning: no description for the concept {c!r}; add it to IDEAS", file=sys.stderr)
        name, part, what = IDEAS.get(c, (c, "", ""))
        name = f"[{name}]({urls[c]})" if c in urls else name
        L.append(f"| {nice(m['date'])} | {name} | {part} | {what} | [{cell(m['name'])}](./{m['folder']}/) | {count[c]} |")
    return "\n".join(L)


def table(models):
    groups = {}
    for m in models:
        groups.setdefault(period(m["date"]), []).append(m)
    L = ["Jump to: " + " · ".join(f"[{p}](#{anchor(p)}) ({len(g)})" for p, g in groups.items())]
    for p, g in groups.items():
        L += ["", f"### {p}", "", "| # | Released | Architecture | Type and size | Summary |", "|---|---|---|---|---|"]
        for m in g:
            L.append(f"| {m['order']} | {nice(m['date'])} | [{cell(m['name'])}](./{m['folder']}/)<br>{cell(m['company'])} "
                     f"| **{cell(m['decoder'])}**<br>{cell(m['scale'])} | {cell(m['summary'])} |")
    return "\n".join(L)


def fill(readme, name, body):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if readme.count(start) != 1 or readme.count(end) != 1:
        sys.exit(f"README.md needs exactly one {start} and one {end}")
    return re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: f"{start}\n{body}\n{end}", readme, flags=re.S)


def main(root=ROOT):
    models, urls = load(root)
    path = os.path.join(root, "README.md")
    # A fresh output folder has no README yet, so start from the prose in this repo's one.
    with open(path if os.path.exists(path) else os.path.join(ROOT, "README.md")) as fh:
        text = fh.read()
    text = fill(text, "index-stats", stats(models))
    text = fill(text, "index-ideas", ideas(models, urls))
    text = fill(text, "index-table", table(models))
    with open(path, "w") as fh:
        fh.write(text)
    print(f"indexed {len(models)} architectures in {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT)
