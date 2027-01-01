"""Add a per-model "Math overview" section to every README.md.

Each model folder's metadata.json (attention type, layer mix, key detail,
related concepts) selects which component equations apply. The values read
off each architecture diagram (widths, head counts, expert counts, quirks
such as parallel blocks or shortcut MoE) live in scripts/diagram_specs.jsonl,
together with the KV-cache numbers from the gallery's memory calculator; they
override the metadata where the two disagree and fill in concrete numbers. The notation
follows "Inside the Transformer" (https://factity.github.io/safe-ai/interp_test):
residual stream h, d_model, d_h, causal mask M, W_E / W_U.

The section sits between MATH markers and is replaced on every run, so
the script can be rerun after build.py regenerates the READMEs.

    python3 scripts/math_overview.py [gallery-dir]
"""
import glob
import sys
import json
import os
import re

from math_notes import annotate, flowchart
from walkthrough import walkthrough

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END = "<!-- math-overview:start -->", "<!-- math-overview:end -->"
REF = "https://factity.github.io/safe-ai/interp_test"


def block(title, prose, *eqs):
    out = [f"### {title}", "", prose, ""]
    for e in eqs:
        out += ["$$", e.strip(), "$$", ""]
    return out


def num(s):
    return int(s.replace(",", ""))


def tex(n):
    """Integer formatted for LaTeX: 14336 -> 14{,}336."""
    return f"{n:,}".replace(",", "{,}")


SPECS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagram_specs.jsonl")


def load_specs():
    """Per-model values read off each architecture diagram, keyed by folder number.

    Fields: d, L, h, kv, dh, ff (dense FFN width), E, k, shared, dexp (expert
    width), dlat (LatentMoE width), dense_first, window, vocab, ctx, tied,
    notes, flags, plus kv_elems / kv_note from the gallery's KV-cache calculator.
    """
    if not os.path.exists(SPECS_FILE):
        return {}
    with open(SPECS_FILE) as fh:
        return {s["id"]: s for s in map(json.loads, fh) if s}


def apply_spec(f, s):
    """Let the diagram values override what the metadata text implied."""
    f["s"] = s
    fl = s.get("flags", {})
    g = fl.get
    for key in ("qknorm", "sandwich", "layernorm", "relu2", "scaleless", "relbias",
                "sigmoid_router", "xsa", "encdec", "deltaproduct"):
        if g(key):
            f[key] = True
    if g("sinks"):
        f["sink"] = True
    if g("partial_rope"):
        f["partial_rope"] = f["rope"] = True
    if g("nope_all") or g("nope_attn"):
        f["nope"], f["rope"], f["partial_rope"] = True, False, False
    if g("nope_mla") or g("nope_every"):
        f["nope"] = True
    if g("expert_act") == "geglu":
        f["geglu"] = True
    if g("ngram") or g("engram"):
        f["ngram"] = True
    if g("dsa") or g("qsa") or g("sparse_attn") or g("dsa_topk"):
        f["sparse"] = True
    if g("csa") or g("csa2") or g("hca") or g("csa_hca"):
        f["csa"] = True
    if g("gdla"):
        f["mla"] = True
    if g("post_norm") or g("geonorm"):
        f["postnorm"] = True
    f["parallel"] = bool(g("parallel"))
    f["norm_name"] = "GeoNorm" if g("geonorm") else ("GatedNorm" if g("gatednorm") or g("gated_norm") else None)
    n = g("mhc_streams") or g("ihc_streams")
    if n:
        f["mhc"], f["mhc_n"], f["ihc"] = True, n, bool(g("ihc_streams"))
    if g("gr_streams"):
        f["gatedres"], f["gr_n"] = True, g("gr_streams")
    if g("attnres_blocks"):
        f["attnres"], f["attnres_n"] = True, g("attnres_blocks")
    if g("loop"):
        f["looped"], f["loop_R"] = True, g("loop")
    if "tied" in s:
        f["tied"] = s["tied"]
    if s.get("E"):
        f["moe"], f["E"] = True, s["E"]
    if s.get("k"):
        f["k"] = s["k"]
    if "shared" in s:
        f["shared"] = s["shared"] > 0
    if g("no_moe"):
        f["moe"] = False
    if s.get("dense_first"):
        f["dense_prefix"] = True
    if s.get("dlat"):
        f["latentmoe"] = True
    if s.get("h"):
        f["n_h"] = s["h"]
    if s.get("kv"):
        f["n_kv"] = s["kv"]
    if s.get("window"):
        f["swa"] = True
    if fl.get("ratio"):
        f["ratio_ab"] = fl["ratio"]
    return f


def kib(elems):
    b = elems * 2  # bf16
    return f"{b / 2**20:.2f} MiB" if b >= 2**20 else f"{b / 1024:g} KiB"


def spec_table(f):
    s = f.get("s") or {}
    if not s:
        return []
    rows = []
    add = lambda k, v: rows.append(f"| {k} | {v} |")
    if s.get("d"):
        add("$d_{\\text{model}}$ (embedding width)", f"{s['d']:,}")
    if s.get("L"):
        add("$L$ (decoder layers)", f"{s['L']}")
    if s.get("h"):
        add("$n_h$ (query heads)", f"{s['h']}")
    fl = s.get("flags", {})
    if fl.get("kv_local"):
        add("$n_{kv}$ (KV heads)", f"{fl['kv_local']} in local layers, {fl['kv_global']} in global layers")
    elif s.get("kv"):
        add("$n_{kv}$ (KV heads)", f"{s['kv']}")
    if s.get("dh"):
        add("$d_h$ (head width)", f"{s['dh']}")
    if fl.get("mla_q"):
        add("MLA query rank $d_c'$", f"{fl['mla_q']:,}")
    if fl.get("mla_dc"):
        add("MLA KV rank $d_c$", f"{fl['mla_dc']:,}")
    if s.get("window"):
        add("$w$ (sliding window)", f"{s['window']:,} tokens")
    if s.get("ff"):
        add("$d_{ff}$ (dense FFN width)", f"{s['ff']:,}")
    if s.get("E"):
        act = f"{s['k']} of {s['E']:,} routed" if s.get("k") else f"{s['E']:,} routed"
        sh = s.get("shared")
        if sh:
            act += f" + {sh} shared"
        add("Experts per MoE layer", act)
    if s.get("dexp"):
        add("$d_{ff}^{(e)}$ (expert width)", f"{s['dexp']:,}")
    if s.get("dlat"):
        add("$d_{\\ell}$ (latent expert width)", f"{s['dlat']:,}")
    if s.get("dense_first"):
        add("Dense-FFN layers before MoE", f"{s['dense_first']}")
    if s.get("vocab"):
        add("$\\lvert V\\rvert$ (vocabulary)", s["vocab"])
    if s.get("ctx"):
        add("Context", s["ctx"])
    if "tied" in s:
        add("Embedding / output", "tied" if s["tied"] else "untied")
    if s.get("kv_elems"):
        add("KV cache per token", f"{s['kv_elems']:,} values over all layers ({kib(s['kv_elems'])} in bf16)")
    out = []
    if rows:
        out += ["| Quantity | Value |", "|---|---|"] + rows + [""]
    if s.get("notes"):
        out += ["From the architecture diagram:", ""] + [f"- {n}" for n in s["notes"]] + [""]
    return out


# ---------------------------------------------------------------- features
def features(m):
    a = m["facts"]["Architecture and specifications"]
    att, mix, key = a.get("Attention", ""), a.get("Layer mix", ""), a.get("Key detail", "")
    rc = set(m["related_concepts"])
    name = m["name"]
    txt = " ".join([att, mix, key]).lower()
    low_att = att.lower()
    f = dict(att=att, mix=mix, key=key, rc=rc, txt=txt, name=name)

    f["gpt2"] = name.startswith("GPT-2")
    f["layernorm"] = f["gpt2"] or "layernorm" in txt and "RMSNorm" not in rc
    f["gemma"] = name.startswith("Gemma")
    f["sandwich"] = f["gemma"] or "sandwich" in txt
    f["postnorm"] = "post-norm" in txt or name.startswith("OLMo")

    # token mixers
    f["mamba3"] = "mamba-3" in txt
    f["mamba2"] = "mamba-2" in txt
    f["mlstm"] = "mlstm" in txt
    f["deltaproduct"] = "deltaproduct" in txt
    f["gdn"] = "gated deltanet" in txt or ("deltanet" in txt and not f["deltaproduct"])
    f["kda"] = "kimi delta attention" in txt or "kda" in txt
    f["lightning"] = "lightning attention" in txt
    f["shortconv"] = "ShortConv" in rc or "liv conv" in txt or "short convolution" in txt
    f["liv"] = "liv conv" in txt

    f["mla"] = "MLA" in rc or "mla" in low_att or "latent attention" in low_att or "gdla" in low_att
    f["cca"] = "CCA" in rc
    f["csa"] = "CSA/HCA" in rc or "csa" in low_att or "hca" in low_att
    f["sparse"] = ("DSA" in rc or "sparse attention" in low_att or "Qwen Sparse Attention" in rc
                   or "indexpool" in low_att or "sparse" in low_att)
    f["difftpa"] = "difftpa" in low_att
    f["xsa"] = "xsa" in low_att
    f["mqa"] = "multi-query" in low_att or "mqa" in low_att
    f["mha"] = ("MHA" in rc or low_att.startswith("mha")) and not f["mqa"]
    f["softmax_attn"] = not (f["mlstm"] and "attention" not in low_att.replace("no self-attention", ""))
    if f["mlstm"]:
        f["softmax_attn"] = False
    f["gqa"] = f["softmax_attn"] and not (f["mha"] or f["mqa"] or f["mla"] or f["difftpa"])

    # attention modifiers
    f["swa"] = "SWA" in rc or "sliding" in txt or "chunked" in txt
    f["gated_attn"] = "Gated Attention" in rc or "gated attention" in low_att or "gated gqa" in low_att \
        or "gated mla" in low_att or "gated output" in low_att or "gated hca" in low_att
    f["qknorm"] = "QK-Norm" in rc or "qk-norm" in txt or "q/k rmsnorm" in txt
    f["l2qk"] = "l2 norm" in txt or "l2 clipping" in txt
    f["scaleless"] = "scaleless" in txt
    f["sink"] = "sink" in txt
    f["relbias"] = "relative-position bias" in txt
    f["kvshare"] = "KV Sharing" in rc or "cross-layer kv" in txt or "reuse earlier kv" in txt
    f["learned_abs"] = "learned absolute" in txt
    f["rope"] = "RoPE" in rc or "rope" in txt
    f["partial_rope"] = "partial rope" in txt or "p-rope" in txt or "half of each head" in txt
    f["nope"] = "NoPE" in rc or "nope" in txt
    if f["learned_abs"]:
        f["rope"] = False

    # feed-forward
    f["moe"] = "MoE" in rc or "moe" in m["decoder"].lower() or "experts" in txt
    f["latentmoe"] = "LatentMoE" in rc
    f["relu2"] = "relu²" in txt or "squared relu" in txt or name.startswith("Nemotron")
    f["gelu"] = f["gpt2"]
    f["geglu"] = f["gemma"] or "gelu mlp" in txt
    f["polynorm"] = "PolyNorm" in rc
    f["shared"] = "shared expert" in txt and "without a shared expert" not in txt and "no shared expert" not in txt
    f["sigmoid_router"] = "sigmoid" in txt or name.startswith(("DeepSeek", "Kimi", "GLM-5", "Mistral Large"))
    f["dense_prefix"] = bool(re.search(r"dense (first|prefix|warmup|layer)|first .*dense|three dense", txt))
    m_k = re.search(r"(\d+) of ([\d,]+)(?: routed)? experts", txt) or re.search(r"selects (\d+) of ([\d,]+)", txt)
    m_top = re.search(r"top-(\d+)", txt)
    m_E = re.search(r"([\d,]+) (?:routed )?experts", txt)
    f["k"] = num(m_k.group(1)) if m_k else (num(m_top.group(1)) if m_top else None)
    f["E"] = num(m_k.group(2)) if m_k else (num(m_E.group(1)) if m_E else None)

    # residual / depth
    f["mhc"] = "mHC" in rc or "ihc" in txt
    f["attnres"] = "Attention Residuals" in rc
    f["gatedres"] = "Gated Residuals" in rc
    f["looped"] = "Looped Transformer" in rc
    f["ple"] = "PLE" in rc
    f["ngram"] = "n-gram" in txt or "bigram" in txt
    f["mtp"] = "MTP" in rc or "mtp" in txt or "multi-token" in txt or "draft" in txt
    f["tied"] = "tied" in txt
    f["encdec"] = "encoder-decoder" in m["decoder"].lower()

    hq = re.search(r"(\d+) query heads", txt)
    hkv = re.search(r"(\d+) kv heads", txt)
    f["n_h"] = num(hq.group(1)) if hq else None
    f["n_kv"] = num(hkv.group(1)) if hkv else None
    ratio = re.search(r"(\d+):1 (sliding-window|gated deltanet|kimi delta|kda|gqa)", txt)
    f["ratio"] = ratio.group(0) if ratio else None
    f["ctx"] = a.get("Context (tokens)")
    f["kv"] = a.get("KV cache / token (bf16)")
    f.update(s={}, parallel=False, norm_name=None, ihc=False, mhc_n=None, gr_n=None,
             attnres_n=None, loop_R=None, ratio_ab=None)
    return f


def sv(f, key, flag=False):
    """A spec value (or flag) for this model, or None."""
    s = f.get("s") or {}
    return s.get("flags", {}).get(key) if flag else s.get(key)


# ---------------------------------------------------------------- sections
def embedding(f):
    eq = r"h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}"
    prose = "Each token id $x_t$ selects one row of the learned embedding matrix."
    eqs = [eq]
    if f["learned_abs"]:
        prose += (" A second learned table adds absolute position, followed by dropout:")
        eqs = [r"h^{(0)}_t = \mathrm{Dropout}\big(W_E[x_t] + W_P[t]\big), \qquad W_P \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}"]
    elif f["gemma"]:
        prose += " Gemma scales the embedding by $\\sqrt{d_{\\text{model}}}$:"
        eqs = [r"h^{(0)}_t = \sqrt{d_{\text{model}}}\; W_E[x_t]"]
    else:
        prose += " No position vector is added here; position enters inside attention."
    if f["ple"] and f["gemma"]:
        prose += (" Per-layer embeddings (PLE) give every layer $\\ell$ its own small token-indexed"
                  " vector $e^{(\\ell)}_{x_t}$, projected and added to the residual stream in that layer.")
    elif f["ple"] or f["ngram"]:
        prose += (" A hashed n-gram embedding adds context from the preceding tokens at an early layer:")
        eqs.append(r"h_t \leftarrow h_t + \sum_{j=1}^{N_{\text{hash}}} E_j\big[\mathrm{hash}_j(x_{t-N+1},\dots,x_t)\big]")
    d, V = sv(f, "d"), sv(f, "vocab")
    if d and V:
        prose += f" Here $|V| \\approx$ {V} and $d_{{\\text{{model}}}} = {tex(d)}$."
    if sv(f, "embed_norm", True):
        scal = " scaleless (no learned $\\gamma$)" if f["scaleless"] else ""
        prose += f" The embedding then passes through a{scal} RMSNorm before the first block:"
        eqs.append(r"h^{(0)}_t \leftarrow \mathrm{RMSNorm}\big(h^{(0)}_t\big)")
    return block("1. Token embedding", prose, *eqs)


def normalization(f):
    if f["layernorm"]:
        out = block("2. Normalization: LayerNorm",
                    "LayerNorm centres and rescales each token vector, with a learned gain $\\gamma$ and bias $\\beta$:",
                    r"\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \quad \mu = \tfrac{1}{d}\textstyle\sum_i x_i,\; \sigma^2 = \tfrac{1}{d}\textstyle\sum_i (x_i-\mu)^2")
    else:
        out = block("2. Normalization: RMSNorm",
                    "RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:",
                    r"\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}")
    if f["norm_name"] == "GatedNorm":
        out += ["Every norm in this model is a GatedNorm: the RMSNorm output is scaled by a sigmoid gate computed from the same input.", "",
                "$$", r"\mathrm{GatedNorm}(x) = \mathrm{RMSNorm}(x) \odot \sigma(x\, W_g)", "$$", ""]
    elif f["norm_name"] == "GeoNorm":
        out += ["The blocks use GeoNorm, applied after each residual add (see section 5).", ""]
    if f["polynorm"]:
        out += ["PolyNorm, used inside the experts, mixes normalized powers of the input:", "",
                "$$", r"\mathrm{PolyNorm}(x) = \sum_{p=1}^{3} w_p\,\mathrm{RMSNorm}(x^{p}) + b_{\text{poly}}", "$$", ""]
    return out


def attention_core(f):
    if not f["softmax_attn"]:
        return []
    if f["mla"]:
        return mla(f)
    if f["mha"]:
        title, head = "MHA (multi-head attention)", "Every query head $i$ has its own key and value head ($n_{kv} = n_h$)."
    elif f["mqa"]:
        title, head = "MQA (multi-query attention)", "All query heads share a single key/value head ($n_{kv} = 1$)."
    elif f["difftpa"]:
        return difftpa(f)
    else:
        nh = f"{f['n_h']}" if f["n_h"] else "n_h"
        nkv = f"{f['n_kv']}" if f["n_kv"] else "n_{kv}"
        title = "GQA (grouped-query attention)"
        head = (f"Query heads share key/value heads in groups: ${nh}$ query heads map onto ${nkv}$ KV heads,"
                f" and query head $i$ reads KV head $g(i) = \\lfloor i\\, n_{{kv}} / n_h \\rfloor$.")
    gi = "i" if f["mha"] else ("1" if f["mqa"] else "g(i)")
    eqs = [
        rf"Q_i = \bar h\, W^Q_i,\quad K_{{{gi}}} = \bar h\, W^K_{{{gi}}},\quad V_{{{gi}}} = \bar h\, W^V_{{{gi}}},\qquad W^{{Q,K,V}} \in \mathbb{{R}}^{{d_{{\text{{model}}}} \times d_h}}",
        rf"S_i = \frac{{Q_i K_{{{gi}}}^{{\top}}}}{{\sqrt{{d_h}}}} + M,\qquad M_{{ts}} = \begin{{cases}} 0 & s \le t \\ -\infty & s > t \end{{cases}}",
        rf"O_i = \mathrm{{softmax}}(S_i)\, V_{{{gi}}},\qquad \mathrm{{Attn}}(\bar h) = [O_1;\dots;O_{{n_h}}]\, W^O",
    ]
    nh_s, dh_s = sv(f, "h"), sv(f, "dh")
    if f["mha"] and nh_s:
        head += f" Here $n_h = n_{{kv}} = {nh_s}$."
    elif f["mqa"] and nh_s:
        head += f" Here $n_h = {nh_s}$."
    if dh_s:
        head += f" Each head has width $d_h = {dh_s}$."
    if sv(f, "kv_local", True):
        head += (f" Local layers use {sv(f, 'kv_local', True)} KV heads and global layers"
                 f" {sv(f, 'kv_global', True)}.")
    prose = (head + " Here $\\bar h$ is the normalized residual stream and $M$ is the causal mask."
             + (" GPT-2 uses one fused $W_{c\\_attn} \\in \\mathbb{R}^{d\\times 3d}$ with biases for Q, K and V." if f["gpt2"] else ""))
    return block(f"3. Attention: {title}", prose, *eqs)


def mla(f):
    prose = ("MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent."
             " A separate, narrow key carries RoPE (the decoupled RoPE key).")
    eqs = [
        r"c^{KV}_t = \bar h_t W^{DKV} \in \mathbb{R}^{d_c},\qquad k^{C}_{t,i} = c^{KV}_t W^{UK}_i,\qquad v_{t,i} = c^{KV}_t W^{UV}_i",
        r"c^{Q}_t = \bar h_t W^{DQ},\qquad q_{t,i} = \big[\,c^{Q}_t W^{UQ}_i\;;\;\mathrm{RoPE}(c^{Q}_t W^{QR}_i)\,\big],\qquad k_{t,i} = \big[\,k^{C}_{t,i}\;;\;\mathrm{RoPE}(\bar h_t W^{KR})\,\big]",
        r"o_{t,i} = \sum_{s \le t} \mathrm{softmax}_s\!\Big(\frac{q_{t,i}^{\top} k_{s,i}}{\sqrt{d_h + d_R}}\Big) v_{s,i},\qquad \text{KV cache per token per layer} = d_c + d_R",
    ]
    dims = []
    if sv(f, "h"):
        dims.append(f"$n_h = {sv(f, 'h')}$ heads")
    if sv(f, "mla_dc", True):
        dims.append(f"KV latent $d_c = {tex(sv(f, 'mla_dc', True))}$")
    if sv(f, "mla_q", True):
        dims.append(f"query latent $d_c' = {tex(sv(f, 'mla_q', True))}$")
    if sv(f, "mla_qk", True):
        dims.append(f"Q/K head width ${sv(f, 'mla_qk', True)}$ and V head width ${sv(f, 'mla_v', True)}$")
    if dims:
        prose += " In this model: " + ", ".join(dims) + "."
    out = block("3. Attention: MLA (multi-head latent attention)", prose, *eqs)
    if f["nope"]:
        out += ["Where the model uses NoPE in MLA layers, the RoPE key part is dropped, so $k_{t,i} = k^{C}_{t,i}$.", ""]
    if "gdla" in f["att"].lower() or sv(f, "gdla", True):
        out += ["GDLA applies these MLA-style latent projections to its gated attention layers. Sliding-window layers add the window mask described below.", ""]
    return out


def difftpa(f):
    return block("3. Attention: DiffTPA (differential tensor-product attention)",
                 "Queries, keys and values are built as sums of rank-1 tensor products, which keeps the KV cache small. "
                 "The differential form subtracts a second \"noise\" attention map from the \"signal\" map, and a gate scales the output:",
                 r"Q_t = \tfrac{1}{R}\sum_{r=1}^{R} a^{Q}_r(\bar h_t) \otimes b^{Q}_r(\bar h_t)\quad(\text{same for } K, V)",
                 r"O = \Big(\mathrm{softmax}\big(\tfrac{Q_1K_1^\top}{\sqrt{d_h}}+M\big) - \lambda\,\mathrm{softmax}\big(\tfrac{Q_2K_2^\top}{\sqrt{d_h}}+M\big)\Big)V,\qquad \mathrm{out} = (O \odot \sigma(\bar h W_g))\,W^O")


def attention_mods(f):
    if not f["softmax_attn"]:
        return []
    out = []
    # position
    if f["learned_abs"]:
        pos = None
    elif f["rope"]:
        prose = ("RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position."
                 " The score $q_t^\\top k_s$ then depends only on the offset $t-s$:")
        pos = block("Position: RoPE", prose,
                    r"\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}")
        if f["partial_rope"]:
            pos += ["Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.", ""]
        if f["nope"]:
            pos += ["NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.", ""]
    elif f["nope"]:
        pos = block("Position: NoPE", "The attention layers add no positional signal. Order comes only from the causal mask $M$.")
    else:
        pos = None
    if pos:
        out += pos
    if f["relbias"]:
        out += block("Position: learned relative bias", "Each head adds a learned bias indexed by the query–key distance:",
                     r"S_{i,ts} \leftarrow S_{i,ts} + b_i(t - s)")
    if f["qknorm"] or f["l2qk"]:
        if f["l2qk"]:
            prose, eq = "Queries and keys are L2-normalized (or clipped) per head before the dot product:", \
                r"\hat q = \frac{q}{\lVert q\rVert_2},\quad \hat k = \frac{k}{\lVert k\rVert_2},\qquad S_{ts} = \kappa\, \hat q_t^{\top}\hat k_s"
        else:
            prose = "RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:"
            if f["scaleless"]:
                prose = "A scaleless RMSNorm (no learned $\\gamma$) is applied per head to queries and keys:"
            eq = r"q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)"
        out += block("QK-Norm", prose, eq)
    if f["swa"]:
        prose = "Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:"
        if f["ratio"] and "sliding" in f["ratio"]:
            r = int(f["ratio"].split(":")[0])
            prose = (f"In a {r}:1 pattern, {r} sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:")
        ab = f["ratio_ab"]
        linear = f["gdn"] or f["kda"] or f["mamba2"] or f["mamba3"] or f["deltaproduct"] or f["lightning"]
        if ab and not linear:
            a, b = ab.split(":")
            prose = (f"Local and global layers alternate {a}:{b}: {a} sliding-window layer{'s' if a != '1' else ''}"
                     f" for every {b} global layer{'s' if b != '1' else ''}. Sliding-window layers mask every key more than $w$ positions back:")
        if "chunked" in f["txt"]:
            prose = "Chunked layers restrict attention to keys inside the current chunk. Full layers keep the whole causal mask:"
        w = sv(f, "window")
        eqw = rf",\qquad w = {tex(w)}" if w else ""
        out += block("Sliding-window attention", prose,
                     rf"M^{{\text{{local}}}}_{{ts}} = \begin{{cases}} 0 & t - w < s \le t \\ -\infty & \text{{otherwise}}\end{{cases}}{eqw}")
    if f["sink"]:
        out += block("Attention sinks",
                     "A learned per-head logit $\\zeta_i$ joins the softmax denominator, so a head can put weight on \"nothing\":",
                     r"A_{i,ts} = \frac{e^{S_{i,ts}}}{e^{\zeta_i} + \sum_{s'} e^{S_{i,ts'}}}")
    if f["gated_attn"]:
        out += block("Output gate (gated attention)",
                     "A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:",
                     r"\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O")
    if f["xsa"]:
        out += block("Exclusive self-attention (XSA)",
                     "The output removes its component along the token's own value vector, so attention carries only information from other tokens:",
                     r"o_t \leftarrow o_t - \frac{o_t^{\top} v_t}{\lVert v_t\rVert^2}\, v_t")
    if f["cca"]:
        out += block("CCA (compressed convolutional attention)",
                     "Q, K and V are projected down to a latent width $d_c < d_{\\text{model}}$. Attention then runs entirely in that compressed space, still in a 4:1 GQA layout:",
                     r"\tilde Q = \bar h W^{Q}_{c},\; \tilde K = \bar h W^{K}_{c},\; \tilde V = \bar h W^{V}_{c}\in\mathbb{R}^{T\times d_c},\qquad O = \mathrm{softmax}\big(\tilde Q\tilde K^\top/\sqrt{d_h} + M\big)\tilde V\, W^{O}")
    if f["csa"]:
        out += block("Compressed attention (CSA / HCA)",
                     "Keys and values of each block of $m$ tokens are pooled into one compressed entry. Queries attend to the compressed past plus an uncompressed sliding window:",
                     r"\tilde k_j = \sum_{s \in \text{block } j} \alpha_s\, k_s,\quad \tilde v_j = \sum_{s \in \text{block } j} \alpha_s\, v_s,\qquad o_t = \mathrm{Attn}\big(q_t,\; \{\tilde k_j,\tilde v_j\}_{j} \cup \{k_s, v_s\}_{t-w<s\le t}\big)")
    if f["sparse"]:
        topk, hi = sv(f, "dsa_topk", True), sv(f, "dsa_heads", True)
        sel = (f"the $k = {tex(topk)}$ best-scoring positions" if topk else "the $k$ best-scoring positions (typically 2,048)")
        if hi:
            sel += f", with $H_I = {hi}$ indexer heads"
        out += block("Sparse attention (indexer + top-k)",
                     f"A lightweight indexer scores every past token. Full attention then runs only over {sel}:",
                     r"I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s")
        if "index" in f["txt"] and ("reuse" in f["txt"] or "share" in f["txt"] or "cache" in f["txt"]):
            out += ["Several consecutive layers reuse the same selected set $\\mathcal{S}_t$, so the indexer runs only once per group.", ""]
    if f["kvshare"]:
        out += block("Cross-layer KV sharing",
                     "Later layers do not compute their own K/V. They read the cache of an earlier layer $\\ell' < \\ell$:",
                     r"K^{(\ell)}, V^{(\ell)} := K^{(\ell')}, V^{(\ell')}")
    return out


def linear_mixers(f):
    out = []
    if f["mamba2"] or f["mamba3"]:
        prose = ("Mamba-2 is a selective state-space layer. A data-dependent scalar decay $a_t$ updates a matrix state."
                 " It runs as a scan in $O(T)$ time with a constant-size cache:")
        out += block("Token mixer: Mamba-2 (selective SSM)" if not f["mamba3"] else "Token mixer: Mamba-3 (selective SSM)", prose,
                     r"a_t = \exp(-\Delta_t\, e^{A}),\qquad H_t = a_t\, H_{t-1} + \Delta_t\, \xi_t B_t^{\top},\qquad y_t = H_t\, C_t + D \odot \xi_t",
                     r"\mathrm{out}_t = \big(y_t \odot \mathrm{SiLU}(g_t)\big)\, W^{\text{out}},\qquad (\xi_t, g_t, B_t, C_t, \Delta_t) = \text{projections of } \mathrm{Conv1D}(\bar h)_t")
        if f["mamba3"]:
            out += ["Mamba-3 replaces the Euler step with a trapezoidal discretization and uses complex-valued (rotary) state transitions.", ""]
    if f["mlstm"]:
        out += block("Token mixer: mLSTM (matrix-memory LSTM)",
                     "xLSTM replaces attention with a recurrent matrix memory. Exponential input and forget gates write outer products into $\\mathcal{C}_t$:",
                     r"\mathcal{C}_t = f_t\, \mathcal{C}_{t-1} + i_t\, v_t k_t^{\top},\qquad \nu_t = f_t\, \nu_{t-1} + i_t\, k_t",
                     r"\tilde y_t = \frac{\mathcal{C}_t\, q_t}{\max\{|\nu_t^{\top} q_t|,\, 1\}},\qquad y_t = \omega_t \odot \tilde y_t,\qquad i_t = e^{\tilde\imath_t},\; f_t = \sigma(\tilde f_t)")
    if f["gdn"]:
        out += block("Token mixer: Gated DeltaNet (linear attention with the delta rule)",
                     "A $d_k \\times d_v$ state matrix replaces the KV cache. The delta rule overwrites the value stored at key $k_t$, with strength $\\beta_t$, and a gate $\\alpha_t$ decays old memory:",
                     r"S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^{\top}\big) + \beta_t\, v_t k_t^{\top},\qquad o_t = S_t\, q_t",
                     r"\alpha_t, \beta_t \in (0,1),\quad \lVert q_t\rVert = \lVert k_t\rVert = 1,\qquad \mathrm{out}_t = \big(\mathrm{RMSNorm}(o_t) \odot \mathrm{SiLU}(g_t)\big)W^O")
    if f["kda"]:
        out += block("Token mixer: Kimi Delta Attention (KDA)",
                     "KDA is Gated DeltaNet with a channel-wise decay: a diagonal gate $\\mathrm{Diag}(\\alpha_t)$ lets each key channel forget at its own rate:",
                     r"S_t = \big(I - \beta_t\, k_t k_t^{\top}\big)\,\mathrm{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^{\top},\qquad o_t = S_t^{\top} q_t")
    if f["deltaproduct"]:
        n = re.search(r"(\d+) householder", f["txt"])
        nh = n.group(1) if n else "n_r"
        out += block("Token mixer: Gated DeltaProduct",
                     f"DeltaProduct applies ${nh}$ delta-rule (Householder) updates per token instead of one, which gives a more expressive state transition:",
                     rf"S_{{t,0}} = \alpha_t S_{{t-1}},\qquad S_{{t,j}} = S_{{t,j-1}}\big(I - \beta_{{t,j}} k_{{t,j}}k_{{t,j}}^{{\top}}\big) + \beta_{{t,j}} v_{{t,j}}k_{{t,j}}^{{\top}},\quad j = 1..{nh}",
                     rf"S_t = S_{{t,{nh}}},\qquad o_t = S_t\, q_t")
    if f["lightning"]:
        out += block("Token mixer: Lightning Attention (linear attention)",
                     "Softmax is removed, so attention becomes a running sum of outer products with decay $\\rho$. Lightning Attention computes it block-wise (intra-block masked, inter-block recurrent):",
                     r"S_t = \rho\, S_{t-1} + k_t^{\top} v_t,\qquad o_t = q_t\, S_t")
    if f["shortconv"]:
        title = "Token mixer: LIV / gated short convolution" if f["liv"] else "Gated short convolution"
        prose = ("A cheap local mixer: a depthwise causal convolution over the last $k_c$ tokens, gated on both sides:"
                 if f["liv"] or "ShortConv" in f["rc"] else
                 "Kernel-4 depthwise causal convolutions add cheap local mixing:")
        out += block(title, prose,
                     r"(g^{\text{in}}_t, g^{\text{out}}_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = g^{\text{out}}_t \odot \sum_{j=0}^{k_c-1} w_j \odot \big(g^{\text{in}}_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}")
    return out


def ffn(f):
    if f["gelu"]:
        act = block("4. Feed-forward: GELU MLP",
                    "A position-wise two-layer MLP with $d_{ff} = 4\\,d_{\\text{model}}$:",
                    r"\mathrm{FFN}(x) = \mathrm{GELU}(x W_1 + b_1)\, W_2 + b_2,\qquad \mathrm{GELU}(\chi) = \chi\,\Phi(\chi) \approx \tfrac{\chi}{2}\Big(1+\tanh\big[\sqrt{2/\pi}\,(\chi + 0.044715 \chi^3)\big]\Big)")
        expert = None
    else:
        if f["relu2"]:
            title, eq = "ReLU² MLP", r"\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2"
            prose = "An ungated MLP with a squared ReLU:"
        elif f["geglu"]:
            title, eq = "GeGLU", r"\mathrm{FFN}(x) = \big(\mathrm{GELU}(x W_1) \odot x W_3\big) W_2"
            prose = "A gated MLP with a GELU gate. Biases are omitted:"
        else:
            title, eq = "SwiGLU", r"\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)"
            prose = "A gated MLP: $W_1, W_3 \\in \\mathbb{R}^{d_{\\text{model}}\\times d_{ff}}$, $W_2 \\in \\mathbb{R}^{d_{ff}\\times d_{\\text{model}}}$, with no biases:"
        d, ff = sv(f, "d"), sv(f, "ff")
        if ff:
            where = ""
            nd = sv(f, "dense_first")
            if f["moe"] and nd:
                where = f" It is used in the first {nd} layer{'s' if nd > 1 else ''}, before the MoE layers begin."
            elif f["moe"] and sv(f, "alt_dense", True):
                where = " Dense FFN blocks alternate with MoE blocks."
            dm = f"$d_{{\\text{{model}}}} = {tex(d)}$, " if d else ""
            prose = prose.rstrip(":") + f". Here {dm}$d_{{ff}} = {tex(ff)}$.{where}"
            if sv(f, "ffn_outnorm", True):
                prose += " An output RMSNorm follows $W_2$ in every ReLU² FFN."
            prose += " In formula form:"
        act = block(f"4. Feed-forward: {title}", prose, eq)
        expert = title
    if not f["moe"]:
        return act
    k = f["k"] if f["k"] else "k_{\\text{top}}"
    E = f"{f['E']:,}".replace(",", "{,}") if f["E"] else "E"
    score = r"\sigma(x\, e_j)" if f["sigmoid_router"] else r"\mathrm{softmax}_j(x\, W_r)"
    prose = (f"Each MoE layer holds ${E}$ expert FFNs ({expert}). A router scores them and sends each token to the top ${k}$."
             + (" A shared expert always runs." if f["shared"] else "")
             + (((f" The first {sv(f, 'dense_first')} layers keep a dense FFN." if sv(f, "dense_first") > 1 else " The first layer keeps a dense FFN.") if sv(f, "dense_first") else " The first layer(s) keep a dense FFN.") if f["dense_prefix"] else ""))
    n_sh = sv(f, "shared")
    if n_sh and n_sh > 1:
        prose = prose.replace(" A shared expert always runs.", f" {n_sh} shared experts always run.")
        shared = rf" + \sum_{{m=1}}^{{{n_sh}}} \mathrm{{FFN}}^{{\text{{sh}}}}_m(x)"
    else:
        shared = r" + \mathrm{FFN}_{\text{shared}}(x)" if f["shared"] else ""
    if sv(f, "dexp"):
        prose += f" Each routed expert has width $d_{{ff}}^{{(e)}} = {tex(sv(f, 'dexp'))}$."
    nz = sv(f, "zero_experts", True)
    if nz:
        prose += (f" The router also sees {nz} identity (zero-compute) experts, $\\mathrm{{FFN}}_j(x) = x$,"
                  " so a token that picks them spends less compute.")
    routed = r"\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x)"
    moe_eq = rf"\mathrm{{MoE}}(x) = {routed}{shared}"
    if sv(f, "moe_scale", True):
        prose += " The routed sum and the shared FFN are added and divided by $\\sqrt 2$."
        moe_eq = rf"\mathrm{{MoE}}(x) = \tfrac{{1}}{{\sqrt 2}}\Big({routed}{shared}\Big)"
    elif sv(f, "moe_half", True):
        prose += " The routed sum and the shared FFN are added and scaled by $\\tfrac12$."
        moe_eq = rf"\mathrm{{MoE}}(x) = \tfrac{{1}}{{2}}\Big({routed}{shared}\Big)"
    elif sv(f, "norm_expert_out", True):
        prose += " The routed sum and the shared output are each RMSNorm'd before they are added."
        moe_eq = rf"\mathrm{{MoE}}(x) = \mathrm{{RMSNorm}}\Big({routed}\Big) + \mathrm{{RMSNorm}}\big(\mathrm{{FFN}}_{{\text{{shared}}}}(x)\big)"
    eqs = [
        rf"s_j = {score},\qquad \mathcal{{T}} = \mathrm{{TopK}}(\{{s_j\}}_{{j=1}}^{{{E}}},\, {k}),\qquad g_j = \frac{{s_j}}{{\sum_{{j'\in\mathcal{{T}}}} s_{{j'}}}}",
        moe_eq,
    ]
    if f["latentmoe"]:
        dl, d = sv(f, "dlat"), sv(f, "d")
        dims = (f" Here the latent width is $d_{{\\ell}} = {tex(dl)}$" + (f" (from $d_{{\\text{{model}}}} = {tex(d)}$)" if d else "") + "." if dl else "")
        prose += (" LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum."
                  + dims + (" The shared expert stays at full width." if f["shared"] else ""))
        eqs[1] = rf"\mathrm{{MoE}}(x) = \Big(\sum_{{j\in\mathcal{{T}}}} g_j\, \mathrm{{FFN}}_j(x W_{{\downarrow}})\Big) W_{{\uparrow}}{shared},\qquad W_{{\downarrow}} \in \mathbb{{R}}^{{d_{{\text{{model}}}}\times d_{{\ell}}}}"
    if "hash-based routing" in f["txt"] or sv(f, "hash_first", True):
        nh = sv(f, "hash_first", True)
        which = f"The first {nh} MoE layers use" if nh else "Some layers use"
        prose += f" {which} hash-based routing, where $\\mathcal{{T}}$ is a fixed function of the token id."
    if sv(f, "scmoe", True):
        prose += (" The MoE is a shortcut branch: it reads the stream earlier in the block and its output is added"
                  " at the end of the block, so it runs in parallel with the attention sublayers (section 5).")
    if sv(f, "farskip", True):
        prose += (" FarSkip-Collective: the routed experts read the block input instead of the post-attention stream,"
                  " so their communication overlaps with attention.")
    return act + block("4b. Mixture of experts", prose, *eqs)


def residual(f):
    mixer = "\\mathrm{Mix}"
    N = "LN" if f["layernorm"] else (f["norm_name"] if f["norm_name"] == "GatedNorm" else "RMSNorm")
    F = "MoE" if f["moe"] else "FFN"
    h0, h1, u = r"h^{(\ell-1)}", r"h^{(\ell)}", r"u^{(\ell)}"
    if f["norm_name"] == "GeoNorm":
        prose = ("Post-norm: each sublayer output is added to the residual stream, and the sum is then normalized with GeoNorm."
                 " The sublayers read the stream without a pre-norm:")
        eqs = [rf"{u} = \mathrm{{GeoNorm}}\big({h0} + {mixer}({h0})\big),\qquad {h1} = \mathrm{{GeoNorm}}\big({u} + \mathrm{{{F}}}({u})\big)"]
    elif f["postnorm"]:
        prose = ("OLMo places RMSNorm on the sublayer output, inside the residual branch (post-norm). It does not normalize the input:")
        eqs = [rf"{u} = {h0} + \mathrm{{RMSNorm}}\big({mixer}({h0})\big),\qquad {h1} = {u} + \mathrm{{RMSNorm}}\big(\mathrm{{FFN}}({u})\big)"]
    elif f["parallel"]:
        prose = (f"Parallel block: one {N} feeds both the attention and the {F}, and both outputs join the residual stream in a single add:")
        eqs = [rf"{h1} = {h0} + \mathrm{{Attn}}\big(\mathrm{{{N}}}({h0})\big) + \mathrm{{{F}}}\big(\mathrm{{{N}}}({h0})\big)"]
    elif sv(f, "ngpt", True):
        prose = ("nGPT-style normalized residuals: the hidden state stays on the unit sphere. Each sublayer moves the state toward"
                 " its normalized output by a learned per-channel step $\\alpha$, then renormalizes with the L2 norm:")
        eqs = [rf"{u} = \mathrm{{L2}}\Big({h0} + \alpha_A \odot \big(\mathrm{{L2}}({mixer}({h0})) - {h0}\big)\Big),\qquad {h1} = \mathrm{{L2}}\Big({u} + \alpha_F \odot \big(\mathrm{{L2}}(\mathrm{{FFN}}({u})) - {u}\big)\Big)"]
    elif f["sandwich"]:
        Nn = N if N != "RMSNorm" else "Norm"
        prose = "Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:"
        eqs = [rf"{u} = {h0} + \mathrm{{{Nn}}}\big({mixer}(\mathrm{{{Nn}}}({h0}))\big),\qquad {h1} = {u} + \mathrm{{{Nn}}}\big(\mathrm{{{F}}}(\mathrm{{{Nn}}}({u}))\big)"]
    else:
        prose = "Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:"
        eqs = [rf"{u} = {h0} + {mixer}\big(\mathrm{{{N}}}({h0})\big),\qquad {h1} = {u} + \mathrm{{{F}}}\big(\mathrm{{{N}}}({u})\big)"]
    prose = "$\\mathrm{Mix}$ is the layer's token mixer from section 3. " + prose
    if (f["mamba2"] or f["mamba3"]) and ("+" in f["mix"] or sv(f, "nope_attn", True)) and not sv(f, "geonorm", True):
        prose = ("In this stack the token mixers and the FFN/MoE layers are separate layers, not paired inside one block."
                 " Each layer $F$ (attention, Mamba or FFN/MoE) has its own pre-norm residual update:")
        eqs = [r"h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{Attn},\, \mathrm{Mamba},\, \mathrm{FFN/MoE}\}"]
    if sv(f, "loopcond", True):
        prose = ("Each layer is a single sublayer $F_\\ell$ (FFN, Gated DeltaProduct or GQA) with its own normalized residual update:")
        eqs = [r"h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{FFN},\, \mathrm{GDP},\, \mathrm{GQA}\}"]
    out = block("5. Decoder block and residual stream", prose, *eqs)
    if sv(f, "gated_blend", True):
        out += block("Gated residual blend",
                     "The residual add is a learned gated blend rather than a plain sum. Each sublayer has its own gate vector $g$:",
                     r"h \leftarrow h + g \odot \mathrm{Norm}\big(F(\mathrm{Norm}(h))\big),\qquad g \text{ learned}")
    if sv(f, "shortconv_out", True):
        out += block("Short convolution on sublayer outputs",
                     "A depthwise causal convolution with kernel 4 follows the attention output and the MoE output, before each residual add:",
                     r"h \leftarrow h + \mathrm{Conv}_4\big(F(\mathrm{Norm}(h))\big),\qquad \mathrm{Conv}_4(y)_t = \sum_{j=0}^{3} w_j \odot y_{t-j}")
    if sv(f, "scmoe", True):
        out += block("Shortcut MoE",
                     "The MoE branch reads the stream part-way through the block, and its output is added only at the end, so it overlaps with the dense sublayers in between:",
                     r"h^{(\ell)} = \mathrm{DenseSublayers}\big(h^{(\ell-1)}\big) + \mathrm{MoE}\big(\mathrm{RMSNorm}(h^{\text{mid}})\big)")
    if f["mhc"] and f["ihc"]:
        n = f["mhc_n"]
        out += block("Identity hyper-connections (iHC)",
                     f"The residual stream is kept as $n = {n}$ parallel branches $r_1..r_{n}$. iHC Read RMSNorms the {n}-branch state and collapses it with one scalar gate per branch."
                     " iHC Write adds the sublayer output to every branch with its own scalar gate. Unlike mHC there is no branch-mixing matrix $\\mathcal{H}^{\\text{res}}$:",
                     rf"x^{{\text{{in}}}} = \sum_{{i=1}}^{{{n}}} \sigma(a_i)\, \mathrm{{RMSNorm}}(r)_i,\qquad r_i \leftarrow r_i + s_i\, F(x^{{\text{{in}}}}),\quad i = 1..{n}")
    elif f["mhc"]:
        n = f"n = {f['mhc_n']}" if f["mhc_n"] else "n"
        out += block("Manifold-constrained hyper-connections (mHC)",
                     f"The residual stream widens to ${n}$ parallel streams $H \\in \\mathbb{{R}}^{{n\\times d}}$. Learned maps read from the streams, write to them, and mix them. The mixing matrix is kept doubly stochastic (Sinkhorn), so the signal norm stays stable:",
                     r"H^{(\ell)} = \mathcal{H}^{\text{res}}_\ell\, H^{(\ell-1)} + (\mathcal{H}^{\text{post}}_\ell)^{\top}\, F\big(\mathcal{H}^{\text{pre}}_\ell H^{(\ell-1)}\big),\qquad \mathcal{H}^{\text{res}}_\ell \in \text{Birkhoff polytope}")
        if f["mhc_n"]:
            out += [f"Before the final norm an mHC head mixes the {f['mhc_n']} streams back into one ({f['mhc_n']} to 1).", ""]
    if f["attnres"]:
        nb = f["attnres_n"]
        extra = (f" The layers are grouped into {nb} blocks; $m_0$ is the token embedding and $m_i$ the summary of block $i$."
                 " A final block AttnRes mixes all summaries before the last norm." if nb else "")
        out += block("Block attention residuals",
                     "Each sublayer input is a learned softmax-weighted mix of the earlier block outputs $m_0..m_{j-1}$ (and the current partial sum), rather than their plain sum." + extra,
                     r"h^{\text{in}}_{j} = \sum_{i<j} \alpha_{j,i}\, m_i,\qquad \alpha_{j,\cdot} = \mathrm{softmax}_i\big((q^{\text{res}}_j)^{\top}\,\mathrm{RMSNorm}(m_i)\big)")
    if f["gatedres"]:
        nb = f["gr_n"] or 4
        out += block("Gated residuals",
                     f"The residual is split into {nb} branches. GR Read normalizes each branch and takes a gated average as the sublayer input; GR Write adds the output back to every branch with a scalar gate:",
                     rf"x^{{\text{{in}}}} = \sum_{{b=1}}^{{{nb}}} \sigma(g_b) \odot \mathrm{{RMSNorm}}(r_b),\qquad r_b \leftarrow r_b + s_b\, F(x^{{\text{{in}}}})")
    if f["looped"]:
        R = f["loop_R"]
        Rtxt = (f"$P = {R}$" if isinstance(R, int) else f"$P \\in \\{{{R.replace('-', ',..,')}\\}}$") if R else "$P$"
        prose = (f"The same block weights $\\theta$ are applied for {Rtxt} passes. Some models re-inject the input-stack output $\\eta$ before each pass:")
        if sv(f, "loopcond", True):
            prose = (f"The same middle layers run for {Rtxt} passes. Before each pass the state is reset to state + input-stack output $\\eta$."
                     " Each middle layer's RMSNorm is conditioned on the loop index $p$ and pass count $P$ through a rank-256 adapter:")
        out += block("Looped (recurrent-depth) stack", prose,
                     r"h^{[p]} = f_\theta\big(h^{[p-1]} (+\, \eta)\big),\quad p = 1..P,\qquad \text{block applications} = L_{\text{loop}} \times P")
    if sv(f, "ncp", True):
        out += block("Next concept prediction",
                     "An encoder produces token states $h^{\\text{enc}}_t$. Groups of 4 are mean-pooled into concepts; a predictor stack forecasts the next concept,"
                     " which is quantized with 32 codebooks, repeated over the 4 positions it covers and added back before the token decoder:",
                     r"c_j = \tfrac14 \sum_{t=4j}^{4j+3} h^{\text{enc}}_t,\qquad \hat c_{j+1} = \mathrm{Quant}_{32}\big(\mathrm{Pred}(c_{\le j})\big),\qquad h^{\text{dec}}_t = h^{\text{enc}}_t + \hat c_{\lfloor t/4 \rfloor}")
    return out


def schedule(f):
    prose = f"Layer mix: **{f['mix']}**."
    ratio = f["ratio"]
    ab = f["ratio_ab"]
    linear = f["gdn"] or f["kda"] or f["mamba2"] or f["mamba3"] or f["deltaproduct"] or f["lightning"]
    if ab:
        a, b = (int(x) for x in ab.split(":"))
        if b == 1:
            kind = "full (softmax) attention" if linear else "global attention"
            prose += (f" With a {a}:1 ratio, layer $\\ell$ uses {kind} when $\\ell \\bmod {a+1} = 0$,"
                      f" and the {'linear-time mixer' if linear else 'sliding-window attention'} otherwise.")
        else:
            prose += f" Local and global layers repeat in a {a}:{b} pattern."
    elif ratio:
        r = int(ratio.split(":")[0])
        kind = "global/full attention" if "sliding" in ratio else "full (softmax) attention"
        prose += f" With a {r}:1 ratio, layer $\\ell$ uses {kind} when $\\ell \\bmod {r+1} = 0$, and the cheaper mixer otherwise."
    Ls = [int(x) for x in re.findall(r"(\d+) (?:[A-Za-z])", f["mix"])]
    Lspec = sv(f, "L")
    eq = None
    if not f["looped"] and "×" not in f["mix"] and (Lspec or Ls) and not f["encdec"] and not sv(f, "ncp", True):
        if Lspec:
            eq = rf"h^{{({Lspec})}} = \big(\mathrm{{Block}}_{{{Lspec}}} \circ \cdots \circ \mathrm{{Block}}_1\big)\big(h^{{(0)}}\big)"
        else:
            eq = r"h^{(L)} = \big(\mathrm{Block}_L \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)"
    out = ["### 6. Layer stack", "", prose, ""]
    if eq:
        out += ["$$", eq, "$$", ""]
    el = sv(f, "kv_elems")
    recurrent = f["gdn"] or f["kda"] or f["mamba2"] or f["mamba3"] or f["mlstm"] or f["lightning"] or f["deltaproduct"]
    if el:
        kvnote = f"KV cache per token (from the gallery's memory calculator): {el:,} cached values over all layers, {kib(el)} in bf16."
        L_, kv_, d_, h_ = sv(f, "L"), sv(f, "kv"), sv(f, "d"), sv(f, "h")
        if f["mha"] and not kv_:
            kv_ = h_
        dh_ = sv(f, "dh") or (d_ // h_ if d_ and h_ and d_ % h_ == 0 else None)
        plain = f["softmax_attn"] and not (f["mla"] or f["swa"] or recurrent or f["sparse"] or f["csa"] or f["kvshare"] or f["looped"])
        out += [kvnote, ""]
        if plain and L_ and kv_ and dh_ and 2 * L_ * kv_ * dh_ == el:
            out += ["Every layer caches one key and one value vector per KV head:", "",
                    "$$", rf"2 \cdot L \cdot n_{{kv}} \cdot d_h = 2 \cdot {L_} \cdot {kv_} \cdot {dh_} = {tex(el)}", "$$", ""]
        notes = []
        if sv(f, "kv_note"):
            notes.append(sv(f, "kv_note"))
        if f["mla"]:
            notes.append("For MLA layers the cache is $d_c + d_R$ values per layer, not $2\\,n_{kv} d_h$.")
        if recurrent:
            notes.append("Recurrent layers keep a fixed-size state instead, whatever the context length.")
        if notes:
            out += [" ".join(notes), ""]
    elif f["kv"]:
        kvnote = "KV cache per token (bf16, from the fact sheet): " + f["kv"] + "."
        if f["mla"]:
            kvnote += " For MLA layers the cache is $d_c + d_R$ values per layer, not $2\\,n_{kv} d_h$."
        elif f["softmax_attn"]:
            kvnote += " For softmax-attention layers it is $2\\, n_{kv}\\, d_h$ values per layer."
        if recurrent:
            kvnote += " Recurrent layers keep a fixed-size state instead, whatever the context length."
        out += [kvnote, ""]
    return out


def output(f):
    N = "LN" if f["layernorm"] else (f["norm_name"] if f["norm_name"] == "GatedNorm" else "RMSNorm")
    prose = "The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\\tau$:"
    if f["tied"] or f["gpt2"]:
        prose = "The embedding is tied, so $W_U = W_E^{\\top}$. " + prose
    elif "tied" in (f.get("s") or {}) and not f["tied"]:
        prose = "The output matrix $W_U$ is a separate (untied) parameter. " + prose
    eqs = [rf"z = \mathrm{{{N}}}\big(h^{{(L)}}_t\big)\, W_U \in \mathbb{{R}}^{{|V|}},\qquad P(x_{{t+1}} = v \mid x_{{\le t}}) = \frac{{e^{{z_v/\tau}}}}{{\sum_{{u}} e^{{z_u/\tau}}}}"]
    out = block("7. Unembedding and next-token probability", prose, *eqs)
    cap = sv(f, "softcap", True)
    if cap:
        out += [f"Logits are soft-capped at $\\mathrm{{cap}} = {cap}$ before the softmax:", "",
                "$$", r"z \leftarrow \mathrm{cap} \cdot \tanh(z / \mathrm{cap})", "$$", ""]
    out += ["Training minimizes next-token cross-entropy, $\\mathcal{L} = -\\frac{1}{T}\\sum_t \\log P(x_{t+1}\\mid x_{\\le t})$.", ""]
    if f["mtp"]:
        out += block("Multi-token prediction (MTP)",
                     "Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:",
                     r"h'^{(\delta)}_t = \mathrm{Block}_\delta\big(W_\delta[\mathrm{RMSNorm}(h'^{(\delta-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+\delta}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda_{\text{MTP}}}{D_{\text{MTP}}}\sum_{\delta=1}^{D_{\text{MTP}}} \mathcal{L}^{(\delta)}_{\text{MTP}}")
    if f["encdec"]:
        out += ["This model splits its stack into a causal encoder and a decoder. The decoder's global attention reads K/V computed from the final encoder states.", ""]
    return out


def render(m, spec=None):
    f = features(m)
    if spec:
        apply_spec(f, spec)
    ctx = f" Context window: {f['ctx']} tokens." if f["ctx"] and f["ctx"] != "N/A" and not spec else ""
    L = [START, "## Math overview", "",
         f"Notation follows [Inside the Transformer]({REF}). $h^{{(\\ell)}} \\in \\mathbb{{R}}^{{T\\times d_{{\\text{{model}}}}}}$ is the residual stream"
         " after layer $\\ell$, $\\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads,"
         " $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram." if spec else
         f"Notation follows [Inside the Transformer]({REF}). $h^{{(\\ell)}} \\in \\mathbb{{R}}^{{T\\times d_{{\\text{{model}}}}}}$ is the residual stream"
         " after layer $\\ell$, $\\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads,"
         " $d_h$ the head width, and $|V|$ the vocabulary size." + ctx, ""]
    L += ["**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token"
          " meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a"
          " *Why this design* note explains what problem the component solves. The flowchart redraws the"
          " architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows"
          " one sentence from raw text to next-token probabilities with this model's real sizes.", ""]
    L += spec_table(f)
    L += ["### Layer flow (from the diagram)", "",
          "Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.", "",
          "```mermaid"] + flowchart(f, m, sv) + ["```", ""]
    L += walkthrough(f, m, sv)
    L += embedding(f)
    L += normalization(f)
    core = attention_core(f)
    mix = linear_mixers(f)
    if core and mix:
        L += [f"### 3. Token mixers", "", f"{m['name']} interleaves softmax attention with linear-time mixers: *{f['att']}*.", ""]
        core = [ln.replace("### 3. Attention:", "#### Attention:") for ln in core]
        mix = [ln.replace("### ", "#### ") for ln in mix]
        L += core + [ln.replace("### ", "#### ") for ln in attention_mods(f)] + mix
    elif core:
        L += core + [ln.replace("### ", "#### ") for ln in attention_mods(f)]
    else:
        mix = [ln.replace("### Token mixer:", "### 3. Token mixer:", 1) for ln in mix]
        L += mix
    L += ffn(f)
    L += residual(f)
    L += schedule(f)
    L += output(f)
    L += [END]
    return "\n".join(annotate(L))


def insert(readme, section):
    if START in readme:
        return re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: section, readme, flags=re.S)
    for anchor in ("## Related concepts", "## Further reading and tools", "---\nSource:"):
        if anchor in readme:
            return readme.replace(anchor, section + "\n\n" + anchor, 1)
    return readme.rstrip() + "\n\n" + section + "\n"


def main(root=ROOT):
    specs = load_specs()
    n = 0
    for meta in sorted(glob.glob(os.path.join(root, "[0-9][0-9][0-9]_*", "metadata.json"))):
        m = json.load(open(meta))
        folder = os.path.dirname(meta)
        path = os.path.join(folder, "README.md")
        old = open(path).read()
        new = insert(old, render(m, specs.get(os.path.basename(folder)[:3])))
        if new != old:
            open(path, "w").write(new)
            n += 1
    print(f"updated {n} READMEs")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT)
