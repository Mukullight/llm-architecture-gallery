"""Step-by-step walkthrough of one sentence through a model, in the style of
"Inside the Transformer" (https://factity.github.io/safe-ai/interp_test):
precise algorithms with tensor shapes at every step, the exact formulas, short
PyTorch snippets right after the math they implement, and small worked numbers.

All sizes come from the model's diagram specs (scripts/diagram_specs.jsonl) and
metadata; toy numbers are labelled as such. Used by math_overview.py.
"""
import math
import re

SENT = "The cat sat on the mat"
PIECES = ["The", "␣cat", "␣sat", "␣on", "␣the", "␣mat"]
T = 6

TOKENIZERS = [  # name prefix -> (scheme, description)
    ("GPT-2", ("BPE", 50257, "GPT-2's byte-level BPE tokenizer: 256 byte tokens, 50,000 learned merges and one `<|endoftext|>` token, 50,257 in total")),
    ("Llama 3", ("BPE", 128256, "Llama 3's tiktoken-based byte-level BPE tokenizer (128,000 regular tokens plus 256 reserved special tokens)")),
    ("Gemma", ("SentencePiece", None, "Gemma's SentencePiece tokenizer (about 262k pieces, with byte fallback for unseen characters)")),
    ("gpt-oss", ("BPE", None, "OpenAI's o200k-family byte-level BPE tokenizer (about 200k tokens)")),
    ("Qwen", ("BPE", None, "Qwen's byte-level BPE tokenizer (about 151k tokens)")),
]


# ----------------------------------------------------------------- formatting
def n(x):
    """Number for LaTeX: 4096 -> 4{,}096."""
    return f"{x:,}".replace(",", "{,}")


def f(x, d=3):
    s = f"{x:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def vec(xs, d=3):
    return "[" + ",\\ ".join(f(x, d) for x in xs) + "]"


def big(x):
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if x >= div:
            return f"{x / div:.2f}".rstrip("0").rstrip(".") + suf
    return str(int(x))


def gib(nbytes):
    return f"{nbytes / 2**30:,.1f} GiB" if nbytes >= 2**30 else f"{nbytes / 2**20:,.1f} MiB"


def shape(*dims):
    return "$(" + ",\\ ".join(n(x) if isinstance(x, int) else str(x) for x in dims) + ")$"


def softmax(zs, tau=1.0):
    e = [math.exp(z / tau) for z in zs]
    s = sum(e)
    return [x / s for x in e]


def vocab(v):
    if not v:
        return None, False
    v = str(v).strip().lower()
    try:
        if v.endswith("k"):
            return int(float(v[:-1]) * 1000), False
        return int(v.replace(",", "")), True
    except ValueError:
        return None, False


def params_from_scale(s):
    """(total, active) parameter counts in units, parsed from the 'Scale' fact."""
    if not s:
        return None, None
    act = re.search(r"([\d.]+)\s*B active", s)
    tot = re.search(r"([\d.]+)\s*B (?:total|parameters|backbone)", s) or re.match(r"\s*([\d.]+)\s*B", s)
    t = float(tot.group(1)) * 1e9 if tot else None
    a = float(act.group(1)) * 1e9 if act else t
    return t, a


def tokens_from_data(s):
    m = re.match(r"\s*[≈~>]*\s*([\d.]+)\s*T tokens", s or "")
    return float(m.group(1)) * 1e12 if m else None


# -------------------------------------------------------------------- helpers
def head_dim(F, sv):
    """(d_h, how we know it)."""
    if sv(F, "dh"):
        return sv(F, "dh"), "diagram"
    if F["mla"]:
        return (sv(F, "mla_qk", True), "diagram") if sv(F, "mla_qk", True) else (None, None)
    d, L, nh, nkv, el = sv(F, "d"), sv(F, "L"), sv(F, "h"), sv(F, "kv"), sv(F, "kv_elems")
    if F["mha"] and nh and not nkv:
        nkv = nh
    recurrent = any(F.get(k) for k in ("gdn", "kda", "mamba2", "mamba3", "mlstm", "lightning", "deltaproduct"))
    plain = F["softmax_attn"] and not (F["mla"] or F["swa"] or recurrent or F["sparse"] or F["csa"] or F["kvshare"] or F["looped"])
    if plain and el and L and nkv and el % (2 * L * nkv) == 0:
        return el // (2 * L * nkv), "cache"
    if d and nh and d % nh == 0:
        return d // nh, "assumed"
    return None, None


def linear_names(F):
    return [nm for k, nm in (("gdn", "Gated DeltaNet"), ("kda", "Kimi Delta Attention"), ("deltaproduct", "Gated DeltaProduct"),
                             ("mamba2", "Mamba-2"), ("mamba3", "Mamba-3"), ("mlstm", "mLSTM"), ("lightning", "Lightning attention")) if F.get(k)]


# ---------------------------------------------------------------- walkthrough
def walkthrough(F, m, sv):
    name = m["name"]
    facts = m["facts"]["Architecture and specifications"]
    train = m["facts"].get("Training and benchmarks", {})
    d, L = sv(F, "d"), sv(F, "L")
    nh, nkv = sv(F, "h") or F.get("n_h"), sv(F, "kv") or F.get("n_kv")
    if F["mha"] and nh and not nkv:
        nkv = nh
    dh, dh_src = head_dim(F, sv)
    ff = sv(F, "ff")
    V, exact = vocab(sv(F, "vocab"))
    Vs = sv(F, "vocab")
    tok = next((t for p, t in TOKENIZERS if name.startswith(p)), None)
    if tok and tok[1] and V and not exact and abs(tok[1] - V) / tok[1] < 0.03:
        V, exact = tok[1], True
    D = n(d) if d else r"d_{\text{model}}"
    norm = "LayerNorm" if F["layernorm"] else "RMSNorm"
    tied = F["tied"] or F["gpt2"]
    gpt2 = F["gpt2"]
    p_drop = 0.1 if gpt2 else 0.0
    linear = linear_names(F)
    out = []
    A = out.append

    def para(*xs):
        out.extend(list(xs) + [""])

    # ------------------------------------------------------------ intro
    para(f"### Step-by-step walkthrough: one sentence through {name}")
    para(f"This walkthrough follows *{SENT}* through {name} from raw text to a next-token probability, one operation at a time."
         " Each step gives the algorithm, the tensor shape after every operation (with this model's real sizes), a short"
         " PyTorch snippet that does the same thing, and a small worked example. The toy vectors are made up and kept to"
         " 4 numbers so you can check them by hand; every size and count is this model's own.")
    rows = [("$B$", "batch size (sentences processed together)", "1"),
            ("$T$", "sequence length in tokens", "6"),
            ("$d_{\\text{model}}$", "model width: length of every token vector in the residual stream", f"{d:,}" if d else "not given"),
            ("$L$", "number of decoder layers", str(L) if L else "not given"),
            ("$\\lvert V\\rvert$", "vocabulary size", (f"{V:,}" if exact else f"≈ {Vs}") if Vs else "not given")]
    if F["softmax_attn"]:
        rows += [("$n_h$", "query heads per attention layer", str(nh) if nh else "not given"),
                 ("$n_{kv}$", "key/value heads per attention layer", str(nkv) if nkv else "not given"),
                 ("$d_h$", "width of one attention head", (str(dh) + {"diagram": "", "cache": " (from the KV-cache size)",
                                                                     "assumed": " (assumed $d_{\\text{model}}/n_h$; the diagram does not give it)"}[dh_src]) if dh else "not given")]
    if F["mla"]:
        for key, sym, mean in (("mla_dc", "$d_c$", "width of the compressed key/value latent (what MLA caches)"),
                               ("mla_q", "$d_c'$", "width of the compressed query latent"),
                               ("mla_v", "$d_v$", "width of one value head")):
            if sv(F, key, True):
                rows.append((sym, mean, f"{sv(F, key, True):,}"))
        if not dh:
            rows = [r for r in rows if r[0] != "$d_h$"]
    if ff:
        rows.append(("$d_{ff}$", "hidden width of the dense feed-forward network", f"{ff:,}"))
    if F["moe"] and (sv(F, "E") or F.get("E")):
        rows.append(("$E$, $k$", "routed experts per MoE layer, experts chosen per token", f"{sv(F, 'E') or F.get('E')}, {sv(F, 'k') or F.get('k') or '?'}"))
    para("**Dimensions used below**", "| Symbol | Meaning | Value in " + name + " |", "|---|---|---|",
         *[f"| {a} | {b} | {c} |" for a, b, c in rows])
    out.pop()  # keep table and following blank line tidy
    A("")

    # ------------------------------------------------------------ 1. tokenize
    scheme = tok[0] if tok else None
    nmerge = f"about {n(V - 256)}" if V else "$\\lvert V\\rvert - 256$"
    para("#### Step 1. Tokenize the text (byte-pair encoding)")
    para("A network can only multiply numbers, so the text first becomes a list of integers. Two extremes don't work well:"
         " one id per *word* needs millions of ids and still fails on new words, while one id per *byte* needs only 256 ids"
         " but makes every sentence 3 to 4 times longer, and attention cost grows with the square of the length."
         " Subword tokenizers sit in between: common words are one token, rare words are split into a few pieces, and any"
         " string can still be written, because single bytes remain in the vocabulary.")
    para(f"**Tokenizer of {name}:** " + (tok[2] + "." if tok else
         f"a subword tokenizer with {('$' + n(V) + '$') if exact else ('about ' + Vs) if Vs else 'a fixed number of'} entries;"
         " the diagram does not name the scheme, but nearly all current LLMs use byte-level BPE, described below."))
    para("**Training the merges (done once, before the model is trained).** Byte-level BPE learns its vocabulary from a large text sample:")
    para("1. Pre-split the text with a regular expression into chunks $c_1, c_2, \\dots$ (words with their leading space, numbers, punctuation), so merges never cross a word boundary.",
         "2. Write each chunk as UTF-8 bytes $b = (b_1, \\dots, b_l)$ with $b_i \\in \\{0, \\dots, 255\\}$. The starting vocabulary is the 256 bytes, $V_0 = \\{0, \\dots, 255\\}$.",
         "3. For $k = 1, 2, \\dots, N$: count every adjacent pair of ids in the whole sample, take the most frequent pair $(p_k, q_k) = \\arg\\max_{(p,q)} \\mathrm{freq}(p, q)$,"
         " give it a new id $r_k = 255 + k$, add it to the vocabulary ($V_k = V_{k-1} \\cup \\{r_k\\}$) and replace every occurrence of the pair by $r_k$.",
         f"4. Stop after $N$ merges. With {('$\\lvert V\\rvert = ' + n(V) + '$') if exact else 'this vocabulary'}, $N$ is {nmerge} minus the special tokens. The ordered merge list $\\mathcal{{M}} = ((p_1, q_1) \\to r_1, \\dots)$ *is* the tokenizer.")
    para("**Encoding our sentence.** The 22 characters of *The cat sat on the mat* are 22 bytes (all ASCII):"
         " `T`=84, `h`=104, `e`=101, `␣`=32, `c`=99, `a`=97, `t`=116, `s`=115, `o`=111, `n`=110, `m`=109."
         " After pre-splitting into `The`, `␣cat`, `␣sat`, `␣on`, `␣the`, `␣mat`, the merges are applied to each chunk in the order they were learned."
         " With a toy merge list $(99, 97) \\to 256$, $(256, 116) \\to 257$, $(32, 257) \\to 258$, the chunk `␣cat` goes:")
    para("| Step | Merge applied | Sequence |", "|---|---|---|",
         "| start | | $[32,\\ 99,\\ 97,\\ 116]$ (`␣` `c` `a` `t`) |",
         "| 1 | $(99, 97) \\to 256$ | $[32,\\ 256,\\ 116]$ (`␣` `ca` `t`) |",
         "| 2 | $(256, 116) \\to 257$ | $[32,\\ 257]$ (`␣` `cat`) |",
         "| 3 | $(32, 257) \\to 258$ | $[258]$ (`␣cat`) |")
    para("The real tokenizer learned these merges at other positions in its list, so the real id of `␣cat` is a different number,"
         " but the procedure is exactly this. Every word in our sentence is common, so each chunk collapses to a single token:"
         " 22 bytes become $T = 6$ tokens, about 3.7 bytes per token, which is typical for English.")
    para("| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |", "|---|---|---|---|---|---|---|",
         "| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |",
         "| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |")
    para("`The` and `␣the` are different tokens (capital letter, leading space). A rare word such as *tokenization* would"
         " end as two or three pieces, for example `token` + `ization`. Many models also prepend a beginning-of-sequence"
         " token, which would make $T = 7$; we keep $T = 6$.")
    para("**Decoding** runs the merges backwards: each id $r_k$ expands into its pair $(p_k, q_k)$, recursively, until only"
         " bytes remain; the bytes are then read as UTF-8. So $258 \\to (32, 257) \\to (32, 256, 116) \\to (32, 99, 97, 116) \\to$ `␣cat`."
         " Encoding and then decoding always gives back the original text.")
    para("| Scheme | How it works | Used by |", "|---|---|---|",
         "| Byte-level BPE | Start from the 256 bytes, repeatedly merge the most frequent adjacent pair | GPT-2/3/4, Llama 3, Qwen, DeepSeek, most current LLMs |",
         "| WordPiece | Like BPE, but merges the pair that most increases the likelihood of the training text | BERT |",
         "| Unigram LM | Start from a large piece set and prune the pieces whose removal hurts likelihood least | T5, ALBERT (via SentencePiece) |",
         "| SentencePiece | A library that runs BPE or Unigram directly on raw text, writing spaces as `▁` | Gemma, Llama 1/2, T5 |")
    if scheme:
        para(f"{name} uses **{scheme}**. In code, tokenization is one call, and the result is a $(B, T)$ tensor of integers:")
    else:
        para("In code, tokenization is one call, and the result is a $(B, T)$ tensor of integers:")
    para("```python", 'ids = tokenizer.encode("The cat sat on the mat")   # 6 integers, each in [0, |V|)',
         "x = torch.tensor([ids])                          # shape (B, T) = (1, 6)", "```")

    # ------------------------------------------------------------ 2. embed
    para("#### Step 2. Token embedding")
    para("Each id is replaced by a learned vector of $d_{\\text{model}}$ numbers. The vectors are trained so that geometry carries"
         " meaning: tokens used in similar ways point in similar directions, so their dot product is large. Nothing is"
         " computed at this step beyond a table lookup.")
    emb_params = V * d if V and d else None
    para("**Algorithm 1 · Token embedding**",
         f"- Input: token ids $x \\in \\{{0, \\dots, \\lvert V\\rvert - 1\\}}^{{B \\times T}}$, here shape {shape(1, T)}.",
         f"- Parameter: the embedding matrix $W_E \\in \\mathbb{{R}}^{{\\lvert V\\rvert \\times d_{{\\text{{model}}}}}}$, one row per vocabulary entry"
         + (f": {('$' + n(V) + '$') if exact else Vs} × ${D}$ = {'' if exact else 'about '}{big(emb_params)} numbers ({gib(emb_params * 2)} in bf16)." if emb_params else "."),
         f"- Lookup: $E_{{b,t,:}} = W_E[x_{{b,t}}, :]$ for every batch index $b$ and position $t$.",
         (f"- Scale: $E \\leftarrow \\sqrt{{d_{{\\text{{model}}}}}}\\, E = {f(math.sqrt(d), 1)}\\, E$, so the embeddings start at a size comparable to later layer outputs." if F["gemma"] and d else None),
         f"- Output: $E \\in \\mathbb{{R}}^{{B \\times T \\times d_{{\\text{{model}}}}}}$, shape {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'}: one vector per token.")
    out[:] = [x for x in out if x is not None]
    para(f"Toy example with $d_{{\\text{{model}}}} = 4$: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\\ -0.3,\\ 0.8,\\ 0.05]$ and row $x_2$ (`␣sat`) is"
         f" $[0.0,\\ 0.5,\\ 0.1,\\ -0.2]$, those two rows are the vectors for *cat* and *sat*. Their dot product,"
         f" $0.1 \\cdot 0 + (-0.3)(0.5) + 0.8 \\cdot 0.1 + 0.05(-0.2) = {f(0 - 0.15 + 0.08 - 0.01, 2)}$, is close to zero: in this toy space the two words are unrelated.")
    code = ["```python", f"tok_emb = nn.Embedding({V if exact else 'V'}, {d if d else 'd_model'})   # W_E: |V| x d_model" + ("" if exact else f", V ≈ {Vs}" if Vs else ""),
            f"h = tok_emb(x)                          # (B, T, d_model) = (1, 6, {d if d else 'd_model'})"]
    if F["gemma"]:
        code.append("h = h * d_model ** 0.5                  # Gemma's embedding scale")
    if sv(F, "embed_norm", True):
        code.append("h = embed_norm(h)                       # extra norm right after the embedding")
    para(*code, "```")
    if F["ngram"]:
        para("A second lookup adds hashed n-gram embeddings: the ids of the last few tokens (for *mat*, the pair `␣the ␣mat`) are hashed"
             " into rows of extra tables, and those rows are added to the token's vector, giving the model cheap access to short phrases.")

    # ------------------------------------------------------------ 3. positions
    para("#### Step 3. Position information")
    para("Attention compares every token with every other token and, on its own, has no idea of order: *The cat sat on the mat*"
         " and *The mat sat on the cat* would contain the same set of vectors. Position has to be injected somewhere.")
    if F["learned_abs"]:
        ctx = sv(F, "ctx") or "1,024"
        tmax = int(str(ctx).replace(",", "")) if str(ctx).replace(",", "").isdigit() else None
        para("**Algorithm 2 · Learned absolute position embedding**",
             f"- Parameter: a second table $W_P \\in \\mathbb{{R}}^{{T_{{\\max}} \\times d_{{\\text{{model}}}}}}$ with one row per position, $T_{{\\max}} = {ctx}$"
             + (f": ${n(tmax)} \\times {D}$ = {big(tmax * d)} numbers." if tmax and d else "."),
             "- Positions: $\\mathrm{pos} = [0, 1, \\dots, T-1] = [0, 1, 2, 3, 4, 5]$.",
             "- Lookup: $P_{t,:} = W_P[t, :]$, shape $(T, d_{\\text{model}})$, shared by every sentence in the batch.",
             f"- Combine: $h^{{(0)}} = \\mathrm{{Dropout}}(E + P)$, shape {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'}. This is the input to the first decoder block.")
        para("Toy example: $W_E[x_1] = [0.1,\\ -0.3,\\ 0.8,\\ 0.05]$ plus $W_P[1] = [0.02,\\ 0.1,\\ -0.05,\\ 0.0]$ gives $[0.12,\\ -0.2,\\ 0.75,\\ 0.05]$."
             " *cat* at position 4 would get a different vector. A position beyond $T_{\\max}$ has no row, which is what fixes the context length.")
        para("```python", f"pos_emb = nn.Embedding({tmax or 'T_max'}, {d if d else 'd_model'})      # W_P",
             "pos = torch.arange(T)                              # [0, 1, 2, 3, 4, 5]",
             f"h = drop(tok_emb(x) + pos_emb(pos))                # (1, 6, {d if d else 'd_model'}), dropout p = {p_drop}", "```")
    elif not F["softmax_attn"]:
        para(f"{name} has no attention layers, so it needs no position signal: its recurrent layers read the tokens strictly in order"
             " and update a running state, so *cat* is processed after *The* and before *sat*. The order is built into the computation.")
    elif F["relbias"]:
        para("**Learned relative position bias.** No vector is added. Each head instead adds a learned bias $b_i(t - s)$ to the"
             " attention score between query position $t$ and key position $s$, with distances grouped into buckets."
             " The score from *mat* ($t = 5$) to *cat* ($s = 1$) gets the bias for distance 4, wherever in the text the pair occurs.")
    elif F["rope"] or F["partial_rope"]:
        pairs = dh // 2 if dh else None
        para("**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer,"
             " each query and key vector is rotated by an angle that grows with its position.",
             f"- Input: a query or key tensor of shape $(B, n_h, T, d_h)$" + (f" = {shape(1, nh, T, dh)}" if nh and dh else "") + ".",
             f"- Split each head vector into {('$' + str(pairs) + '$') if pairs else '$d_h/2$'} pairs of numbers $(x_{{2j}}, x_{{2j+1}})$.",
             "- Pair $j$ has frequency $\\theta_j = b^{-2j/d_h}$, where $b$ is the RoPE base (10,000 in the original paper; long-context models use larger bases).",
             "- Rotate pair $j$ of the token at position $t$ by the angle $t\\,\\theta_j$:")
        para("$$", "\\begin{pmatrix} x'_{2j} \\\\ x'_{2j+1} \\end{pmatrix} = \\begin{pmatrix} \\cos t\\theta_j & -\\sin t\\theta_j \\\\ \\sin t\\theta_j & \\cos t\\theta_j \\end{pmatrix} \\begin{pmatrix} x_{2j} \\\\ x_{2j+1} \\end{pmatrix}", "$$")
        if dh:
            mid, last = dh // 4, dh // 2 - 1
            th = [1.0, 10000 ** (-2 * mid / dh), 10000 ** (-2 * last / dh)]
            para(f"Rotation angles (in radians) for our six tokens with $d_h = {dh}$ and $b = 10{{,}}000$, for the fastest, a middle and the slowest pair:")
            hdr = "| Token | $t$ | pair $j = 0$ ($\\theta = 1$) | pair $j = " + str(mid) + "$ ($\\theta = " + f(th[1], 4) + "$) | pair $j = " + str(last) + "$ ($\\theta = " + f"{th[2]:.1e}".replace("e-0", "\\times 10^{-").replace("e-", "\\times 10^{-") + "}" + "$) |"
            lines = [hdr, "|---|---|---|---|---|"]
            for t_, w in enumerate(["The", "cat", "sat", "on", "the", "mat"]):
                sci = "0" if t_ == 0 else "$" + f"{t_ * th[2]:.1e}".replace("e-0", " \\times 10^{-").replace("e-", " \\times 10^{-") + "}$"
                lines.append(f"| *{w}* | {t_} | {f(t_ * th[0], 3)} | {f(t_ * th[1], 4)} | {sci} |")
            para(*lines)
        para("Why this encodes *relative* position: the query of *mat* is rotated by $5\\theta_j$ and the key of *cat* by $1\\theta_j$."
             " Rotations compose, so their dot product only sees the difference, $(5 - 1)\\theta_j = 4\\theta_j$. Fast pairs (small $j$)"
             " distinguish neighbouring tokens; slow pairs change so little that they track distances of thousands of tokens."
             " Toy check: the pair $(1, 0)$ rotated by 2 radians (pair 0 of *sat*) becomes $(\\cos 2, \\sin 2) = (-0.416,\\ 0.909)$; its length stays 1.")
        para("```python", f"inv_freq = base ** (-torch.arange(0, {dh or 'd_h'}, 2) / {dh or 'd_h'})   # theta_j, shape ({pairs or 'd_h/2'},)",
             f"angles = torch.arange(T)[:, None] * inv_freq[None, :]     # (T, d_h/2) = (6, {pairs or 'd_h/2'})",
             "cos, sin = angles.cos(), angles.sin()",
             "def rope(x):                                  # x: (B, n_h, T, d_h)",
             "    x1, x2 = x[..., 0::2], x[..., 1::2]       # the two halves of every pair",
             "    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)", "```")
        para("(Libraries differ in how they form the pairs, interleaved as here or first half with second half; the two are equivalent up to a fixed permutation of the weights.)")
        if F["partial_rope"]:
            para(f"{name} rotates only part of each head (partial RoPE); the other dimensions carry no position and compare pure content.")
        if F["mla"]:
            para("With MLA, keys are stored as a compressed latent, so RoPE is applied to a separate narrow slice of each query and key (the decoupled RoPE part) and the latent itself stays position-free.")
        if F["nope"]:
            para("Some layers skip RoPE entirely (NoPE layers, see the diagram notes); they rely on the causal mask alone to know what came before.")
    else:
        para("**No explicit positions (NoPE).** Nothing is added or rotated. The causal mask (Step 5) still breaks the symmetry:"
             " *cat* can only see *The* and itself while *mat* sees all six tokens, and the network learns to infer position from that.")
    if F["softmax_attn"] and linear:
        para(f"The recurrent layers ({' / '.join(linear)}) need no position signal at all: they process tokens strictly in order, so order is built into their state.")

    # ------------------------------------------------------------ 4. normalize
    x = [2.0, -1.0, 0.0, 3.0]
    rms = math.sqrt(sum(v * v for v in x) / 4)
    mu = sum(x) / 4
    sd = math.sqrt(sum((v - mu) ** 2 for v in x) / 4)
    kind = "GatedNorm" if F["norm_name"] == "GatedNorm" else norm
    if sv(F, "ngpt", True):
        place, count = "nGPT keeps every hidden vector on the unit sphere: instead of learned norms before sublayers, vectors are divided by their length after each update.", None
    elif F["norm_name"] == "GeoNorm":
        place, count = "The norm sits after each residual addition (post-norm).", 2 * L if L else None
    elif F["postnorm"]:
        place, count = "The norm is applied to each sublayer's output before it is added back to the residual stream (post-norm placement).", 2 * L + 1 if L else None
    elif F["sandwich"]:
        place, count = "Each sublayer is wrapped on both sides: one norm on its input and one on its output before the residual add (sandwich norm).", 4 * L + 1 if L else None
    elif F["parallel"]:
        place, count = "Each block has one norm whose output feeds attention and the feed-forward network in parallel.", L + 1 if L else None
    else:
        place, count = "Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place.", 2 * L + 1 if L else None
    para("#### Step 4. Normalization")
    para("Sums of many vectors drift in size from layer to layer. A norm layer rescales each token vector to a standard size before"
         " a sublayer reads it, which keeps activations and gradients in a range where training is stable.")
    para(f"**{name} uses {kind}.** {place}"
         + (f" Counting the final norm before the output layer, that is {count} norm layers, each with its own ${D}$ learned gains $\\gamma$"
            f" ({big(count * d)} parameters in total)." if count and d else ""))
    if norm == "RMSNorm":
        para("**Algorithm 3 · RMSNorm** (applied to each token vector $x \\in \\mathbb{R}^{d_{\\text{model}}}$ separately)",
             "1. Mean of squares: $\\overline{x^2} = \\frac{1}{d_{\\text{model}}} \\sum_i x_i^2$.",
             "2. Root mean square: $\\mathrm{rms}(x) = \\sqrt{\\overline{x^2} + \\varepsilon}$, where $\\varepsilon$ (about $10^{-6}$) prevents division by zero.",
             "3. Rescale and apply the learned per-channel gain $\\gamma$: $y = \\gamma \\odot x / \\mathrm{rms}(x)$. There is no mean subtraction and no bias.")
        para(f"Worked example, $x = [2,\\ -1,\\ 0,\\ 3]$: $\\overline{{x^2}} = (4 + 1 + 0 + 9)/4 = 3.5$, $\\mathrm{{rms}} = \\sqrt{{3.5}} = {f(rms)}$,"
             f" so $y = {vec([v / rms for v in x])}$ (with $\\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.")
        para("```python", "class RMSNorm(nn.Module):",
             f"    def __init__(self, d={d if d else 'd_model'}, eps=1e-6):",
             "        super().__init__()", "        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma",
             "    def forward(self, x):                  # x: (B, T, d_model)",
             "        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)", "```")
    else:
        para("**Algorithm 3 · LayerNorm** (applied to each token vector $x \\in \\mathbb{R}^{d_{\\text{model}}}$ separately)",
             "1. Mean: $\\mu = \\frac{1}{d_{\\text{model}}} \\sum_i x_i$.",
             "2. Variance: $\\sigma^2 = \\frac{1}{d_{\\text{model}}} \\sum_i (x_i - \\mu)^2$.",
             "3. Standardize: $\\hat x = (x - \\mu) / \\sqrt{\\sigma^2 + \\varepsilon}$, where $\\varepsilon$ (about $10^{-5}$) prevents division by zero.",
             "4. Learned gain and bias per channel: $y = \\gamma \\odot \\hat x + \\beta$.")
        para(f"Worked example, $x = [2,\\ -1,\\ 0,\\ 3]$: $\\mu = 1$; centred $[1,\\ -2,\\ -1,\\ 2]$; $\\sigma^2 = (1 + 4 + 1 + 4)/4 = 2.5$; $\\sigma = {f(sd)}$;"
             f" so $\\hat x = {vec([(v - mu) / sd for v in x])}$ (mean 0, variance 1), then $y = \\gamma \\odot \\hat x + \\beta$ with $\\gamma = 1$, $\\beta = 0$ at initialization.")
        para("```python", f"ln = nn.LayerNorm({d if d else 'd_model'}, eps=1e-5)   # gamma and beta, {2 * d if d else '2 * d_model'} parameters",
             "y = ln(x)                               # (B, T, d_model) -> (B, T, d_model)", "```")
    if kind == "GatedNorm":
        para("GatedNorm then multiplies the result by a learned sigmoid gate, so the layer can turn down channels it does not need.")
    if F["qknorm"]:
        para("QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector"
             + (f" ({dh} numbers each)" if dh else "") + " before the dot product. It caps how large attention scores can get and keeps training stable.")

    # ------------------------------------------------------------ 5. mixing
    para("#### Step 5. Mixing information across tokens")
    if F["softmax_attn"] and not F["mla"] and nh and dh:
        kvh = nkv or nh
        g = nh // kvh if kvh else 1
        pq, pk, po = d * nh * dh if d else None, d * kvh * dh if d else None, nh * dh * d if d else None
        para("This is the only step where tokens exchange information. Each token asks a question (query), advertises what it"
             " contains (key) and offers content (value); a token's output is a weighted average of the values of the tokens whose keys match its query.")
        para(f"**Algorithm 4 · Causal {'grouped-query ' if 1 < kvh < nh else 'multi-query ' if kvh == 1 and nh > 1 else 'multi-head '}self-attention in {name}** (input: normalized $\\bar h$ of shape {shape(1, T, d)})",
             f"1. **Project.** $Q = \\bar h W_Q$, $K = \\bar h W_K$, $V = \\bar h W_V$ with $W_Q \\in \\mathbb{{R}}^{{{n(d)} \\times {n(nh * dh)}}}$ and"
             f" $W_K, W_V \\in \\mathbb{{R}}^{{{n(d)} \\times {n(kvh * dh)}}}$. Shapes: $Q$ {shape(1, T, nh * dh)}, $K$ and $V$ {shape(1, T, kvh * dh)}.",
             f"2. **Split into heads.** Reshape and transpose: $Q$ {shape(1, nh, T, dh)}, $K$ and $V$ {shape(1, kvh, T, dh)} (batch, heads, tokens, head width).",
             (f"3. **Position.** Apply RoPE (Step 3) to $Q$ and $K$" + (" after QK-Norm" if F["qknorm"] else "") + "; $V$ is not rotated.") if (F["rope"] or F["partial_rope"]) else
             ("3. **Normalize.** Apply QK-Norm to every query and key head." if F["qknorm"] else "3. **Position.** No rotation here; the position signal is already in $\\bar h$ or comes from the mask."),
             (f"4. **Share key/value heads.** Each of the {kvh} KV heads serves {g} query heads, so $K$ and $V$ are repeated to {shape(1, nh, T, dh)}. Only the {kvh} distinct heads are stored in the KV cache." if g > 1 else
              "4. **Heads.** Every query head has its own key and value head."),
             f"5. **Scores.** $S = QK^{{\\top}} / \\sqrt{{d_h}}$ with $\\sqrt{{{dh}}} = {f(math.sqrt(dh), 2)}$: shape {shape(1, nh, T, T)}, one $6 \\times 6$ table per head."
             " Dividing by $\\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.",
             "6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \\le t$ and $-\\infty$ if $s > t$, so no token can see the future (table below).",
             "7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \\sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.",
             f"8. **Weighted sum.** $O = AV$: shape {shape(1, nh, T, dh)}. Each output is a convex combination of value vectors.",
             f"9. **Merge heads and project.** Concatenate the heads to {shape(1, T, nh * dh)} and multiply by $W_O \\in \\mathbb{{R}}^{{{n(nh * dh)} \\times {n(d)}}}$, giving {shape(1, T, d)}.",
             "10. **Residual add.** $h \\leftarrow h + \\mathrm{Attn}(\\bar h)$: the result is added to the stream, not substituted for it.")
        para(f"Weights per attention layer: $W_Q$ {big(pq)}, $W_K$ and $W_V$ {big(pk)} each, $W_O$ {big(po)}, so {big(pq + 2 * pk + po)} parameters"
             + (f", or {big((pq + 2 * pk + po) * L)} over all {L} layers if every layer uses this attention" if L and not linear else "") + ".")
        para("The causal mask $M$ for our sentence (rows are queries, columns are keys):")
        words = ["The", "cat", "sat", "on", "the", "mat"]
        para("| query ↓ / key → | " + " | ".join(f"*{w}*" for w in words) + " |", "|---" * 7 + "|",
             *[f"| *{w}* | " + " | ".join("0" if s_ <= t_ else "$-\\infty$" for s_ in range(6)) + " |" for t_, w in enumerate(words)])
        sc = [2.0, 1.0, 0.5, 0.0, 0.2, 1.5]
        w_ = softmax(sc)
        para(f"Worked example, one head, the row for *mat* (all six keys visible): scaled scores $[2.0,\\ 1.0,\\ 0.5,\\ 0.0,\\ 0.2,\\ 1.5]$."
             f" Exponentiating gives ${vec([math.exp(v) for v in sc], 2)}$, which sums to ${f(sum(math.exp(v) for v in sc), 2)}$; dividing gives the weights ${vec(w_, 2)}$."
             f" So *mat*'s output is ${f(w_[0], 2)}\\,v_{{\\text{{The}}}} + {f(w_[1], 2)}\\,v_{{\\text{{cat}}}} + \\dots + {f(w_[5], 2)}\\,v_{{\\text{{mat}}}}$."
             " The row for *cat* has only two visible keys, so its weights are spread over *The* and *cat* only.")
        if F["swa"]:
            wn = sv(F, "window")
            wt = n(wn) if isinstance(wn, int) else "w"
            para(f"**Sliding window.** In {name}'s local layers the mask also hides keys more than ${wt}$ positions back:"
                 f" $M_{{ts}} = -\\infty$ unless $t - {wt} < s \\le t$. Our 6 tokens all fit, so nothing changes here, but at position 10,000 a local layer sees only the last ${wt}$ tokens;"
                 " the global layers still see everything, and their outputs carry distant information forward.")
        if F["sink"]:
            para("**Attention sinks.** Each head has one extra learned logit that belongs to no token and joins the softmax denominator, so a head can send weight to it when no token is relevant (row weights then sum to less than 1 over the real tokens).")
        if F["gated_attn"]:
            para("**Output gate.** Before step 9 each head's output is multiplied element-wise by $\\sigma(\\bar h W_G)$, a sigmoid gate computed from the token, so a head can switch itself off for that token.")
        code = ["```python",
                f"q = (h_bar @ W_q).view(B, T, {nh}, {dh}).transpose(1, 2)    # (1, {nh}, 6, {dh})",
                f"k = (h_bar @ W_k).view(B, T, {kvh}, {dh}).transpose(1, 2)    # (1, {kvh}, 6, {dh})",
                f"v = (h_bar @ W_v).view(B, T, {kvh}, {dh}).transpose(1, 2)    # (1, {kvh}, 6, {dh})"]
        if F["qknorm"]:
            code.append("q, k = q_norm(q), k_norm(k)                              # QK-Norm per head")
        if F["rope"] or F["partial_rope"]:
            code.append("q, k = rope(q), rope(k)                                  # Step 3")
        if g > 1:
            code += [f"k = k.repeat_interleave({g}, dim=1)                        # (1, {nh}, 6, {dh})",
                     f"v = v.repeat_interleave({g}, dim=1)"]
        code += [f"scores = q @ k.transpose(-2, -1) / {dh} ** 0.5              # (1, {nh}, 6, 6)",
                 "future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)",
                 "scores = scores.masked_fill(future, float('-inf'))         # causal mask M"]
        if F["swa"]:
            code.append(f"# local layers also mask keys older than the window: s <= t - {sv(F, 'window') or 'w'}")
        code += [f"attn = drop(scores.softmax(dim=-1))                        # rows sum to 1; dropout p = {p_drop}",
                 f"o = (attn @ v).transpose(1, 2).reshape(B, T, {nh * dh})      # (1, 6, {nh * dh})",
                 f"h = h + drop(o @ W_o)                                     # (1, 6, {d})", "```"]
        para(*code)
        para("In practice the whole block is one fused kernel call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, which computes the same thing without materializing the $T \\times T$ table.")
    elif F["softmax_attn"]:
        para("Attention lets each token build its output as a weighted average of other tokens' value vectors, weighted by how well its query matches their keys.")
        if F["mla"]:
            para("**Algorithm 4 · Multi-head latent attention (MLA)**" + (f" with $n_h = {nh}$ heads" if nh else ""),
                 f"1. **Compress.** Each token's normalized vector, shape {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'}, is projected down to a small latent $c^{{KV}}_t$ of width $d_c${(" = " + n(sv(F, "mla_dc", True))) if sv(F, "mla_dc", True) else ""}. Only this latent (plus a narrow RoPE key of width $d_R$) is stored in the KV cache.",
                 "2. **Expand.** Per-head keys and values are recomputed from the latent with up-projections $W^{UK}_i$, $W^{UV}_i$; queries come from their own compressed latent.",
                 "3. **Position.** The narrow RoPE slices of queries and keys are rotated (Step 3) and concatenated to the content parts.",
                 "4. **Scores, mask, softmax, weighted sum** exactly as in standard attention: $A = \\mathrm{softmax}(QK^{\\top}/\\sqrt{d_h + d_R} + M)$, $O = AV$.",
                 f"5. **Merge and project** back to {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'} and add to the residual stream.")
        else:
            para("**Algorithm 4 · Causal self-attention**",
                 "1. Project the normalized tokens to queries, keys and values and split them into heads.",
                 "2. Score every query against every earlier key: $S = QK^{\\top}/\\sqrt{d_h}$, add the causal mask, softmax each row.",
                 "3. Average the value vectors with those weights, merge the heads, project back to $d_{\\text{model}}$ and add to the residual stream.")
        if F["sparse"]:
            para("**Sparse selection.** A small, cheap indexer first scores all earlier tokens for each query and keeps only the top-scoring ones; full attention then runs on that subset. With 6 tokens everything is kept; at 100k tokens this saves most of the work.")
        if F["csa"]:
            para("**Compressed KV.** Older tokens are pooled in blocks into single compressed keys and values, so a query attends to a few block summaries for the distant past and to full-detail tokens nearby.")
        sc = [2.0, 1.0, 0.5, 0.0, 0.2, 1.5]
        para(f"Worked example, one head, the row for *mat*: scores $[2.0,\\ 1.0,\\ 0.5,\\ 0.0,\\ 0.2,\\ 1.5]$ give softmax weights ${vec(softmax(sc), 2)}$; *cat*'s row has only *The* and *cat* visible.")
    if linear:
        para(("Its " if F["softmax_attn"] else f"{name}'s ") + " / ".join(linear) + " layers replace attention with a recurrent memory."
             " For each head they keep a state matrix $S_t$ of fixed size $d_k \\times d_v$ and, token by token:",
             "1. compute a key $k_t$, value $v_t$, query $q_t$ and gates from the token (shapes $(1, d_k)$, $(1, d_v)$, $(1, d_k)$);",
             "2. update the state: decay it with a gate $\\alpha_t \\in (0, 1)$, then write the new association, $S_t = \\alpha_t S_{t-1} + \\text{(write of } k_t, v_t)$;"
             + (" in the delta-rule variants the write first erases what was stored under $k_t$: $S_t = \\alpha_t S_{t-1}(I - \\beta_t k_t k_t^{\\top}) + \\beta_t k_t v_t^{\\top}$;" if (F["gdn"] or F["kda"] or F["deltaproduct"]) else ""),
             "3. read the output $o_t = S_t^{\\top} q_t$, gate it and project it back to $d_{\\text{model}}$.")
        para("For our sentence: *The* writes into an empty state, *cat* reads what *The* wrote and adds itself, and so on to *mat*."
             " The state has the same size after 6 tokens as after 100,000, so these layers need no growing KV cache and cost the same per token at any context length.")
        ab = F.get("ratio_ab") or (F.get("ratio") or "").split(" ")[0] or None
        if F["softmax_attn"] and ab:
            a_, b_ = ab.split(":")
            para(f"Layers alternate in a {a_}:{b_} ratio: {a_} recurrent layer{'s' if a_ != '1' else ''} for every {b_} attention layer{'s' if b_ != '1' else ''}.")

    # ------------------------------------------------------------ 6. FFN
    para("#### Step 6. Feed-forward network")
    para("After attention has mixed information across tokens, every token is transformed on its own by the same MLP:"
         " tokens do not interact here. The MLP holds most of the model's parameters and is where much of its factual knowledge is stored.")
    if F["relu2"]:
        act, ex = "ReLU²", "Toy values: $\\mathrm{ReLU}(2)^2 = 4$, $\\mathrm{ReLU}(-2)^2 = 0$: negative inputs switch a unit off completely."
        gated = False
    elif F["gelu"]:
        act, ex = "GELU", "Toy values: $\\mathrm{GELU}(\\chi) = \\chi\\,\\Phi(\\chi)$ with $\\Phi$ the standard normal CDF, so $\\mathrm{GELU}(2) \\approx 1.955$ and $\\mathrm{GELU}(-2) \\approx -0.045$: positive inputs pass almost unchanged, negative ones are squashed towards 0."
        gated = False
    else:
        act = "GeGLU" if F["geglu"] else "SwiGLU"
        s2 = 2 / (1 + math.exp(-2))
        ex = (("Toy values: $\\mathrm{GELU}(2) \\approx 1.955$; with gate input 2 and up value 0.5 the unit outputs $1.955 \\times 0.5 = 0.978$." if F["geglu"] else
               f"Toy values: $\\mathrm{{SiLU}}(\\chi) = \\chi\\,\\sigma(\\chi)$, so $\\mathrm{{SiLU}}(2) = 2 \\times {f(1 / (1 + math.exp(-2)))} = {f(s2)}$ and $\\mathrm{{SiLU}}(-2) = {f(-2 / (1 + math.exp(2)))}$."
               f" With gate input 2 and up value 0.5 a hidden unit outputs ${f(s2)} \\times 0.5 = {f(s2 / 2)}$; with gate input $-2$ it outputs almost nothing."))
        gated = True
    fw = ff
    expert_only = F["moe"] and not ff and sv(F, "dexp")
    if expert_only:
        fw = sv(F, "dexp")
        para(f"{name} has no dense FFN: every layer uses the mixture of experts below, and each expert is exactly this network with $d_{{ff}}$ = expert width = {n(fw)}.")
    elif F["moe"] and not ff:
        para(f"{name} has no dense FFN: every layer uses the mixture of experts below, and each expert is this network with its own (small) hidden width $d_{{ff}}$.")
    dd = d if d else "d_model"
    if gated:
        para(f"**Algorithm 5 · {act} feed-forward** (input $\\bar h$, shape {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'})",
             f"1. Gate projection: $g = \\bar h W_1$, shape {shape(1, T, fw) if fw else '$(1, 6, d_{ff})$'}.",
             f"2. Up projection: $u = \\bar h W_3$, same shape.",
             f"3. Gated activation: $a = \\mathrm{{{'GELU' if F['geglu'] else 'SiLU'}}}(g) \\odot u$, element by element.",
             f"4. Down projection: $y = a W_2$, back to {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'}.",
             "5. Residual add: $h \\leftarrow h + y$.")
        per = 3 * d * fw if d and fw else None
    else:
        para(f"**Algorithm 5 · {act} feed-forward** (input $\\bar h$, shape {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'})",
             f"1. Up projection: $u = \\bar h W_1 + b_1$, shape {shape(1, T, fw) if fw else '$(1, 6, d_{ff})$'}" + (" (4 × wider)" if d and fw and fw == 4 * d else "") + ".",
             f"2. Activation: $a = \\mathrm{{{'GELU' if act == 'GELU' else 'ReLU'}}}(u){'^2' if act == 'ReLU²' else ''}$.",
             f"3. Down projection: $y = a W_2 + b_2$, back to {shape(1, T, d) if d else '$(1, 6, d_{\\text{model}})$'}.",
             "4. Residual add: $h \\leftarrow h + y$.")
        per = 2 * d * fw if d and fw else None
    para(ex)
    if per:
        para(("Cost of one expert: " if expert_only else "Cost: ")
             + f"{'three' if gated else 'two'} matrices of ${n(d)} \\times {n(fw)}$ = {big(per)} parameters"
             + (" per expert" if expert_only else " per dense FFN layer")
             + f", and about $2 \\times$ that many multiply-adds per token ({big(2 * per)} FLOPs for each of our 6 tokens).")
    if gated:
        para("```python", f"W1 = nn.Linear({dd}, {fw or 'd_ff'}, bias=False)   # gate", f"W3 = nn.Linear({dd}, {fw or 'd_ff'}, bias=False)   # up",
             f"W2 = nn.Linear({fw or 'd_ff'}, {dd}, bias=False)   # down",
             f"y = W2({'F.gelu' if F['geglu'] else 'F.silu'}(W1(h_bar)) * W3(h_bar))       # (1, 6, {fw or 'd_ff'}) inside, (1, 6, {dd}) out",
             f"h = h + drop(y)                                    # dropout p = {p_drop}", "```")
    else:
        para("```python", f"up, down = nn.Linear({dd}, {fw or 'd_ff'}), nn.Linear({fw or 'd_ff'}, {dd})",
             f"y = down({'F.gelu' if act == 'GELU' else 'torch.relu'}(up(h_bar)){'**2' if act == 'ReLU²' else ''})      # (1, 6, {fw or 'd_ff'}) inside, (1, 6, {dd}) out",
             f"h = h + drop(y)                                    # dropout p = {p_drop}", "```")
    if F["moe"]:
        E, k, shd, de = sv(F, "E") or F.get("E"), sv(F, "k") or F.get("k"), sv(F, "shared"), sv(F, "dexp")
        nd = sv(F, "dense_first")
        r = [0.9, 0.2, 0.7, 0.1]
        para(f"**Algorithm 5b · Mixture of experts.** " + (f"In {name}, the first {nd} layer{'s use' if nd > 1 else ' uses'} the dense FFN above; the rest replace it with a mixture of experts. " if nd else f"In {name} the FFN is a mixture of experts. ")
             + (f"Each MoE layer holds {n(E) if E else '$E$'} experts" + (f" of width {n(de)}" if de else "") + ".").replace("{,}", ","),
             f"1. **Route.** A router $W_r \\in \\mathbb{{R}}^{{d_{{\\text{{model}}}} \\times E}}$ scores every expert for every token: shape {shape(1, T, E) if E else '$(1, 6, E)$'}.",
             f"2. **Select.** Keep the top {k if k else '$k$'} scores per token: an index tensor of shape {shape(1, T, k) if k else '$(1, 6, k)$'}. Different tokens pick different experts.",
             "3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).",
             f"4. **Compute.** Send each token only to its chosen experts, each a small {act} MLP, and sum their outputs with the weights"
             + (f"; add the output of the {shd} shared expert{'s' if shd > 1 else ''}, which every token uses" if shd else "") + ".",
             "5. **Residual add** as for a dense FFN.")
        para(f"Worked example with 4 experts and top-2: router scores $[0.9,\\ 0.2,\\ 0.7,\\ 0.1]$ for *cat* keep experts 1 and 3 with weights"
             f" $0.9/1.6 = {f(0.9 / 1.6, 4)}$ and $0.7/1.6 = {f(0.7 / 1.6, 4)}$, so the output is ${f(0.9 / 1.6, 4)}\\,\\mathrm{{FFN}}_1(\\bar h) + {f(0.7 / 1.6, 4)}\\,\\mathrm{{FFN}}_3(\\bar h)$."
             " *mat* might use two completely different experts.")
        if E and k and d and de:
            pe = 3 * d * de if gated else 2 * d * de
            act_e = k + (shd or 0)
            para(f"Cost in {name}: one expert has {big(pe)} parameters, so one MoE layer stores {big(E * pe)} in routed experts, but each token"
                 f" runs only {act_e} expert{'s' if act_e > 1 else ''} ({big(act_e * pe)}). That gap is why an MoE model can be very large yet cheap per token.")
        para("```python", f"logits = router(h_bar)                          # (1, 6, {E or 'E'})",
             f"weights, idx = logits.softmax(-1).topk({k or 'k'}, dim=-1)   # (1, 6, {k or 'k'}) each",
             "weights = weights / weights.sum(-1, keepdim=True)",
             "y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))"
             + ("\ny = y + shared_expert(h_bar)" if shd else ""), "h = h + y", "```")

    # ------------------------------------------------------------ 7. dropout
    para("#### Step 7. Dropout (training only)")
    para("**Algorithm 6 · Dropout with rate $p$.** During training, draw a random keep-mask $\\mu_i \\sim \\mathrm{Bernoulli}(1 - p)$ for every number,"
         " zero the dropped ones and divide the rest by $1 - p$: $y_i = \\mu_i x_i / (1 - p)$. The division keeps the expected value"
         " $\\mathbb{E}[y_i] = x_i$, so nothing has to change at inference, where dropout is switched off ($y = x$).")
    if gpt2:
        para(f"{name} uses $p = 0.1$ at the three places marked `drop(...)` in the snippets above: on the embedding sum (Step 3),"
             " on the attention weights (Step 5) and on each sublayer output just before the residual add (Steps 5 and 6).")
    else:
        para(f"The diagram shows no dropout, and large pretraining runs like {name}'s normally use $p = 0$: the model sees most of its"
             " training text only once, so overfitting, the problem dropout addresses, is not the bottleneck. The `drop(...)` calls in the"
             " snippets are therefore identities here; they mark where dropout would go (embedding sum, attention weights, sublayer outputs) if it were enabled, for example when fine-tuning on a small dataset.")
    dv = [0.5, 1.0, -0.2, 0.8]
    para(f"Worked example with $p = 0.25$: $x = {vec(dv)}$ and mask $\\mu = [1,\\ 0,\\ 1,\\ 1]$ give $y = {vec([v * k_ / 0.75 for v, k_ in zip(dv, [1, 0, 1, 1])])}$ (kept values × $1/0.75 = 1.333$).")

    # ------------------------------------------------------------ 8. block + model
    para("#### Step 8. Assembling the decoder block and the full model")
    if sv(F, "ngpt", True):
        blk = ["h = l2norm(h + alpha_a * (l2norm(attn(h)) - h))   # nGPT: move along the unit sphere",
               "h = l2norm(h + alpha_f * (l2norm(ffn(h)) - h))"]
    elif F["norm_name"] == "GeoNorm":
        blk = ["h = norm1(h + attn(h))      # post-norm", "h = norm2(h + ffn(h))"]
    elif F["postnorm"]:
        blk = ["h = h + norm1(attn(h))      # norm on the sublayer output", "h = h + norm2(ffn(h))"]
    elif F["sandwich"]:
        blk = ["h = h + post_norm1(attn(pre_norm1(h)))   # sandwich norm", "h = h + post_norm2(ffn(pre_norm2(h)))"]
    elif F["parallel"]:
        blk = ["h_bar = norm(h)", "h = h + attn(h_bar) + ffn(h_bar)   # parallel block"]
    else:
        blk = ["h = h + attn(norm1(h))      # pre-norm, Step 5", "h = h + ffn(norm2(h))       # Step 6"]
    mix = "the mixer of Step 5 (attention or recurrent)" if linear else "attention"
    para(f"One block applies Steps 4 to 6 twice: normalize, {mix}, add; normalize, feed-forward, add. {name} stacks "
         + (f"{L} blocks" if L else "$L$ blocks") + ", each with its own weights. The hidden state keeps shape "
         + (shape(1, T, d) if d else "$(1, 6, d_{\\text{model}})$") + " all the way through.")
    para("$$", "h^{(\\ell)} = h^{(\\ell-1)} + \\mathrm{Mix}\\big(\\mathrm{Norm}(h^{(\\ell-1)})\\big) \\;\\Rightarrow\\; h^{(\\ell)} \\leftarrow h^{(\\ell)} + \\mathrm{FFN}\\big(\\mathrm{Norm}(h^{(\\ell)})\\big), \\qquad \\ell = 1, \\dots, " + (str(L) if L else "L"), "$$")
    para("Here $h^{(\\ell)}$ is the residual stream after block $\\ell$ and $\\mathrm{Mix}$ is the token mixer."
         " Worked example of one residual add: $[1.0,\\ 2.0,\\ -0.5,\\ 0.3] + [0.1,\\ -0.3,\\ 0.2,\\ 0.0] = [1.1,\\ 1.7,\\ -0.3,\\ 0.3]$."
         " Each sublayer only nudges the stream, which keeps a direct path from the output back to the embeddings for gradients.")
    cfg = [f"vocab_size={V if exact else repr('≈' + str(Vs)) if Vs else '?'}", f"d_model={d if d else '?'}", f"n_layers={L if L else '?'}"]
    if F["softmax_attn"]:
        cfg += [f"n_heads={nh if nh else '?'}"]
        if F["mla"]:
            cfg += [f"kv_latent_dim={sv(F, 'mla_dc', True)}"] if sv(F, "mla_dc", True) else []
        else:
            cfg += [f"n_kv_heads={nkv if nkv else '?'}", f"head_dim={dh if dh else '?'}"]
    if ff:
        cfg.append(f"d_ff={ff}")
    if F["moe"]:
        cfg += [f"n_experts={sv(F, 'E') or F.get('E') or '?'}", f"top_k={sv(F, 'k') or F.get('k') or '?'}"]
    cfg += [f"dropout={p_drop}", f"tie_embeddings={tied}"]
    para("```python", "config = dict(", *[f"    {c}," for c in cfg], ")", "",
         "class DecoderBlock(nn.Module):", "    def forward(self, h):               # h: (B, T, d_model)",
         *["        " + b for b in blk], "        return h", "",
         "def model(x):                            # x: (B, T) token ids",
         "    h = embed(x)                         # Steps 2-3: (B, T, d_model)",
         "    for block in blocks:                 # " + (f"{L} blocks" if L else "L blocks"),
         "        h = block(h)",
         "    h = final_norm(h)" if F["norm_name"] != "GeoNorm" and not sv(F, "ngpt", True) else "    pass                                 # no separate final norm",
         "    return h @ W_U                       # Step 9: (B, T, |V|) logits", "```")

    # ------------------------------------------------------------ 9. output
    z = [3.1, 2.0, 1.2]
    p1, p7 = softmax(z), softmax(z, 0.7)
    para("#### Step 9. Unembedding: from hidden state to the next token")
    para("**Step 9.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix"
         f" $W_U \\in \\mathbb{{R}}^{{d_{{\\text{{model}}}} \\times \\lvert V\\rvert}}$: $z = \\mathrm{{Norm}}(h^{{(L)}})\\, W_U$, shape "
         + (shape(1, T, V) if exact and d else "$(1, 6, \\lvert V\\rvert)$") + "."
         " Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.")
    if tied:
        para(f"**Weight tying.** {name} reuses the embedding matrix: $W_U = W_E^{{\\top}}$. The same vector that *represents* a token on the way in *detects* it on the way out,"
             + (f" and the model saves {'' if exact else 'about '}{big(V * d)} parameters." if V and d else " and the model saves a full vocabulary-sized matrix."))
    else:
        para(f"**No weight tying.** {name} has a separate output matrix" + (f" with {'' if exact else 'about '}{big(V * d)} more parameters" if V and d else "") + ", so input and output token vectors can differ.")
    cap = sv(F, "softcap", True)
    if cap:
        para(f"**Soft-capping.** The logits are squashed: $z \\leftarrow c \\tanh(z / c)$ with $c = {cap}$. A raw logit of 50 becomes ${f(cap * math.tanh(50 / cap), 1)}$; no logit can exceed {cap}.")
    para("**Step 9.2 · Softmax with temperature.** $P(v) = e^{z_v/\\tau} / \\sum_u e^{z_u/\\tau}$. Temperature $\\tau < 1$ sharpens the distribution, $\\tau > 1$ flattens it,"
         " $\\tau \\to 0$ becomes greedy.")
    para(f"Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. At $\\tau = 1$:"
         f" $e^{{3.1}} = {f(math.exp(3.1), 2)}$, $e^{{2.0}} = {f(math.exp(2.0), 2)}$, $e^{{1.2}} = {f(math.exp(1.2), 2)}$, sum ${f(sum(math.exp(v) for v in z), 2)}$,"
         f" so $P = {vec(p1, 3)}$. At $\\tau = 0.7$: $P = {vec(p7, 3)}$, more peaked.")
    para("**Step 9.3 · Select a token.** Greedy decoding takes $\\arg\\max_v P(v)$ (here `.`); sampling draws $v \\sim P$, usually after keeping only the"
         " top-$k$ tokens or the smallest set whose probabilities add up to $p$ (top-$p$).")
    para("**Step 9.4 · Decode.** The chosen id is turned back into bytes by undoing the BPE merges (Step 1) and appended to the text."
         " The new token is appended to $x$ and the model runs again for the next one; keys and values of earlier tokens are cached, so each new step only processes one token.")
    para(f"**Training loss.** The target for position $t$ is the real token $x_{{t+1}}$. If the model gave `.` probability ${f(p1[0], 3)}$, that position's loss is"
         f" $-\\ln {f(p1[0], 3)} = {f(-math.log(round(p1[0], 3)), 3)}$. The loss is averaged over all positions and all training text, and backpropagation adjusts every weight above to lower it.")
    if F["mtp"]:
        para("**Multi-token prediction.** An extra head also predicts the token after next during training (a denser signal); at inference it drafts tokens that the main model verifies in one pass.")
    para("```python", f"logits = final_norm(h) @ W_U                # (1, 6, {V if exact else '|V|'})",
         *([f"logits = {cap} * torch.tanh(logits / {cap})      # soft-cap"] if cap else []),
         "probs = (logits[:, -1] / temperature).softmax(-1)   # next-token distribution after 'mat'",
         "next_id = torch.multinomial(probs, 1)        # or probs.argmax(-1) for greedy",
         "loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten())   # training", "```")

    # ------------------------------------------------------------ 10. model card
    tot, act = params_from_scale(facts.get("Scale"))
    D_tok = tokens_from_data(train.get("Pretraining data"))
    el = sv(F, "kv_elems")
    lines = []
    if tot:
        lines.append(f"- **Weights:** {big(tot)} parameters" + (f", {big(act)} active per token" if act and act != tot else "")
                     + f"; stored in bf16 (2 bytes each) that is about {gib(tot * 2)}.")
    if el:
        lines.append(f"- **KV cache:** {n(el).replace('{,}', ',')} numbers per token over all layers ({el * 2 / 1024:,.1f} KiB in bf16); our 6 tokens use {n(6 * el).replace('{,}', ',')} numbers,"
                     f" and a full context of 100,000 tokens would use {gib(el * 2 * 100000)}.")
    if act and D_tok:
        c = 6 * act * D_tok
        mant, ex = f"{c:.2e}".split("e")
        lines.append(f"- **Training compute:** with the rule of thumb $C \\approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward),"
                     f" $N = {big(act)}$ {'active ' if act != tot else ''}parameters and $D = {big(D_tok)}$ tokens give $C \\approx {mant} \\times 10^{{{int(ex)}}}$ FLOPs. This is an estimate, not a reported figure.")
    if lines:
        para("#### Step 10. Model card arithmetic", *lines)
    return out
