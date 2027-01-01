# Marin Mochi (535B-A23B)

**Open Athena** · Released 2026-11-17 · #130 of 152 (oldest → newest)

> Marin's base model combines latent MoE with gated grouped-query attention. Every fourth layer attends to the full context. The other layers use a 2,048-token window.

[![Marin Mochi (535B-A23B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/marin-mochi-535b-a23b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/marin-mochi-535b-a23b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 535.48B total, 22.76B active non-embedding (4.3% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 128,256 (~128k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-11-17 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with exclusive self-attention (XSA). Local layers apply RoPE to half of each head, and global layers use NoPE. |
| Layer mix | 36 sliding-window + 12 global GQA |
| KV cache / token (bf16) | 252 KiB · High |
| Key detail | Each token uses 8 of 384 routed SwiGLU experts at half width (3,072 dimensions) and 2 shared experts at full width (6,144). Kernel-4 short convolutions act on the keys, the attention output, and the MoE output. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 18.2T tokens The pretraining run extended context from 4k to 16k, then 65k and 262k tokens. The final checkpoint is step 393,491. ([Open Athena checkpoint release](https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/), [Marin Mochi model card](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B)) |
| Post-training methods | None (base model) All 57 released checkpoints are base models from the pretraining run. ([Open Athena checkpoint release](https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 6,144 |
| $L$ (decoder layers) | 48 |
| $n_h$ (query heads) | 48 |
| $n_{kv}$ (KV heads) | 12 |
| $d_h$ (head width) | 128 |
| $w$ (sliding window) | 2,048 tokens |
| Experts per MoE layer | 8 of 384 routed + 2 shared |
| $d_{\ell}$ (latent expert width) | 3,072 |
| $\lvert V\rvert$ (vocabulary) | 128k |
| Context | 262,144 |
| KV cache per token | 129,024 values over all layers (252 KiB in bf16) |

From the architecture diagram:

- 3:1 local/global GQA + XSA with a headwise gate: 36 local layers (12 KV heads, window 2,048, half RoPE) and 12 global layers (6 KV heads, NoPE); 48 query heads of 128 dims; scaleless QK-Norm; global query log scaling past 65k
- Every norm is 'RMSNorm + gate', including one after the embedding and the final one
- ShortConv (kernel 4) on K, on the attention output and on the MoE output
- All 48 blocks use Latent MoE: router picks top 8 of 384 with a QB bias, input down-projected 6,144 to 3,072, SwiGLU experts, weighted sum up-projected back; plus 2 full-width shared SwiGLU experts; ~23B of 535B active

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>128k × 6,144"]
  subgraph BLK["Decoder block × 48"]
    direction TB
    N1["GatedNorm 1"]
    M1a["Gated short conv"]
    N1 -- "most layers" --> M1a
    M1b["Gated grouped-query attention<br/>48 query heads / 12 KV heads<br/>QK-Norm, partial RoPE / NoPE"]
    N1 -- "some layers" --> M1b
    C1["Short conv (kernel 4)"]
    M1a --> C1
    M1b --> C1
    A1(("⊕"))
    C1 --> A1
    N2["GatedNorm 2"]
    F1["LatentMoE (SwiGLU experts)<br/>8 of 384 routed + 2 shared<br/>latent width 3,072"]
    N2 --> F1
    C2["Short conv (kernel 4)"]
    F1 --> C2
    A2(("⊕"))
    C2 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final GatedNorm"]
  FN --> OUT["Linear output layer<br/>→ 128k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Marin Mochi (535B-A23B)

This walkthrough follows *The cat sat on the mat* through Marin Mochi (535B-A23B) from raw text to a next-token probability, one operation at a time. Each step gives the algorithm, the tensor shape after every operation (with this model's real sizes), a short PyTorch snippet that does the same thing, and a small worked example. The toy vectors are made up and kept to 4 numbers so you can check them by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Marin Mochi (535B-A23B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 6,144 |
| $L$ | number of decoder layers | 48 |
| $\lvert V\rvert$ | vocabulary size | ≈ 128k |
| $n_h$ | query heads per attention layer | 48 |
| $n_{kv}$ | key/value heads per attention layer | 12 |
| $d_h$ | width of one attention head | 128 |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 384, 8 |

#### Step 1. Tokenize the text (byte-pair encoding)

A network can only multiply numbers, so the text first becomes a list of integers. Two extremes don't work well: one id per *word* needs millions of ids and still fails on new words, while one id per *byte* needs only 256 ids but makes every sentence 3 to 4 times longer, and attention cost grows with the square of the length. Subword tokenizers sit in between: common words are one token, rare words are split into a few pieces, and any string can still be written, because single bytes remain in the vocabulary.

**Tokenizer of Marin Mochi (535B-A23B):** a subword tokenizer with about 128k entries; the diagram does not name the scheme, but nearly all current LLMs use byte-level BPE, described below.

**Training the merges (done once, before the model is trained).** Byte-level BPE learns its vocabulary from a large text sample:

1. Pre-split the text with a regular expression into chunks $c_1, c_2, \dots$ (words with their leading space, numbers, punctuation), so merges never cross a word boundary.
2. Write each chunk as UTF-8 bytes $b = (b_1, \dots, b_l)$ with $b_i \in \{0, \dots, 255\}$. The starting vocabulary is the 256 bytes, $V_0 = \{0, \dots, 255\}$.
3. For $k = 1, 2, \dots, N$: count every adjacent pair of ids in the whole sample, take the most frequent pair $(p_k, q_k) = \arg\max_{(p,q)} \mathrm{freq}(p, q)$, give it a new id $r_k = 255 + k$, add it to the vocabulary ($V_k = V_{k-1} \cup \{r_k\}$) and replace every occurrence of the pair by $r_k$.
4. Stop after $N$ merges. With this vocabulary, $N$ is about 127{,}744 minus the special tokens. The ordered merge list $\mathcal{M} = ((p_1, q_1) \to r_1, \dots)$ *is* the tokenizer.

**Encoding our sentence.** The 22 characters of *The cat sat on the mat* are 22 bytes (all ASCII): `T`=84, `h`=104, `e`=101, `␣`=32, `c`=99, `a`=97, `t`=116, `s`=115, `o`=111, `n`=110, `m`=109. After pre-splitting into `The`, `␣cat`, `␣sat`, `␣on`, `␣the`, `␣mat`, the merges are applied to each chunk in the order they were learned. With a toy merge list $(99, 97) \to 256$, $(256, 116) \to 257$, $(32, 257) \to 258$, the chunk `␣cat` goes:

| Step | Merge applied | Sequence |
|---|---|---|
| start | | $[32,\ 99,\ 97,\ 116]$ (`␣` `c` `a` `t`) |
| 1 | $(99, 97) \to 256$ | $[32,\ 256,\ 116]$ (`␣` `ca` `t`) |
| 2 | $(256, 116) \to 257$ | $[32,\ 257]$ (`␣` `cat`) |
| 3 | $(32, 257) \to 258$ | $[258]$ (`␣cat`) |

The real tokenizer learned these merges at other positions in its list, so the real id of `␣cat` is a different number, but the procedure is exactly this. Every word in our sentence is common, so each chunk collapses to a single token: 22 bytes become $T = 6$ tokens, about 3.7 bytes per token, which is typical for English.

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

`The` and `␣the` are different tokens (capital letter, leading space). A rare word such as *tokenization* would end as two or three pieces, for example `token` + `ization`. Many models also prepend a beginning-of-sequence token, which would make $T = 7$; we keep $T = 6$.

**Decoding** runs the merges backwards: each id $r_k$ expands into its pair $(p_k, q_k)$, recursively, until only bytes remain; the bytes are then read as UTF-8. So $258 \to (32, 257) \to (32, 256, 116) \to (32, 99, 97, 116) \to$ `␣cat`. Encoding and then decoding always gives back the original text.

| Scheme | How it works | Used by |
|---|---|---|
| Byte-level BPE | Start from the 256 bytes, repeatedly merge the most frequent adjacent pair | GPT-2/3/4, Llama 3, Qwen, DeepSeek, most current LLMs |
| WordPiece | Like BPE, but merges the pair that most increases the likelihood of the training text | BERT |
| Unigram LM | Start from a large piece set and prune the pieces whose removal hurts likelihood least | T5, ALBERT (via SentencePiece) |
| SentencePiece | A library that runs BPE or Unigram directly on raw text, writing spaces as `▁` | Gemma, Llama 1/2, T5 |

In code, tokenization is one call, and the result is a $(B, T)$ tensor of integers:

```python
ids = tokenizer.encode("The cat sat on the mat")   # 6 integers, each in [0, |V|)
x = torch.tensor([ids])                          # shape (B, T) = (1, 6)
```

#### Step 2. Token embedding

Each id is replaced by a learned vector of $d_{\text{model}}$ numbers. The vectors are trained so that geometry carries meaning: tokens used in similar ways point in similar directions, so their dot product is large. Nothing is computed at this step beyond a table lookup.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 128k × $6{,}144$ = about 786.43M numbers (1.5 GiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 6{,}144)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$ and row $x_2$ (`␣sat`) is $[0.0,\ 0.5,\ 0.1,\ -0.2]$, those two rows are the vectors for *cat* and *sat*. Their dot product, $0.1 \cdot 0 + (-0.3)(0.5) + 0.8 \cdot 0.1 + 0.05(-0.2) = -0.08$, is close to zero: in this toy space the two words are unrelated.

```python
tok_emb = nn.Embedding(V, 6144)   # W_E: |V| x d_model, V ≈ 128k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 6144)
```

#### Step 3. Position information

Attention compares every token with every other token and, on its own, has no idea of order: *The cat sat on the mat* and *The mat sat on the cat* would contain the same set of vectors. Position has to be injected somewhere.

**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer, each query and key vector is rotated by an angle that grows with its position.
- Input: a query or key tensor of shape $(B, n_h, T, d_h)$ = $(1,\ 48,\ 6,\ 128)$.
- Split each head vector into $64$ pairs of numbers $(x_{2j}, x_{2j+1})$.
- Pair $j$ has frequency $\theta_j = b^{-2j/d_h}$, where $b$ is the RoPE base (10,000 in the original paper; long-context models use larger bases).
- Rotate pair $j$ of the token at position $t$ by the angle $t\,\theta_j$:

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos t\theta_j & -\sin t\theta_j \\ \sin t\theta_j & \cos t\theta_j \end{pmatrix} \begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix}
$$

Rotation angles (in radians) for our six tokens with $d_h = 128$ and $b = 10{,}000$, for the fastest, a middle and the slowest pair:

| Token | $t$ | pair $j = 0$ ($\theta = 1$) | pair $j = 32$ ($\theta = 0.01$) | pair $j = 63$ ($\theta = 1.2\times 10^{-4}$) |
|---|---|---|---|---|
| *The* | 0 | 0 | 0 | 0 |
| *cat* | 1 | 1 | 0.01 | $1.2 \times 10^{-4}$ |
| *sat* | 2 | 2 | 0.02 | $2.3 \times 10^{-4}$ |
| *on* | 3 | 3 | 0.03 | $3.5 \times 10^{-4}$ |
| *the* | 4 | 4 | 0.04 | $4.6 \times 10^{-4}$ |
| *mat* | 5 | 5 | 0.05 | $5.8 \times 10^{-4}$ |

Why this encodes *relative* position: the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$. Rotations compose, so their dot product only sees the difference, $(5 - 1)\theta_j = 4\theta_j$. Fast pairs (small $j$) distinguish neighbouring tokens; slow pairs change so little that they track distances of thousands of tokens. Toy check: the pair $(1, 0)$ rotated by 2 radians (pair 0 of *sat*) becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$; its length stays 1.

```python
inv_freq = base ** (-torch.arange(0, 128, 2) / 128)   # theta_j, shape (64,)
angles = torch.arange(T)[:, None] * inv_freq[None, :]     # (T, d_h/2) = (6, 64)
cos, sin = angles.cos(), angles.sin()
def rope(x):                                  # x: (B, n_h, T, d_h)
    x1, x2 = x[..., 0::2], x[..., 1::2]       # the two halves of every pair
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
```

(Libraries differ in how they form the pairs, interleaved as here or first half with second half; the two are equivalent up to a fixed permutation of the weights.)

Marin Mochi (535B-A23B) rotates only part of each head (partial RoPE); the other dimensions carry no position and compare pure content.

Some layers skip RoPE entirely (NoPE layers, see the diagram notes); they rely on the causal mask alone to know what came before.

#### Step 4. Normalization

Sums of many vectors drift in size from layer to layer. A norm layer rescales each token vector to a standard size before a sublayer reads it, which keeps activations and gradients in a range where training is stable.

**Marin Mochi (535B-A23B) uses GatedNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 97 norm layers, each with its own $6{,}144$ learned gains $\gamma$ (595.97k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=6144, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

GatedNorm then multiplies the result by a learned sigmoid gate, so the layer can turn down channels it does not need.

QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector (128 numbers each) before the dot product. It caps how large attention scores can get and keeps training stable.

#### Step 5. Mixing information across tokens

This is the only step where tokens exchange information. Each token asks a question (query), advertises what it contains (key) and offers content (value); a token's output is a weighted average of the values of the tokens whose keys match its query.

**Algorithm 4 · Causal grouped-query self-attention in Marin Mochi (535B-A23B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 6{,}144)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{6{,}144 \times 6{,}144}$ and $W_K, W_V \in \mathbb{R}^{6{,}144 \times 1{,}536}$. Shapes: $Q$ $(1,\ 6,\ 6{,}144)$, $K$ and $V$ $(1,\ 6,\ 1{,}536)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 48,\ 6,\ 128)$, $K$ and $V$ $(1,\ 12,\ 6,\ 128)$ (batch, heads, tokens, head width).
3. **Position.** Apply RoPE (Step 3) to $Q$ and $K$ after QK-Norm; $V$ is not rotated.
4. **Share key/value heads.** Each of the 12 KV heads serves 4 query heads, so $K$ and $V$ are repeated to $(1,\ 48,\ 6,\ 128)$. Only the 12 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{128} = 11.31$: shape $(1,\ 48,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 48,\ 6,\ 128)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 6{,}144)$ and multiply by $W_O \in \mathbb{R}^{6{,}144 \times 6{,}144}$, giving $(1,\ 6,\ 6{,}144)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 37.75M, $W_K$ and $W_V$ 9.44M each, $W_O$ 37.75M, so 94.37M parameters, or 4.53B over all 48 layers if every layer uses this attention.

The causal mask $M$ for our sentence (rows are queries, columns are keys):

| query ↓ / key → | *The* | *cat* | *sat* | *on* | *the* | *mat* |
|---|---|---|---|---|---|---|
| *The* | 0 | $-\infty$ | $-\infty$ | $-\infty$ | $-\infty$ | $-\infty$ |
| *cat* | 0 | 0 | $-\infty$ | $-\infty$ | $-\infty$ | $-\infty$ |
| *sat* | 0 | 0 | 0 | $-\infty$ | $-\infty$ | $-\infty$ |
| *on* | 0 | 0 | 0 | 0 | $-\infty$ | $-\infty$ |
| *the* | 0 | 0 | 0 | 0 | 0 | $-\infty$ |
| *mat* | 0 | 0 | 0 | 0 | 0 | 0 |

Worked example, one head, the row for *mat* (all six keys visible): scaled scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$. Exponentiating gives $[7.39,\ 2.72,\ 1.65,\ 1,\ 1.22,\ 4.48]$, which sums to $18.46$; dividing gives the weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$. So *mat*'s output is $0.4\,v_{\text{The}} + 0.15\,v_{\text{cat}} + \dots + 0.24\,v_{\text{mat}}$. The row for *cat* has only two visible keys, so its weights are spread over *The* and *cat* only.

**Sliding window.** In Marin Mochi (535B-A23B)'s local layers the mask also hides keys more than $2{,}048$ positions back: $M_{ts} = -\infty$ unless $t - 2{,}048 < s \le t$. Our 6 tokens all fit, so nothing changes here, but at position 10,000 a local layer sees only the last $2{,}048$ tokens; the global layers still see everything, and their outputs carry distant information forward.

**Output gate.** Before step 9 each head's output is multiplied element-wise by $\sigma(\bar h W_G)$, a sigmoid gate computed from the token, so a head can switch itself off for that token.

```python
q = (h_bar @ W_q).view(B, T, 48, 128).transpose(1, 2)    # (1, 48, 6, 128)
k = (h_bar @ W_k).view(B, T, 12, 128).transpose(1, 2)    # (1, 12, 6, 128)
v = (h_bar @ W_v).view(B, T, 12, 128).transpose(1, 2)    # (1, 12, 6, 128)
q, k = q_norm(q), k_norm(k)                              # QK-Norm per head
q, k = rope(q), rope(k)                                  # Step 3
k = k.repeat_interleave(4, dim=1)                        # (1, 48, 6, 128)
v = v.repeat_interleave(4, dim=1)
scores = q @ k.transpose(-2, -1) / 128 ** 0.5              # (1, 48, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
# local layers also mask keys older than the window: s <= t - 2048
attn = drop(scores.softmax(dim=-1))                        # rows sum to 1; dropout p = 0.0
o = (attn @ v).transpose(1, 2).reshape(B, T, 6144)      # (1, 6, 6144)
h = h + drop(o @ W_o)                                     # (1, 6, 6144)
```

In practice the whole block is one fused kernel call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, which computes the same thing without materializing the $T \times T$ table.

#### Step 6. Feed-forward network

After attention has mixed information across tokens, every token is transformed on its own by the same MLP: tokens do not interact here. The MLP holds most of the model's parameters and is where much of its factual knowledge is stored.

Marin Mochi (535B-A23B) has no dense FFN: every layer uses the mixture of experts below, and each expert is this network with its own (small) hidden width $d_{ff}$.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 6{,}144)$)
1. Gate projection: $g = \bar h W_1$, shape $(1, 6, d_{ff})$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 6{,}144)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

```python
W1 = nn.Linear(6144, d_ff, bias=False)   # gate
W3 = nn.Linear(6144, d_ff, bias=False)   # up
W2 = nn.Linear(d_ff, 6144, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, d_ff) inside, (1, 6, 6144) out
h = h + drop(y)                                    # dropout p = 0.0
```

**Algorithm 5b · Mixture of experts.** In Marin Mochi (535B-A23B) the FFN is a mixture of experts. Each MoE layer holds 384 experts.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 384)$.
2. **Select.** Keep the top 8 scores per token: an index tensor of shape $(1,\ 6,\ 8)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small SwiGLU MLP, and sum their outputs with the weights; add the output of the 2 shared experts, which every token uses.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

```python
logits = router(h_bar)                          # (1, 6, 384)
weights, idx = logits.softmax(-1).topk(8, dim=-1)   # (1, 6, 8) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
y = y + shared_expert(h_bar)
h = h + y
```

#### Step 7. Dropout (training only)

**Algorithm 6 · Dropout with rate $p$.** During training, draw a random keep-mask $\mu_i \sim \mathrm{Bernoulli}(1 - p)$ for every number, zero the dropped ones and divide the rest by $1 - p$: $y_i = \mu_i x_i / (1 - p)$. The division keeps the expected value $\mathbb{E}[y_i] = x_i$, so nothing has to change at inference, where dropout is switched off ($y = x$).

The diagram shows no dropout, and large pretraining runs like Marin Mochi (535B-A23B)'s normally use $p = 0$: the model sees most of its training text only once, so overfitting, the problem dropout addresses, is not the bottleneck. The `drop(...)` calls in the snippets are therefore identities here; they mark where dropout would go (embedding sum, attention weights, sublayer outputs) if it were enabled, for example when fine-tuning on a small dataset.

Worked example with $p = 0.25$: $x = [0.5,\ 1,\ -0.2,\ 0.8]$ and mask $\mu = [1,\ 0,\ 1,\ 1]$ give $y = [0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75 = 1.333$).

#### Step 8. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Marin Mochi (535B-A23B) stacks 48 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 6{,}144)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 48
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. Each sublayer only nudges the stream, which keeps a direct path from the output back to the embeddings for gradients.

```python
config = dict(
    vocab_size='≈128k',
    d_model=6144,
    n_layers=48,
    n_heads=48,
    n_kv_heads=12,
    head_dim=128,
    n_experts=384,
    top_k=8,
    dropout=0.0,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + attn(norm1(h))      # pre-norm, Step 5
        h = h + ffn(norm2(h))       # Step 6
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 48 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 9: (B, T, |V|) logits
```

#### Step 9. Unembedding: from hidden state to the next token

**Step 9.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Marin Mochi (535B-A23B) has a separate output matrix with about 786.43M more parameters, so input and output token vectors can differ.

**Step 9.2 · Softmax with temperature.** $P(v) = e^{z_v/\tau} / \sum_u e^{z_u/\tau}$. Temperature $\tau < 1$ sharpens the distribution, $\tau > 1$ flattens it, $\tau \to 0$ becomes greedy.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. At $\tau = 1$: $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$. At $\tau = 0.7$: $P = [0.785,\ 0.163,\ 0.052]$, more peaked.

**Step 9.3 · Select a token.** Greedy decoding takes $\arg\max_v P(v)$ (here `.`); sampling draws $v \sim P$, usually after keeping only the top-$k$ tokens or the smallest set whose probabilities add up to $p$ (top-$p$).

**Step 9.4 · Decode.** The chosen id is turned back into bytes by undoing the BPE merges (Step 1) and appended to the text. The new token is appended to $x$ and the model runs again for the next one; keys and values of earlier tokens are cached, so each new step only processes one token.

**Training loss.** The target for position $t$ is the real token $x_{t+1}$. If the model gave `.` probability $0.675$, that position's loss is $-\ln 0.675 = 0.393$. The loss is averaged over all positions and all training text, and backpropagation adjusts every weight above to lower it.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
probs = (logits[:, -1] / temperature).softmax(-1)   # next-token distribution after 'mat'
next_id = torch.multinomial(probs, 1)        # or probs.argmax(-1) for greedy
loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten())   # training
```

#### Step 10. Model card arithmetic
- **Weights:** 535.48B parameters, 22.76B active per token; stored in bf16 (2 bytes each) that is about 997.4 GiB.
- **KV cache:** 129,024 numbers per token over all layers (252.0 KiB in bf16); our 6 tokens use 774,144 numbers, and a full context of 100,000 tokens would use 24.0 GiB.
- **Training compute:** with the rule of thumb $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 22.76B$ active parameters and $D = 18.2T$ tokens give $C \approx 2.49 \times 10^{24}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 128k and $d_{\text{model}} = 6{,}144$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

where

- $h^{(\ell)}$: residual stream (hidden state) after layer $\ell$; $h^{(0)}$ is the embedding output
- $W_E$: token embedding matrix, one learned row per vocabulary entry
- $x_t$: id of the token at position $t$
- $\mathbb{R}$: real numbers; $\mathbb{R}^{a\times b}$ is a real $a\times b$ matrix
- $d_{\text{model}}$: model width: the length of every residual-stream vector
- $|V|$: vocabulary size

**Why this design:** A lookup table is the cheapest way to turn a discrete id into a vector the network can add and multiply. Everything downstream only ever sees these vectors, so the embedding width sets the size of every later layer.

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

where

- $\mathrm{RMSNorm}$: root-mean-square normalization (section 2)
- $x$: input vector of the function (a token's hidden state)
- $\gamma$: learned per-channel gain (scale) of the norm
- $\odot$: element-wise (Hadamard) product
- $d$: width of the vector being normalized or mixed (here $d_{\text{model}}$)
- $i$: index: attention head, vector component or residual branch, depending on the equation
- $x_i$: the $i$-th component of $x$
- $\varepsilon$: small constant that avoids division by zero

Every norm in this model is a GatedNorm: the RMSNorm output is scaled by a sigmoid gate computed from the same input.

$$
\mathrm{GatedNorm}(x) = \mathrm{RMSNorm}(x) \odot \sigma(x\, W_g)
$$

where

- $\mathrm{GatedNorm}$: RMSNorm whose output is scaled by a learned sigmoid gate
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $W_g$: gate projection matrix

**Why this design:** RMSNorm keeps only the rescaling part of LayerNorm. It costs less, has no bias, and in practice trains as stably, which is why nearly every modern decoder uses it.

### 3. Token mixers

Marin Mochi (535B-A23B) interleaves softmax attention with linear-time mixers: *Gated GQA with exclusive self-attention (XSA). Local layers apply RoPE to half of each head, and global layers use NoPE.*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $48$ query heads map onto $12$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

where

- $Q_i$: queries of head $i$ (one $d_h$-wide row per token)
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $W^Q_i, W^K, W^V$: learned query / key / value projections, $d_{\text{model}} \times d_h$ each
- $K_{g(i)}$: keys read by query head $i$
- $g(i)$: index of the KV head that query head $i$ shares
- $V_{g(i)}$: values read by query head $i$
- $d_h$: width of one attention head
- $S_i$: attention scores (logits) of head $i$, one per query-key pair
- ${}^{\top}$: transpose
- $M$: causal mask: $0$ where the key is not in the future ($s \le t$), $-\infty$ otherwise
- $s$: position of an earlier token (a key position), $s \le t$
- $t$: position of the current token (the query position)
- $O_i$: output of head $i$: attention-weighted sum of values
- $\mathrm{softmax}$: exponentiates scores and normalizes them to weights that sum to 1
- $\mathrm{Attn}$: the attention sublayer
- $[\,\cdot\,;\cdot\,]$: concatenation of the head outputs
- $n_h$: number of query heads
- $W^O$: output projection that maps the concatenated heads back to $d_{\text{model}}$

**Why this design:** Grouped-query attention sits between MHA and MQA: groups of query heads share one KV head, so the KV cache shrinks by $n_h / n_{kv}$ while quality stays close to full multi-head attention.

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

where

- $\mathrm{RoPE}$: rotary position embedding (rotates channel pairs by a position-dependent angle)
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $\theta_j$: rotation frequency of channel pair $j$
- $b$: RoPE base (sets the range of rotation frequencies)

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

#### QK-Norm

A scaleless RMSNorm (no learned $\gamma$) is applied per head to queries and keys:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

where

- $q$: query vector of one head
- $\leftarrow$: is replaced by (an in-place update)
- $k$: key vector of one head

**Why this design:** Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable.

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 2{,}048
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Most useful context is local. Restricting most layers to a window of $w$ tokens keeps their cost and cache constant in the context length, while the few global layers still connect distant tokens.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

where

- $\tilde O_i$: head output after the sigmoid gate
- $W^{G}_i$: gate projection of head $i$

**Why this design:** The gate lets each head switch its output off for tokens where it is not useful. This adds a cheap non-linearity and removes the need for heads to dump attention on a dummy token.

#### Exclusive self-attention (XSA)

The output removes its component along the token's own value vector, so attention carries only information from other tokens:

$$
o_t \leftarrow o_t - \frac{o_t^{\top} v_t}{\lVert v_t\rVert^2}\, v_t
$$

where

- $o_t$: attention (or memory read-out) output of token $t$
- $v_t$: value vector of token $t$
- $\lVert\cdot\rVert$: Euclidean length of a vector

**Why this design:** Attention often copies a token's own value back to it, which the residual connection already provides. Removing that component forces attention to carry information from other tokens only.

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k_c$ tokens, gated on both sides:

$$
(g^{\text{in}}_t, g^{\text{out}}_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = g^{\text{out}}_t \odot \sum_{j=0}^{k_c-1} w_j \odot \big(g^{\text{in}}_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

where

- $g^{\text{in}}_t, g^{\text{out}}_t$: input and output gates of the short convolution
- $g$: learned residual gate vector
- $\tilde x_t$: the convolution's input channels
- $W^{\text{in}}, W^{\text{out}}$: input and output projections of the mixer
- $y_t$: the mixer's output before the final projection
- $k_c$: convolution kernel length
- $w_j$: convolution kernel weights (one per lag $j$)
- $\mathrm{out}$: the sublayer's output

**Why this design:** A convolution over the last few tokens gives cheap local context (like n-gram features), which frees attention layers to focus on long-range structure.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $\mathrm{SiLU}$: sigmoid-weighted linear unit, $\chi\,\sigma(\chi)$
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$
- $\chi$: argument of the activation function

**Why this design:** The gate branch decides, per hidden unit, how much of the up-projection passes through. Gated MLPs consistently beat plain ones at the same parameter count.

### 4b. Mixture of experts

Each MoE layer holds $384$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. 2 shared experts always run. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 3{,}072$ (from $d_{\text{model}} = 6{,}144$). The shared expert stays at full width.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{384},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \sum_{m=1}^{2} \mathrm{FFN}^{\text{sh}}_m(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

where

- $s_j$: router score of expert $j$
- $W_r$: router weight matrix
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $W_{\downarrow}, W_{\uparrow}$: down- and up-projection around the latent experts
- $m$: index over the shared experts
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token
- $d_{\ell}$: latent width the routed experts run in
- $\ell$: layer index

**Why this design:** An MoE layer stores many expert FFNs but runs only $k$ of them per token, so total capacity grows with $E$ while compute per token stays close to that of one small FFN. A shared expert learns what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{GatedNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{GatedNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Short convolution on sublayer outputs

A depthwise causal convolution with kernel 4 follows the attention output and the MoE output, before each residual add:

$$
h \leftarrow h + \mathrm{Conv}_4\big(F(\mathrm{Norm}(h))\big),\qquad \mathrm{Conv}_4(y)_t = \sum_{j=0}^{3} w_j \odot y_{t-j}
$$

where

- $h$: the token's residual-stream vector being updated in place
- $\mathrm{Conv}_4$: causal depthwise convolution with kernel size 4
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $y$: input sequence of the convolution

**Why this design:** A convolution over the last few tokens gives cheap local context (like n-gram features), which frees attention layers to focus on long-range structure.

### 6. Layer stack

Layer mix: **36 sliding-window + 12 global GQA**.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 129,024 cached values over all layers, 252 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{GatedNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

where

- $z$: vector of vocabulary logits
- $L$: number of decoder layers
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $v$: a vocabulary entry
- $u$: summation index over the vocabulary
- $e$: Euler's number (base of the natural exponential)
- $\tau$: sampling temperature (lower is more deterministic)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://marin.community/blog/2026/11/09/marin-535b-architecture/#architecture)
- [Model configuration](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/blob/main/config.json)
- [Technical report](https://marin.community/blog/2026/11/09/marin-535b-architecture/)
- [Model license](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/blob/main/LICENSE)
- [Estimate memory for Marin Mochi 535B-A23B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=marin-mochi-535b-a23b)

---
Source: [Marin Mochi (535B-A23B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/marin-mochi-535b-a23b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
