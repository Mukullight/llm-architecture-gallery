# Gemma 4 (E4B)

**Google** · Released 2026-04-02 · #59 of 152 (oldest → newest)

> Larger Gemma 4 edge variant keeps the same multimodal hybrid recipe but doubles width and KV heads for a stronger 128K mobile checkpoint. Uses per-layer embeddings, which add small layer-specific token vectors without scaling the full compute path, so its compute footprint is closer to 4.5B than a full 8B dense model.

[![Gemma 4 (E4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-e4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-e4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8B parameters (4.5B effective) |
| Context (tokens) | 131,072 |
| Vocabulary | 262,144 (~262k) |
| License | Apache License 2.0 |
| Model release date | 2026-04-02 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm, cross-layer KV sharing, p-RoPE on global layers, and 5:1 sliding-window/global attention |
| Layer mix | 35 sliding-window + 7 global |
| KV cache / token (bf16) | 56 KiB · Low |
| Key detail | The first 24 layers produce the KV cache for all 42 layers. Each layer uses 2 KV heads and a 10,240-wide GELU MLP. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No per-model pretraining-token count is published. ([Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| Post-training methods | Instruction tuning IT variant; the report refers to Gemma 3-like post-training without itemizing alignment stages. ([Gemma 4 report](https://arxiv.org/html/2607.02770)) |
| AA Intelligence Index v4.3.2 | Total score 7.5 General N/A Scientific 2.6 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,560 |
| $L$ (decoder layers) | 42 |
| $n_h$ (query heads) | 8 |
| $n_{kv}$ (KV heads) | 2 |
| $d_{ff}$ (dense FFN width) | 10,240 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 131,072 |
| Embedding / output | tied |
| KV cache per token | 28,672 values over all layers (56 KiB in bf16) |

From the architecture diagram:

- 5:1 local:global ratio; 8 query heads and 2 KV heads in both layer types
- The first 24 layers produce the KV cache for all 42 layers (cross-layer KV sharing)
- Per-Layer Embeddings after each block; sandwich norm, QK-Norm, GeGLU FFN 10,240

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>262k × 2,560"]
  subgraph BLK["Decoder block × 42"]
    direction TB
    N1["Pre-RMSNorm 1"]
    M1a["Grouped-query attention<br/>8 query heads / 2 KV heads<br/>QK-Norm, partial RoPE<br/>local (sliding window)"]
    N1 -- "5 of every 6 layers" --> M1a
    M1b["Grouped-query attention<br/>8 query heads / 2 KV heads<br/>QK-Norm, partial RoPE<br/>global (full context)"]
    N1 -- "every 6th layer" --> M1b
    P1["Post-RMSNorm 1"]
    M1a --> P1
    M1b --> P1
    A1(("⊕"))
    P1 --> A1
    N2["Pre-RMSNorm 2"]
    F1["Feed-forward (GeGLU)<br/>d_ff = 10,240"]
    N2 --> F1
    P2["Post-RMSNorm 2"]
    F1 --> P2
    A2(("⊕"))
    P2 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer (tied to embedding)<br/>→ 262k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Gemma 4 (E4B)

This walkthrough follows *The cat sat on the mat* through Gemma 4 (E4B) from raw text to a next-token probability, one operation at a time. Each step gives the algorithm, the tensor shape after every operation (with this model's real sizes), a short PyTorch snippet that does the same thing, and a small worked example. The toy vectors are made up and kept to 4 numbers so you can check them by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Gemma 4 (E4B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 2,560 |
| $L$ | number of decoder layers | 42 |
| $\lvert V\rvert$ | vocabulary size | ≈ 262k |
| $n_h$ | query heads per attention layer | 8 |
| $n_{kv}$ | key/value heads per attention layer | 2 |
| $d_h$ | width of one attention head | 320 (assumed $d_{\text{model}}/n_h$; the diagram does not give it) |
| $d_{ff}$ | hidden width of the dense feed-forward network | 10,240 |

#### Step 1. Tokenize the text (byte-pair encoding)

A network can only multiply numbers, so the text first becomes a list of integers. Two extremes don't work well: one id per *word* needs millions of ids and still fails on new words, while one id per *byte* needs only 256 ids but makes every sentence 3 to 4 times longer, and attention cost grows with the square of the length. Subword tokenizers sit in between: common words are one token, rare words are split into a few pieces, and any string can still be written, because single bytes remain in the vocabulary.

**Tokenizer of Gemma 4 (E4B):** Gemma's SentencePiece tokenizer (about 262k pieces, with byte fallback for unseen characters).

**Training the merges (done once, before the model is trained).** Byte-level BPE learns its vocabulary from a large text sample:

1. Pre-split the text with a regular expression into chunks $c_1, c_2, \dots$ (words with their leading space, numbers, punctuation), so merges never cross a word boundary.
2. Write each chunk as UTF-8 bytes $b = (b_1, \dots, b_l)$ with $b_i \in \{0, \dots, 255\}$. The starting vocabulary is the 256 bytes, $V_0 = \{0, \dots, 255\}$.
3. For $k = 1, 2, \dots, N$: count every adjacent pair of ids in the whole sample, take the most frequent pair $(p_k, q_k) = \arg\max_{(p,q)} \mathrm{freq}(p, q)$, give it a new id $r_k = 255 + k$, add it to the vocabulary ($V_k = V_{k-1} \cup \{r_k\}$) and replace every occurrence of the pair by $r_k$.
4. Stop after $N$ merges. With this vocabulary, $N$ is about 261{,}744 minus the special tokens. The ordered merge list $\mathcal{M} = ((p_1, q_1) \to r_1, \dots)$ *is* the tokenizer.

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

Gemma 4 (E4B) uses **SentencePiece**. In code, tokenization is one call, and the result is a $(B, T)$ tensor of integers:

```python
ids = tokenizer.encode("The cat sat on the mat")   # 6 integers, each in [0, |V|)
x = torch.tensor([ids])                          # shape (B, T) = (1, 6)
```

#### Step 2. Token embedding

Each id is replaced by a learned vector of $d_{\text{model}}$ numbers. The vectors are trained so that geometry carries meaning: tokens used in similar ways point in similar directions, so their dot product is large. Nothing is computed at this step beyond a table lookup.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 262k × $2{,}560$ = about 670.72M numbers (1.2 GiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Scale: $E \leftarrow \sqrt{d_{\text{model}}}\, E = 50.6\, E$, so the embeddings start at a size comparable to later layer outputs.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 2{,}560)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$ and row $x_2$ (`␣sat`) is $[0.0,\ 0.5,\ 0.1,\ -0.2]$, those two rows are the vectors for *cat* and *sat*. Their dot product, $0.1 \cdot 0 + (-0.3)(0.5) + 0.8 \cdot 0.1 + 0.05(-0.2) = -0.08$, is close to zero: in this toy space the two words are unrelated.

```python
tok_emb = nn.Embedding(V, 2560)   # W_E: |V| x d_model, V ≈ 262k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 2560)
h = h * d_model ** 0.5                  # Gemma's embedding scale
```

#### Step 3. Position information

Attention compares every token with every other token and, on its own, has no idea of order: *The cat sat on the mat* and *The mat sat on the cat* would contain the same set of vectors. Position has to be injected somewhere.

**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer, each query and key vector is rotated by an angle that grows with its position.
- Input: a query or key tensor of shape $(B, n_h, T, d_h)$ = $(1,\ 8,\ 6,\ 320)$.
- Split each head vector into $160$ pairs of numbers $(x_{2j}, x_{2j+1})$.
- Pair $j$ has frequency $\theta_j = b^{-2j/d_h}$, where $b$ is the RoPE base (10,000 in the original paper; long-context models use larger bases).
- Rotate pair $j$ of the token at position $t$ by the angle $t\,\theta_j$:

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos t\theta_j & -\sin t\theta_j \\ \sin t\theta_j & \cos t\theta_j \end{pmatrix} \begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix}
$$

Rotation angles (in radians) for our six tokens with $d_h = 320$ and $b = 10{,}000$, for the fastest, a middle and the slowest pair:

| Token | $t$ | pair $j = 0$ ($\theta = 1$) | pair $j = 80$ ($\theta = 0.01$) | pair $j = 159$ ($\theta = 1.1\times 10^{-4}$) |
|---|---|---|---|---|
| *The* | 0 | 0 | 0 | 0 |
| *cat* | 1 | 1 | 0.01 | $1.1 \times 10^{-4}$ |
| *sat* | 2 | 2 | 0.02 | $2.1 \times 10^{-4}$ |
| *on* | 3 | 3 | 0.03 | $3.2 \times 10^{-4}$ |
| *the* | 4 | 4 | 0.04 | $4.2 \times 10^{-4}$ |
| *mat* | 5 | 5 | 0.05 | $5.3 \times 10^{-4}$ |

Why this encodes *relative* position: the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$. Rotations compose, so their dot product only sees the difference, $(5 - 1)\theta_j = 4\theta_j$. Fast pairs (small $j$) distinguish neighbouring tokens; slow pairs change so little that they track distances of thousands of tokens. Toy check: the pair $(1, 0)$ rotated by 2 radians (pair 0 of *sat*) becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$; its length stays 1.

```python
inv_freq = base ** (-torch.arange(0, 320, 2) / 320)   # theta_j, shape (160,)
angles = torch.arange(T)[:, None] * inv_freq[None, :]     # (T, d_h/2) = (6, 160)
cos, sin = angles.cos(), angles.sin()
def rope(x):                                  # x: (B, n_h, T, d_h)
    x1, x2 = x[..., 0::2], x[..., 1::2]       # the two halves of every pair
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
```

(Libraries differ in how they form the pairs, interleaved as here or first half with second half; the two are equivalent up to a fixed permutation of the weights.)

Gemma 4 (E4B) rotates only part of each head (partial RoPE); the other dimensions carry no position and compare pure content.

#### Step 4. Normalization

Sums of many vectors drift in size from layer to layer. A norm layer rescales each token vector to a standard size before a sublayer reads it, which keeps activations and gradients in a range where training is stable.

**Gemma 4 (E4B) uses RMSNorm.** Each sublayer is wrapped on both sides: one norm on its input and one on its output before the residual add (sandwich norm). Counting the final norm before the output layer, that is 169 norm layers, each with its own $2{,}560$ learned gains $\gamma$ (432.64k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=2560, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector (320 numbers each) before the dot product. It caps how large attention scores can get and keeps training stable.

#### Step 5. Mixing information across tokens

This is the only step where tokens exchange information. Each token asks a question (query), advertises what it contains (key) and offers content (value); a token's output is a weighted average of the values of the tokens whose keys match its query.

**Algorithm 4 · Causal grouped-query self-attention in Gemma 4 (E4B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 2{,}560)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{2{,}560 \times 2{,}560}$ and $W_K, W_V \in \mathbb{R}^{2{,}560 \times 640}$. Shapes: $Q$ $(1,\ 6,\ 2{,}560)$, $K$ and $V$ $(1,\ 6,\ 640)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 8,\ 6,\ 320)$, $K$ and $V$ $(1,\ 2,\ 6,\ 320)$ (batch, heads, tokens, head width).
3. **Position.** Apply RoPE (Step 3) to $Q$ and $K$ after QK-Norm; $V$ is not rotated.
4. **Share key/value heads.** Each of the 2 KV heads serves 4 query heads, so $K$ and $V$ are repeated to $(1,\ 8,\ 6,\ 320)$. Only the 2 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{320} = 17.89$: shape $(1,\ 8,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 8,\ 6,\ 320)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 2{,}560)$ and multiply by $W_O \in \mathbb{R}^{2{,}560 \times 2{,}560}$, giving $(1,\ 6,\ 2{,}560)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 6.55M, $W_K$ and $W_V$ 1.64M each, $W_O$ 6.55M, so 16.38M parameters, or 688.13M over all 42 layers if every layer uses this attention.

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

**Sliding window.** In Gemma 4 (E4B)'s local layers the mask also hides keys more than $w$ positions back: $M_{ts} = -\infty$ unless $t - w < s \le t$. Our 6 tokens all fit, so nothing changes here, but at position 10,000 a local layer sees only the last $w$ tokens; the global layers still see everything, and their outputs carry distant information forward.

```python
q = (h_bar @ W_q).view(B, T, 8, 320).transpose(1, 2)    # (1, 8, 6, 320)
k = (h_bar @ W_k).view(B, T, 2, 320).transpose(1, 2)    # (1, 2, 6, 320)
v = (h_bar @ W_v).view(B, T, 2, 320).transpose(1, 2)    # (1, 2, 6, 320)
q, k = q_norm(q), k_norm(k)                              # QK-Norm per head
q, k = rope(q), rope(k)                                  # Step 3
k = k.repeat_interleave(4, dim=1)                        # (1, 8, 6, 320)
v = v.repeat_interleave(4, dim=1)
scores = q @ k.transpose(-2, -1) / 320 ** 0.5              # (1, 8, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
# local layers also mask keys older than the window: s <= t - w
attn = drop(scores.softmax(dim=-1))                        # rows sum to 1; dropout p = 0.0
o = (attn @ v).transpose(1, 2).reshape(B, T, 2560)      # (1, 6, 2560)
h = h + drop(o @ W_o)                                     # (1, 6, 2560)
```

In practice the whole block is one fused kernel call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, which computes the same thing without materializing the $T \times T$ table.

#### Step 6. Feed-forward network

After attention has mixed information across tokens, every token is transformed on its own by the same MLP: tokens do not interact here. The MLP holds most of the model's parameters and is where much of its factual knowledge is stored.

**Algorithm 5 · GeGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 2{,}560)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 10{,}240)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{GELU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 2{,}560)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{GELU}(2) \approx 1.955$; with gate input 2 and up value 0.5 the unit outputs $1.955 \times 0.5 = 0.978$.

Cost: three matrices of $2{,}560 \times 10{,}240$ = 78.64M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (157.29M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(2560, 10240, bias=False)   # gate
W3 = nn.Linear(2560, 10240, bias=False)   # up
W2 = nn.Linear(10240, 2560, bias=False)   # down
y = W2(F.gelu(W1(h_bar)) * W3(h_bar))       # (1, 6, 10240) inside, (1, 6, 2560) out
h = h + drop(y)                                    # dropout p = 0.0
```

#### Step 7. Dropout (training only)

**Algorithm 6 · Dropout with rate $p$.** During training, draw a random keep-mask $\mu_i \sim \mathrm{Bernoulli}(1 - p)$ for every number, zero the dropped ones and divide the rest by $1 - p$: $y_i = \mu_i x_i / (1 - p)$. The division keeps the expected value $\mathbb{E}[y_i] = x_i$, so nothing has to change at inference, where dropout is switched off ($y = x$).

The diagram shows no dropout, and large pretraining runs like Gemma 4 (E4B)'s normally use $p = 0$: the model sees most of its training text only once, so overfitting, the problem dropout addresses, is not the bottleneck. The `drop(...)` calls in the snippets are therefore identities here; they mark where dropout would go (embedding sum, attention weights, sublayer outputs) if it were enabled, for example when fine-tuning on a small dataset.

Worked example with $p = 0.25$: $x = [0.5,\ 1,\ -0.2,\ 0.8]$ and mask $\mu = [1,\ 0,\ 1,\ 1]$ give $y = [0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75 = 1.333$).

#### Step 8. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Gemma 4 (E4B) stacks 42 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 2{,}560)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 42
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. Each sublayer only nudges the stream, which keeps a direct path from the output back to the embeddings for gradients.

```python
config = dict(
    vocab_size='≈262k',
    d_model=2560,
    n_layers=42,
    n_heads=8,
    n_kv_heads=2,
    head_dim=320,
    d_ff=10240,
    dropout=0.0,
    tie_embeddings=True,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + post_norm1(attn(pre_norm1(h)))   # sandwich norm
        h = h + post_norm2(ffn(pre_norm2(h)))
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 42 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 9: (B, T, |V|) logits
```

#### Step 9. Unembedding: from hidden state to the next token

**Step 9.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**Weight tying.** Gemma 4 (E4B) reuses the embedding matrix: $W_U = W_E^{\top}$. The same vector that *represents* a token on the way in *detects* it on the way out, and the model saves about 670.72M parameters.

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
- **Weights:** 8B parameters; stored in bf16 (2 bytes each) that is about 14.9 GiB.
- **KV cache:** 28,672 numbers per token over all layers (56.0 KiB in bf16); our 6 tokens use 172,032 numbers, and a full context of 100,000 tokens would use 5.3 GiB.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. Gemma scales the embedding by $\sqrt{d_{\text{model}}}$: Per-layer embeddings (PLE) give every layer $\ell$ its own small token-indexed vector $e^{(\ell)}_{x_t}$, projected and added to the residual stream in that layer. Here $|V| \approx$ 262k and $d_{\text{model}} = 2{,}560$.

$$
h^{(0)}_t = \sqrt{d_{\text{model}}}\; W_E[x_t]
$$

where

- $h^{(\ell)}$: residual stream (hidden state) after layer $\ell$; $h^{(0)}$ is the embedding output
- $d_{\text{model}}$: model width: the length of every residual-stream vector
- $W_E$: token embedding matrix, one learned row per vocabulary entry
- $x_t$: id of the token at position $t$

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

**Why this design:** RMSNorm keeps only the rescaling part of LayerNorm. It costs less, has no bias, and in practice trains as stably, which is why nearly every modern decoder uses it.

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $8$ query heads map onto $2$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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
- $\mathbb{R}$: real numbers; $\mathbb{R}^{a\times b}$ is a real $a\times b$ matrix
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

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

where

- $q$: query vector of one head
- $\leftarrow$: is replaced by (an in-place update)
- $k$: key vector of one head

**Why this design:** Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable.

#### Sliding-window attention

In a 5:1 pattern, 5 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Most useful context is local. Restricting most layers to a window of $w$ tokens keeps their cost and cache constant in the context length, while the few global layers still connect distant tokens.

#### Cross-layer KV sharing

Later layers do not compute their own K/V. They read the cache of an earlier layer $\ell' < \ell$:

$$
K^{(\ell)}, V^{(\ell)} := K^{(\ell')}, V^{(\ell')}
$$

where

- $K^{(\ell)}, V^{(\ell)}$: keys and values used by layer $\ell$
- $\ell$: layer index
- $\ell'$: an earlier layer whose cache is reused

**Why this design:** Keys and values change slowly from one layer to the next, so reusing an earlier layer's cache saves memory with little loss.

### 4. Feed-forward: GeGLU

A gated MLP with a GELU gate. Biases are omitted. Here $d_{\text{model}} = 2{,}560$, $d_{ff} = 10{,}240$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{GELU}(x W_1) \odot x W_3\big) W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $\mathrm{GELU}$: Gaussian error linear unit
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Same gated design as SwiGLU, with a GELU gate.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{FFN}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **35 sliding-window + 7 global**. With a 5:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 6 = 0$, and the cheaper mixer otherwise.

$$
h^{(42)} = \big(\mathrm{Block}_{42} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 28,672 cached values over all layers, 56 KiB in bf16.

Only 20 local and 4 global layers store keys and values. The final 18 layers reuse those tensors.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

where

- $z$: vector of vocabulary logits
- $L$: number of decoder layers
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $|V|$: vocabulary size
- $v$: a vocabulary entry
- $u$: summation index over the vocabulary
- $e$: Euler's number (base of the natural exponential)
- $\tau$: sampling temperature (lower is more deterministic)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [KV Sharing](https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/) · [PLE](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A71-reusing-kv-tensors-across-layers-to-shrink-the-cache-gemma-4)
- [Model configuration](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json)
- [Technical report](https://ai.google.dev/gemma/docs/core/model_card_4)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/17_gemma4/standalone-gemma4-plus-kvcache.ipynb)
- [Model license](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Estimate memory for Gemma 4 E4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-4-e4b)

---
Source: [Gemma 4 (E4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-e4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
