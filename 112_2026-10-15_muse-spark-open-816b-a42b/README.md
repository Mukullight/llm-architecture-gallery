# Muse Spark Open (816B-A42B)

**Meta** · Released 2026-10-15 · #112 of 152 (oldest → newest)

> Meta's multimodal MoE model combines 62 latent-expert blocks with gated GQA, local-only RoPE, global NoPE, and learned residual gates; the figure focuses on the text decoder.

[![Muse Spark Open (816B-A42B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-spark-open.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-spark-open.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 816B total, 42B active (5.1% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 202,048 (~202k) |
| License | Muse Model License |
| Model release date | 2026-10-15 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with scaleless QK-Norm, local-only RoPE, global NoPE, and 3:1 sliding-window/global attention |
| Layer mix | 46 sliding-window + 16 global gated GQA |
| KV cache / token (bf16) | 248 KiB · High |
| Key detail | Selects 8 of 256 experts, compresses the expert path from 8,192 to 4,096 dimensions, normalizes each expert output before combining, and uses no shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The card lists multimodal data sources but does not provide a training-set size or token total. ([Muse Spark Open model card](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)) |
| Post-training methods | Not disclosed Additional safety post-training is confirmed, but the model card does not specify SFT, preference-optimization, or RL methods. ([Muse Spark Open model card](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work 37.5 Coding 7.8 Science N/A General 41.7 |
| AA Intelligence Index v5.0.2 | Total score 24.9 Knowledge Work 37.1 Coding 7.8 Science 12.9 General 41.7 |
| AA Intelligence Index v4.3.2 | Total score 38.9 General 45.0 Scientific 29.4 Coding 33.3 Agents 42.8 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 8,192 |
| $L$ (decoder layers) | 62 |
| $n_h$ (query heads) | 128 |
| $n_{kv}$ (KV heads) | 16 |
| $d_h$ (head width) | 64 |
| $w$ (sliding window) | 2,048 tokens |
| Experts per MoE layer | 8 of 256 routed |
| $d_{\ell}$ (latent expert width) | 4,096 |
| $\lvert V\rvert$ (vocabulary) | 202k |
| Context | 1M |
| KV cache per token | 126,976 values over all layers (248 KiB in bf16) |

From the architecture diagram:

- Scaleless RMSNorm after the token embedding; scaleless QK-Norm
- 3:1 local:global gated GQA: 46 local (window 2,048, RoPE) and 16 global (NoPE) layers; 128 query heads, 16 KV heads, head dim 64; attention output norm + gate
- Each sublayer: pre-RMSNorm, sublayer, post-norm, then a learned gated blend into the residual instead of a plain add; FP32 residual stream
- All 62 blocks use LatentMoE: sigmoid router picks 8 of 256 experts, input down-projected 8,192 to 4,096, SwiGLU experts with scaled RMSNorm, weighted sum, up-projected back; no shared expert; 42B of 816B active
- Logit scale + softcap 20 at the output

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>202k × 8,192"]
  EMB --> EN["Scaleless RMSNorm"]
  subgraph BLK["Decoder block × 62"]
    direction TB
    N1["RMSNorm 1"]
    M1a["Gated grouped-query attention<br/>128 query heads / 16 KV heads<br/>QK-Norm, RoPE / NoPE<br/>local (window 2,048)"]
    N1 -- "3 of every 4 layers" --> M1a
    M1b["Gated grouped-query attention<br/>128 query heads / 16 KV heads<br/>QK-Norm, RoPE / NoPE<br/>global (full context)"]
    N1 -- "every 4th layer" --> M1b
    A1(["gated blend"])
    M1a --> A1
    M1b --> A1
    N2["RMSNorm 2"]
    F1["LatentMoE (SwiGLU experts)<br/>8 of 256 routed<br/>latent width 4,096"]
    N2 --> F1
    A2(["gated blend"])
    F1 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EN --> N1
  EN -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 202k logits"]
  OUT --> CAP["Logit soft-cap (20)"]
  CAP --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Muse Spark Open (816B-A42B)

*The cat sat on the mat* through Muse Spark Open (816B-A42B), one operation at a time: each step gives Muse Spark Open (816B-A42B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Muse Spark Open (816B-A42B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 8,192 |
| $L$ | number of decoder layers | 62 |
| $\lvert V\rvert$ | vocabulary size | ≈ 202k |
| $n_h$ | query heads per attention layer | 128 |
| $n_{kv}$ | key/value heads per attention layer | 16 |
| $d_h$ | width of one attention head | 64 |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 256, 8 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Muse Spark Open (816B-A42B)'s vocabulary size (about 202k entries) but not the tokenizer itself, so only the vocabulary size is used below.

Taking each word of the sentence as one token (the usual result for common English words with a vocabulary of this size), it becomes $T = 6$ tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

```python
ids = tokenizer.encode("The cat sat on the mat")   # 6 integers, each in [0, |V|)
x = torch.tensor([ids])                          # shape (B, T) = (1, 6)
```

#### Step 2. Token embedding

Each id selects one row of Muse Spark Open (816B-A42B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 202k × $8{,}192$ = about 1.65B numbers (3.1 GiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 8{,}192)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Muse Spark Open (816B-A42B) the same lookup returns $8{,}192$ numbers per token.

```python
tok_emb = nn.Embedding(V, 8192)   # W_E: |V| x d_model, V ≈ 202k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 8192)
h = embed_norm(h)                       # extra norm right after the embedding
```

#### Step 3. Position information

**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer, each query and key vector is rotated by an angle that grows with its position.
- Input: a query or key tensor of shape $(B, n_h, T, d_h)$ = $(1,\ 128,\ 6,\ 64)$.
- Split each head vector into $32$ pairs of numbers $(x_{2j}, x_{2j+1})$.
- Pair $j$ has frequency $\theta_j = b^{-2j/d_h}$, where $b$ is the model's RoPE base (a hyperparameter not shown in the diagram).
- Rotate pair $j$ of the token at position $t$ by the angle $t\,\theta_j$:

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos t\theta_j & -\sin t\theta_j \\ \sin t\theta_j & \cos t\theta_j \end{pmatrix} \begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix}
$$

Rotation angles (in radians) for our six tokens with $d_h = 64$, taking $b = 10{,}000$ for illustration, for the fastest, a middle and the slowest pair:

| Token | $t$ | pair $j = 0$ ($\theta = 1$) | pair $j = 16$ ($\theta = 0.01$) | pair $j = 31$ ($\theta = 1.3\times 10^{-4}$) |
|---|---|---|---|---|
| *The* | 0 | 0 | 0 | 0 |
| *cat* | 1 | 1 | 0.01 | $1.3 \times 10^{-4}$ |
| *sat* | 2 | 2 | 0.02 | $2.7 \times 10^{-4}$ |
| *on* | 3 | 3 | 0.03 | $4.0 \times 10^{-4}$ |
| *the* | 4 | 4 | 0.04 | $5.3 \times 10^{-4}$ |
| *mat* | 5 | 5 | 0.05 | $6.7 \times 10^{-4}$ |

Why this encodes *relative* position: the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$. Rotations compose, so their dot product only sees the difference, $(5 - 1)\theta_j = 4\theta_j$. Fast pairs (small $j$) distinguish neighbouring tokens; slow pairs change so little that they track distances of thousands of tokens. Toy check: the pair $(1, 0)$ rotated by 2 radians (pair 0 of *sat*) becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$; its length stays 1.

```python
inv_freq = base ** (-torch.arange(0, 64, 2) / 64)   # theta_j, shape (32,)
angles = torch.arange(T)[:, None] * inv_freq[None, :]     # (T, d_h/2) = (6, 32)
cos, sin = angles.cos(), angles.sin()
def rope(x):                                  # x: (B, n_h, T, d_h)
    x1, x2 = x[..., 0::2], x[..., 1::2]       # the two halves of every pair
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
```

Some layers skip RoPE entirely (NoPE layers, see the diagram notes); they rely on the causal mask alone to know what came before.

#### Step 4. Normalization

**Muse Spark Open (816B-A42B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 125 norm layers, each with its own $8{,}192$ learned gains $\gamma$ (1.02M parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=8192, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector (64 numbers each) before the dot product. It caps how large attention scores can get and keeps training stable.

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal grouped-query self-attention in Muse Spark Open (816B-A42B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 8{,}192)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{8{,}192 \times 8{,}192}$ and $W_K, W_V \in \mathbb{R}^{8{,}192 \times 1{,}024}$. Shapes: $Q$ $(1,\ 6,\ 8{,}192)$, $K$ and $V$ $(1,\ 6,\ 1{,}024)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 128,\ 6,\ 64)$, $K$ and $V$ $(1,\ 16,\ 6,\ 64)$ (batch, heads, tokens, head width).
3. **Position.** Apply RoPE (Step 3) to $Q$ and $K$ after QK-Norm; $V$ is not rotated.
4. **Share key/value heads.** Each of the 16 KV heads serves 8 query heads, so $K$ and $V$ are repeated to $(1,\ 128,\ 6,\ 64)$. Only the 16 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{64} = 8$: shape $(1,\ 128,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 128,\ 6,\ 64)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 8{,}192)$ and multiply by $W_O \in \mathbb{R}^{8{,}192 \times 8{,}192}$, giving $(1,\ 6,\ 8{,}192)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 67.11M, $W_K$ and $W_V$ 8.39M each, $W_O$ 67.11M, so 150.99M parameters, or 9.36B over all 62 layers if every layer uses this attention.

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

**Sliding window.** In Muse Spark Open (816B-A42B)'s local layers the mask also hides keys more than $2{,}048$ positions back: $M_{ts} = -\infty$ unless $t - 2{,}048 < s \le t$. Our 6 tokens all fit, so nothing changes here, but at the end of its 1M-token context a local layer still sees only the last $2{,}048$ tokens; the global layers still see everything, and their outputs carry distant information forward.

**Output gate.** Before step 9 each head's output is multiplied element-wise by $\sigma(\bar h W_G)$, a sigmoid gate computed from the token, so a head can switch itself off for that token.

```python
q = (h_bar @ W_q).view(B, T, 128, 64).transpose(1, 2)    # (1, 128, 6, 64)
k = (h_bar @ W_k).view(B, T, 16, 64).transpose(1, 2)    # (1, 16, 6, 64)
v = (h_bar @ W_v).view(B, T, 16, 64).transpose(1, 2)    # (1, 16, 6, 64)
q, k = q_norm(q), k_norm(k)                              # QK-Norm per head
q, k = rope(q), rope(k)                                  # Step 3
k = k.repeat_interleave(8, dim=1)                        # (1, 128, 6, 64)
v = v.repeat_interleave(8, dim=1)
scores = q @ k.transpose(-2, -1) / 64 ** 0.5              # (1, 128, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
# local layers also mask keys older than the window: s <= t - 2048
attn = scores.softmax(dim=-1)                              # rows sum to 1
o = (attn @ v).transpose(1, 2).reshape(B, T, 8192)      # (1, 6, 8192)
h = h + o @ W_o                                           # (1, 6, 8192)
```

#### Step 6. Feed-forward network

Each token goes through Muse Spark Open (816B-A42B)'s feed-forward network on its own; tokens do not interact in this step.

Muse Spark Open (816B-A42B) has no dense FFN: every layer uses the mixture of experts below, and each expert is this network with its own (small) hidden width $d_{ff}$.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 8{,}192)$)
1. Gate projection: $g = \bar h W_1$, shape $(1, 6, d_{ff})$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 8{,}192)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

```python
W1 = nn.Linear(8192, d_ff, bias=False)   # gate
W3 = nn.Linear(8192, d_ff, bias=False)   # up
W2 = nn.Linear(d_ff, 8192, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, d_ff) inside, (1, 6, 8192) out
h = h + y
```

**Algorithm 5b · Mixture of experts.** In Muse Spark Open (816B-A42B) the FFN is a mixture of experts. Each MoE layer holds 256 experts.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 256)$.
2. **Select.** Keep the top 8 scores per token: an index tensor of shape $(1,\ 6,\ 8)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small SwiGLU MLP, and sum their outputs with the weights.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

```python
logits = router(h_bar)                          # (1, 6, 256)
weights, idx = logits.softmax(-1).topk(8, dim=-1)   # (1, 6, 8) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Muse Spark Open (816B-A42B) stacks 62 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 8{,}192)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 62
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size='≈202k',
    d_model=8192,
    n_layers=62,
    n_heads=128,
    n_kv_heads=16,
    head_dim=64,
    n_experts=256,
    top_k=8,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + attn(norm1(h))      # pre-norm, Step 5
        h = h + ffn(norm2(h))       # Step 6
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 62 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Muse Spark Open (816B-A42B) has a separate output matrix with about 1.65B more parameters, so input and output token vectors can differ.

**Soft-capping.** The logits are squashed: $z \leftarrow c \tanh(z / c)$ with $c = 20$. A raw logit of 50 becomes $19.7$; no logit can exceed 20.

**Step 8.2 · Probabilities.** A softmax over the vocabulary-sized logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Muse Spark Open (816B-A42B) runs again; the keys and values of earlier tokens stay in the KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
logits = 20 * torch.tanh(logits / 20)      # soft-cap
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 816B parameters, 42B active per token; stored in bf16 (2 bytes each) that is about 1,519.9 GiB.
- **KV cache:** 126,976 numbers per token over all layers (248.0 KiB in bf16); our 6 tokens use 761,856 numbers, and its full 1M-token context would use 248.0 GiB.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 202k and $d_{\text{model}} = 8{,}192$. The embedding then passes through a scaleless (no learned $\gamma$) RMSNorm before the first block:

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

$$
h^{(0)}_t \leftarrow \mathrm{RMSNorm}\big(h^{(0)}_t\big)
$$

where

- $h^{(\ell)}$: residual stream (hidden state) after layer $\ell$; $h^{(0)}$ is the embedding output
- $W_E$: token embedding matrix, one learned row per vocabulary entry
- $x_t$: id of the token at position $t$
- $\mathbb{R}$: real numbers; $\mathbb{R}^{a\times b}$ is a real $a\times b$ matrix
- $d_{\text{model}}$: model width: the length of every residual-stream vector
- $|V|$: vocabulary size
- $\leftarrow$: is replaced by (an in-place update)
- $\mathrm{RMSNorm}$: root-mean-square normalization (section 2)

**Why this design:** A lookup table is the cheapest way to turn a discrete id into a vector the network can add and multiply. Everything downstream only ever sees these vectors, so the embedding width sets the size of every later layer.

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

where

- $x$: input vector of the function (a token's hidden state)
- $\gamma$: learned per-channel gain (scale) of the norm
- $\odot$: element-wise (Hadamard) product
- $d$: width of the vector being normalized or mixed (here $d_{\text{model}}$)
- $i$: index: attention head, vector component or residual branch, depending on the equation
- $x_i$: the $i$-th component of $x$
- $\varepsilon$: small constant that avoids division by zero

**Why this design:** RMSNorm only rescales: there is no mean subtraction and no bias, so it is cheap per token while still resetting the size of every vector before each sublayer reads it.

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $128$ query heads map onto $16$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 64$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

**Why this design:** The 128 query heads share 16 key/value heads, 8 query heads per group, so the KV cache stores 16 heads per layer instead of 128 (a 8× saving) while every query head keeps its own attention pattern.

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

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

#### QK-Norm

A scaleless RMSNorm (no learned $\gamma$) is applied per head to queries and keys:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

where

- $q$: query vector of one head
- $k$: key vector of one head

**Why this design:** Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable.

#### Sliding-window attention

In a 3:1 pattern, 3 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 2{,}048
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Local layers attend only to the last 2,048 tokens, so their cost and KV cache stay constant however long the context gets; with the 3:1 local:global pattern, the global layers carry information across longer distances.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

where

- $\tilde O_i$: head output after the sigmoid gate
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $W^{G}_i$: gate projection of head $i$

**Why this design:** The gate lets each head switch its output off for tokens where it is not useful. This adds a cheap non-linearity and removes the need for heads to dump attention on a dummy token.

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

**Why this design:** The SiLU gate branch decides, per hidden unit, how much of the up-projection passes through, giving the MLP a learned, input-dependent filter.

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 4{,}096$ (from $d_{\text{model}} = 8{,}192$).

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow},\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

where

- $s_j$: router score of expert $j$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $W_{\downarrow}, W_{\uparrow}$: down- and up-projection around the latent experts
- $d_{\ell}$: latent width the routed experts run in
- $\ell$: layer index

**Why this design:** Each token runs 8 of 256 routed experts, so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Gated residual blend

The residual add is a learned gated blend rather than a plain sum. Each sublayer has its own gate vector $g$:

$$
h \leftarrow h + g \odot \mathrm{Norm}\big(F(\mathrm{Norm}(h))\big),\qquad g \text{ learned}
$$

where

- $h$: the token's residual-stream vector being updated in place
- $g$: learned residual gate vector
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** A learned gate controls how much each sublayer changes the stream, which helps very deep or very wide models keep a stable signal scale.

### 6. Layer stack

Layer mix: **46 sliding-window + 16 global gated GQA**. With a 3:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 4 = 0$, and the cheaper mixer otherwise.

$$
h^{(62)} = \big(\mathrm{Block}_{62} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 126,976 cached values over all layers, 248 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, and a softmax turns them into next-token probabilities:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v}}{\sum_{u} e^{z_u}}
$$

where

- $z$: vector of vocabulary logits
- $L$: number of decoder layers
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $v$: a vocabulary entry
- $u$: summation index over the vocabulary
- $e$: Euler's number (base of the natural exponential)

Logits are soft-capped at $\mathrm{cap} = 20$ before the softmax:

$$
z \leftarrow \mathrm{cap} \cdot \tanh(z / \mathrm{cap})
$$

where

- $\mathrm{cap}$: logit soft-cap value

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/blob/main/config.json)
- [Model license](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/blob/main/LICENSE.md)
- [Estimate memory for Muse Spark Open 816B-A42B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=muse-spark-open-816b-a42b)

---
Source: [Muse Spark Open (816B-A42B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/muse-spark-open-816b-a42b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
