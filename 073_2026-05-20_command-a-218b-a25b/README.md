# Command A+ (218B-A25B)

**Cohere** · Released 2026-05-20 · #73 of 152 (oldest → newest)

> Cohere's open sparse MoE model scales the Command A parallel transformer block to 218B total parameters while keeping 25B active per token.

[![Command A+ (218B-A25B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/command-a-plus.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/command-a-plus.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 218B total, 25B active/token (11.5% active) |
| Context (tokens) | 128K input, 64K output |
| Vocabulary | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-05-20 |
| Decoder type | Sparse MoE |
| Attention | 16:1 GQA with 3:1 sliding-window/global attention |
| Layer mix | 24 sliding-window + 8 global GQA/MoE |
| KV cache / token (bf16) | 128 KiB · Moderate |
| Key detail | Runs attention and MoE in parallel, which Cohere reports gives similar quality to a sequential block with better throughput. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not report a pretraining token count. ([Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4)) |
| Post-training methods | Distillation Quantization-aware distillation (QAD) is confirmed for the W4A4 release. The broader alignment recipe is not disclosed. ([Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4)) |
| AA Intelligence Index v5.1 | Total score 5.9 Knowledge Work 0.2 Coding 0.2 Science 0.0 General 23.2 |
| AA Intelligence Index v5.0.2 | Total score 6.2 Knowledge Work 0.6 Coding 0.2 Science 1.0 General 23.2 |
| AA Intelligence Index v4.3.2 | Total score 13.1 General 26.4 Scientific 6.1 Coding 19.5 Agents 0.5 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 32 |
| $n_h$ (query heads) | 128 |
| $n_{kv}$ (KV heads) | 8 |
| Experts per MoE layer | 8 of 128 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 4,096 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 128k input, 64k max output |
| Embedding / output | tied |
| KV cache per token | 65,536 values over all layers (128 KiB in bf16) |

From the architecture diagram:

- Parallel block: one LayerNorm feeds attention and MoE side by side, and both outputs join the residual in one add
- GQA and sliding-window attention in a 3:1 ratio; RoPE in local layers, NoPE in global layers; 128 query heads, 8 KV heads
- MoE: 8 of 128 routed experts plus a 4x-wide shared FFN; the sum is scaled by 1/2
- About 25B of 218B active; final LayerNorm and tied output layer

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>262k × 4,096"]
  subgraph BLK["Decoder block × 32"]
    direction TB
    N1["LayerNorm"] --> M1["Grouped-query attention<br/>128 query heads / 8 KV heads<br/>RoPE / NoPE<br/>local (sliding window) + global layers"]
    N1 --> F1["MoE (SwiGLU experts)<br/>8 of 128 routed + 1 shared<br/>expert width 4,096"]
    M1 --> A1(("⊕"))
    F1 --> A1
  end
  EMB --> N1
  EMB -. residual .-> A1
  A1 --> FN["Final LayerNorm"]
  FN --> OUT["Linear output layer (tied to embedding)<br/>→ 262k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Command A+ (218B-A25B)

*The cat sat on the mat* through Command A+ (218B-A25B), one operation at a time: each step gives Command A+ (218B-A25B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Command A+ (218B-A25B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 4,096 |
| $L$ | number of decoder layers | 32 |
| $\lvert V\rvert$ | vocabulary size | ≈ 262k |
| $n_h$ | query heads per attention layer | 128 |
| $n_{kv}$ | key/value heads per attention layer | 8 |
| $d_h$ | width of one attention head | 32 (assumed $d_{\text{model}}/n_h$; the diagram does not give it) |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 128, 8 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Command A+ (218B-A25B)'s vocabulary size (about 262k entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Command A+ (218B-A25B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 262k × $4{,}096$ = about 1.07B numbers (2.0 GiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 4{,}096)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Command A+ (218B-A25B) the same lookup returns $4{,}096$ numbers per token.

```python
tok_emb = nn.Embedding(V, 4096)   # W_E: |V| x d_model, V ≈ 262k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 4096)
```

#### Step 3. Position information

**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer, each query and key vector is rotated by an angle that grows with its position.
- Input: a query or key tensor of shape $(B, n_h, T, d_h)$ = $(1,\ 128,\ 6,\ 32)$.
- Split each head vector into $16$ pairs of numbers $(x_{2j}, x_{2j+1})$.
- Pair $j$ has frequency $\theta_j = b^{-2j/d_h}$, where $b$ is the model's RoPE base (a hyperparameter not shown in the diagram).
- Rotate pair $j$ of the token at position $t$ by the angle $t\,\theta_j$:

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos t\theta_j & -\sin t\theta_j \\ \sin t\theta_j & \cos t\theta_j \end{pmatrix} \begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix}
$$

Rotation angles (in radians) for our six tokens with $d_h = 32$, taking $b = 10{,}000$ for illustration, for the fastest, a middle and the slowest pair:

| Token | $t$ | pair $j = 0$ ($\theta = 1$) | pair $j = 8$ ($\theta = 0.01$) | pair $j = 15$ ($\theta = 1.8\times 10^{-4}$) |
|---|---|---|---|---|
| *The* | 0 | 0 | 0 | 0 |
| *cat* | 1 | 1 | 0.01 | $1.8 \times 10^{-4}$ |
| *sat* | 2 | 2 | 0.02 | $3.6 \times 10^{-4}$ |
| *on* | 3 | 3 | 0.03 | $5.3 \times 10^{-4}$ |
| *the* | 4 | 4 | 0.04 | $7.1 \times 10^{-4}$ |
| *mat* | 5 | 5 | 0.05 | $8.9 \times 10^{-4}$ |

Why this encodes *relative* position: the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$. Rotations compose, so their dot product only sees the difference, $(5 - 1)\theta_j = 4\theta_j$. Fast pairs (small $j$) distinguish neighbouring tokens; slow pairs change so little that they track distances of thousands of tokens. Toy check: the pair $(1, 0)$ rotated by 2 radians (pair 0 of *sat*) becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$; its length stays 1.

```python
inv_freq = base ** (-torch.arange(0, 32, 2) / 32)   # theta_j, shape (16,)
angles = torch.arange(T)[:, None] * inv_freq[None, :]     # (T, d_h/2) = (6, 16)
cos, sin = angles.cos(), angles.sin()
def rope(x):                                  # x: (B, n_h, T, d_h)
    x1, x2 = x[..., 0::2], x[..., 1::2]       # the two halves of every pair
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
```

Some layers skip RoPE entirely (NoPE layers, see the diagram notes); they rely on the causal mask alone to know what came before.

#### Step 4. Normalization

**Command A+ (218B-A25B) uses LayerNorm.** Each block has one norm whose output feeds attention and the feed-forward network in parallel. Counting the final norm before the output layer, that is 33 norm layers, each with its own $4{,}096$ learned gains $\gamma$ (135.17k parameters in total).

**Algorithm 3 · LayerNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean: $\mu = \frac{1}{d_{\text{model}}} \sum_i x_i$.
2. Variance: $\sigma^2 = \frac{1}{d_{\text{model}}} \sum_i (x_i - \mu)^2$.
3. Standardize: $\hat x = (x - \mu) / \sqrt{\sigma^2 + \varepsilon}$, where $\varepsilon$ (about $10^{-5}$) prevents division by zero.
4. Learned gain and bias per channel: $y = \gamma \odot \hat x + \beta$.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\mu = 1$; centred $[1,\ -2,\ -1,\ 2]$; $\sigma^2 = (1 + 4 + 1 + 4)/4 = 2.5$; $\sigma = 1.581$; so $\hat x = [0.632,\ -1.265,\ -0.632,\ 1.265]$ (mean 0, variance 1), then $y = \gamma \odot \hat x + \beta$ with $\gamma = 1$, $\beta = 0$ at initialization.

```python
ln = nn.LayerNorm(4096, eps=1e-5)   # gamma and beta, 8192 parameters
y = ln(x)                               # (B, T, d_model) -> (B, T, d_model)
```

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal grouped-query self-attention in Command A+ (218B-A25B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 4{,}096)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{4{,}096 \times 4{,}096}$ and $W_K, W_V \in \mathbb{R}^{4{,}096 \times 256}$. Shapes: $Q$ $(1,\ 6,\ 4{,}096)$, $K$ and $V$ $(1,\ 6,\ 256)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 128,\ 6,\ 32)$, $K$ and $V$ $(1,\ 8,\ 6,\ 32)$ (batch, heads, tokens, head width).
3. **Position.** Apply RoPE (Step 3) to $Q$ and $K$; $V$ is not rotated.
4. **Share key/value heads.** Each of the 8 KV heads serves 16 query heads, so $K$ and $V$ are repeated to $(1,\ 128,\ 6,\ 32)$. Only the 8 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{32} = 5.66$: shape $(1,\ 128,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 128,\ 6,\ 32)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 4{,}096)$ and multiply by $W_O \in \mathbb{R}^{4{,}096 \times 4{,}096}$, giving $(1,\ 6,\ 4{,}096)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 16.78M, $W_K$ and $W_V$ 1.05M each, $W_O$ 16.78M, so 35.65M parameters, or 1.14B over all 32 layers if every layer uses this attention.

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

**Sliding window.** In Command A+ (218B-A25B)'s local layers the mask also hides keys more than $w$ positions back (the diagram does not give the window size $w$): $M_{ts} = -\infty$ unless $t - w < s \le t$. Our 6 tokens all fit, so nothing changes here, but at the end of its 128k-token context a local layer still sees only the last $w$ tokens; the global layers still see everything, and their outputs carry distant information forward.

```python
q = (h_bar @ W_q).view(B, T, 128, 32).transpose(1, 2)    # (1, 128, 6, 32)
k = (h_bar @ W_k).view(B, T, 8, 32).transpose(1, 2)    # (1, 8, 6, 32)
v = (h_bar @ W_v).view(B, T, 8, 32).transpose(1, 2)    # (1, 8, 6, 32)
q, k = rope(q), rope(k)                                  # Step 3
k = k.repeat_interleave(16, dim=1)                        # (1, 128, 6, 32)
v = v.repeat_interleave(16, dim=1)
scores = q @ k.transpose(-2, -1) / 32 ** 0.5              # (1, 128, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
# local layers also mask keys older than the window: s <= t - w
attn = scores.softmax(dim=-1)                              # rows sum to 1
o = (attn @ v).transpose(1, 2).reshape(B, T, 4096)      # (1, 6, 4096)
h = h + o @ W_o                                           # (1, 6, 4096)
```

#### Step 6. Feed-forward network

Each token goes through Command A+ (218B-A25B)'s feed-forward network on its own; tokens do not interact in this step.

Command A+ (218B-A25B) has no dense FFN: every layer uses the mixture of experts below, and each expert is exactly this network with $d_{ff}$ = expert width = 4{,}096.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 4{,}096)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 4{,}096)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 4{,}096)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost of one expert: three matrices of $4{,}096 \times 4{,}096$ = 50.33M parameters per expert, and about $2 \times$ that many multiply-adds per token (100.66M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(4096, 4096, bias=False)   # gate
W3 = nn.Linear(4096, 4096, bias=False)   # up
W2 = nn.Linear(4096, 4096, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 4096) inside, (1, 6, 4096) out
h = h + y
```

**Algorithm 5b · Mixture of experts.** In Command A+ (218B-A25B) the FFN is a mixture of experts. Each MoE layer holds 128 experts of width 4,096.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 128)$.
2. **Select.** Keep the top 8 scores per token: an index tensor of shape $(1,\ 6,\ 8)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small SwiGLU MLP, and sum their outputs with the weights; add the output of the 1 shared expert, which every token uses.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

Cost in Command A+ (218B-A25B): one expert has 50.33M parameters, so one MoE layer stores 6.44B in routed experts, but each token runs only 9 experts (452.98M).

```python
logits = router(h_bar)                          # (1, 6, 128)
weights, idx = logits.softmax(-1).topk(8, dim=-1)   # (1, 6, 8) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
y = y + shared_expert(h_bar)
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Command A+ (218B-A25B) stacks 32 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 4{,}096)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 32
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size='≈262k',
    d_model=4096,
    n_layers=32,
    n_heads=128,
    n_kv_heads=8,
    head_dim=32,
    n_experts=128,
    top_k=8,
    tie_embeddings=True,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h_bar = norm(h)
        h = h + attn(h_bar) + ffn(h_bar)   # parallel block
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 32 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**Weight tying.** Command A+ (218B-A25B) reuses the embedding matrix: $W_U = W_E^{\top}$. The same vector that *represents* a token on the way in *detects* it on the way out, and the model saves about 1.07B parameters.

**Step 8.2 · Probabilities.** A softmax over the vocabulary-sized logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Command A+ (218B-A25B) runs again; the keys and values of earlier tokens stay in the KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 218B parameters, 25B active per token; stored in bf16 (2 bytes each) that is about 406.1 GiB.
- **KV cache:** 65,536 numbers per token over all layers (128.0 KiB in bf16); our 6 tokens use 393,216 numbers, and its full 128k-token context would use 16.0 GiB.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262k and $d_{\text{model}} = 4{,}096$.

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

### 2. Normalization: LayerNorm

LayerNorm centres and rescales each token vector, with a learned gain $\gamma$ and bias $\beta$:

$$
\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \quad \mu = \tfrac{1}{d}\textstyle\sum_i x_i,\; \sigma^2 = \tfrac{1}{d}\textstyle\sum_i (x_i-\mu)^2
$$

where

- $\mathrm{LN}$: LayerNorm (section 2)
- $x$: input vector of the function (a token's hidden state)
- $\gamma$: learned per-channel gain (scale) of the norm
- $\odot$: element-wise (Hadamard) product
- $\mu$: mean of the components of $x$
- $\sigma^2$: variance of the components of $x$
- $\varepsilon$: small constant that avoids division by zero
- $\beta$: learned per-channel bias (shift) of LayerNorm
- $d$: width of the vector being normalized or mixed (here $d_{\text{model}}$)
- $m_i$: output summary of block $i$ ($m_0$ is the embedding)
- $x_i$: the $i$-th component of $x$

**Why this design:** Normalizing each token vector keeps activations at a steady scale as depth grows, so gradients neither explode nor vanish. The learned $\gamma$ and $\beta$ let each channel recover any scale and offset it needs.

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $128$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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
- $i$: index: attention head, vector component or residual branch, depending on the equation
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

**Why this design:** The 128 query heads share 8 key/value heads, 16 query heads per group, so the KV cache stores 8 heads per layer instead of 128 (a 16× saving) while every query head keeps its own attention pattern.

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

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Local layers attend only to the last $w$ tokens, so their cost and KV cache stay constant however long the context gets; with the 16:1 local:global pattern, the global layers carry information across longer distances.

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
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$

**Why this design:** The SiLU gate branch decides, per hidden unit, how much of the up-projection passes through, giving the MLP a learned, input-dependent filter.

### 4b. Mixture of experts

Each MoE layer holds $128$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 4{,}096$. The routed sum and the shared FFN are added and scaled by $\tfrac12$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \tfrac{1}{2}\Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)\Big)
$$

where

- $s_j$: router score of expert $j$
- $W_r$: router weight matrix
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token

**Why this design:** Each token runs 8 of 128 routed experts plus 1 shared expert, so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs. The shared expert handles what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Parallel block: one LN feeds both the attention and the MoE, and both outputs join the residual stream in a single add:

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Attn}\big(\mathrm{LN}(h^{(\ell-1)})\big) + \mathrm{MoE}\big(\mathrm{LN}(h^{(\ell-1)})\big)
$$

where

- $\ell$: layer index

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **24 sliding-window + 8 global GQA/MoE**. With a 16:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 17 = 0$, and the cheaper mixer otherwise.

$$
h^{(32)} = \big(\mathrm{Block}_{32} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 65,536 cached values over all layers, 128 KiB in bf16.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, and a softmax turns them into next-token probabilities:

$$
z = \mathrm{LN}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v}}{\sum_{u} e^{z_u}}
$$

where

- $z$: vector of vocabulary logits
- $L$: number of decoder layers
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $v$: a vocabulary entry
- $u$: summation index over the vocabulary
- $e$: Euler's number (base of the natural exponential)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4/blob/main/config.json)
- [Technical report](https://cohere.com/blog/command-a-plus)
- [Model license](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4/blob/main/README.md)
- [Estimate memory for Command A+ 218B-A25B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=command-a-218b-a25b)

---
Source: [Command A+ (218B-A25B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/command-a-218b-a25b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
