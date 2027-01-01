# Tiny Aya (3.35B)

**Cohere** · Released 2026-02-13 · #47 of 152 (oldest → newest)

> Compact multilingual model from Cohere with a rare parallel transformer block.

[![Tiny Aya (3.35B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tiny-aya-3-35b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tiny-aya-3-35b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3.35B parameters |
| Context (tokens) | 8,192 |
| License | Creative Commons Attribution-NonCommercial 4.0 |
| Model release date | 2026-02-13 |
| Decoder type | Dense |
| Attention | GQA with 3:1 sliding-window attention |
| Layer mix | 27 sliding-window + 9 global |
| KV cache / token (bf16) | 72 KiB · Low |
| Key detail | Runs attention and the MLP in parallel while mixing RoPE with NoPE. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6T tokens Pretraining budget for Tiny Aya Base. ([Technical report](https://arxiv.org/html/2603.11510v1)) |
| Post-training methods | SFT, Preference tuning, Model merging Global and regional variants add SFT; Global adds minimal preference tuning, and regional releases merge checkpoints. Tiny Aya Base precedes these stages. ([Technical report](https://arxiv.org/html/2603.11510v1)) |
| AA Intelligence Index v4.3.2 | Total score 4.8 General N/A Scientific 2.6 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 36 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 4 |
| $d_{ff}$ (dense FFN width) | 11,008 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 8,192 |
| Embedding / output | tied |
| KV cache per token | 36,864 values over all layers (72 KiB in bf16) |

From the architecture diagram:

- Parallel block: one LayerNorm feeds both attention and the FFN, and both outputs are added to the residual together
- LayerNorm (not RMSNorm) in the blocks and before the tied output layer
- GQA and sliding-window attention in a 3:1 ratio; RoPE in local layers, NoPE in global layers

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>262k × 2,048"]
  subgraph BLK["Decoder block × 36"]
    direction TB
    N1["LayerNorm"] --> M1["Grouped-query attention<br/>16 query heads / 4 KV heads<br/>RoPE / NoPE<br/>local (sliding window) + global layers"]
    N1 --> F1["Feed-forward (SwiGLU)<br/>d_ff = 11,008"]
    M1 --> A1(("⊕"))
    F1 --> A1
  end
  EMB --> N1
  EMB -. residual .-> A1
  A1 --> FN["Final LayerNorm"]
  FN --> OUT["Linear output layer (tied to embedding)<br/>→ 262k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Tiny Aya (3.35B)

*The cat sat on the mat* through Tiny Aya (3.35B), one operation at a time: each step gives Tiny Aya (3.35B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Tiny Aya (3.35B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 2,048 |
| $L$ | number of decoder layers | 36 |
| $\lvert V\rvert$ | vocabulary size | ≈ 262k |
| $n_h$ | query heads per attention layer | 16 |
| $n_{kv}$ | key/value heads per attention layer | 4 |
| $d_h$ | width of one attention head | 128 (assumed $d_{\text{model}}/n_h$; the diagram does not give it) |
| $d_{ff}$ | hidden width of the dense feed-forward network | 11,008 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Tiny Aya (3.35B)'s vocabulary size (about 262k entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Tiny Aya (3.35B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 262k × $2{,}048$ = about 536.58M numbers (1,023.4 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 2{,}048)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Tiny Aya (3.35B) the same lookup returns $2{,}048$ numbers per token.

```python
tok_emb = nn.Embedding(V, 2048)   # W_E: |V| x d_model, V ≈ 262k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 2048)
```

#### Step 3. Position information

**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer, each query and key vector is rotated by an angle that grows with its position.
- Input: a query or key tensor of shape $(B, n_h, T, d_h)$ = $(1,\ 16,\ 6,\ 128)$.
- Split each head vector into $64$ pairs of numbers $(x_{2j}, x_{2j+1})$.
- Pair $j$ has frequency $\theta_j = b^{-2j/d_h}$, where $b$ is the model's RoPE base (a hyperparameter not shown in the diagram).
- Rotate pair $j$ of the token at position $t$ by the angle $t\,\theta_j$:

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos t\theta_j & -\sin t\theta_j \\ \sin t\theta_j & \cos t\theta_j \end{pmatrix} \begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix}
$$

Rotation angles (in radians) for our six tokens with $d_h = 128$, taking $b = 10{,}000$ for illustration, for the fastest, a middle and the slowest pair:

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

Some layers skip RoPE entirely (NoPE layers, see the diagram notes); they rely on the causal mask alone to know what came before.

#### Step 4. Normalization

**Tiny Aya (3.35B) uses LayerNorm.** Each block has one norm whose output feeds attention and the feed-forward network in parallel. Counting the final norm before the output layer, that is 37 norm layers, each with its own $2{,}048$ learned gains $\gamma$ (75.78k parameters in total).

**Algorithm 3 · LayerNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean: $\mu = \frac{1}{d_{\text{model}}} \sum_i x_i$.
2. Variance: $\sigma^2 = \frac{1}{d_{\text{model}}} \sum_i (x_i - \mu)^2$.
3. Standardize: $\hat x = (x - \mu) / \sqrt{\sigma^2 + \varepsilon}$, where $\varepsilon$ (about $10^{-5}$) prevents division by zero.
4. Learned gain and bias per channel: $y = \gamma \odot \hat x + \beta$.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\mu = 1$; centred $[1,\ -2,\ -1,\ 2]$; $\sigma^2 = (1 + 4 + 1 + 4)/4 = 2.5$; $\sigma = 1.581$; so $\hat x = [0.632,\ -1.265,\ -0.632,\ 1.265]$ (mean 0, variance 1), then $y = \gamma \odot \hat x + \beta$ with $\gamma = 1$, $\beta = 0$ at initialization.

```python
ln = nn.LayerNorm(2048, eps=1e-5)   # gamma and beta, 4096 parameters
y = ln(x)                               # (B, T, d_model) -> (B, T, d_model)
```

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal grouped-query self-attention in Tiny Aya (3.35B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 2{,}048)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{2{,}048 \times 2{,}048}$ and $W_K, W_V \in \mathbb{R}^{2{,}048 \times 512}$. Shapes: $Q$ $(1,\ 6,\ 2{,}048)$, $K$ and $V$ $(1,\ 6,\ 512)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 16,\ 6,\ 128)$, $K$ and $V$ $(1,\ 4,\ 6,\ 128)$ (batch, heads, tokens, head width).
3. **Position.** Apply RoPE (Step 3) to $Q$ and $K$; $V$ is not rotated.
4. **Share key/value heads.** Each of the 4 KV heads serves 4 query heads, so $K$ and $V$ are repeated to $(1,\ 16,\ 6,\ 128)$. Only the 4 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{128} = 11.31$: shape $(1,\ 16,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 16,\ 6,\ 128)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 2{,}048)$ and multiply by $W_O \in \mathbb{R}^{2{,}048 \times 2{,}048}$, giving $(1,\ 6,\ 2{,}048)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 4.19M, $W_K$ and $W_V$ 1.05M each, $W_O$ 4.19M, so 10.49M parameters, or 377.49M over all 36 layers if every layer uses this attention.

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

**Sliding window.** In Tiny Aya (3.35B)'s local layers the mask also hides keys more than $w$ positions back (the diagram does not give the window size $w$): $M_{ts} = -\infty$ unless $t - w < s \le t$. Our 6 tokens all fit, so nothing changes here, but at the end of its 8,192-token context a local layer still sees only the last $w$ tokens; the global layers still see everything, and their outputs carry distant information forward.

```python
q = (h_bar @ W_q).view(B, T, 16, 128).transpose(1, 2)    # (1, 16, 6, 128)
k = (h_bar @ W_k).view(B, T, 4, 128).transpose(1, 2)    # (1, 4, 6, 128)
v = (h_bar @ W_v).view(B, T, 4, 128).transpose(1, 2)    # (1, 4, 6, 128)
q, k = rope(q), rope(k)                                  # Step 3
k = k.repeat_interleave(4, dim=1)                        # (1, 16, 6, 128)
v = v.repeat_interleave(4, dim=1)
scores = q @ k.transpose(-2, -1) / 128 ** 0.5              # (1, 16, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
# local layers also mask keys older than the window: s <= t - w
attn = scores.softmax(dim=-1)                              # rows sum to 1
o = (attn @ v).transpose(1, 2).reshape(B, T, 2048)      # (1, 6, 2048)
h = h + o @ W_o                                           # (1, 6, 2048)
```

#### Step 6. Feed-forward network

Each token goes through Tiny Aya (3.35B)'s feed-forward network on its own; tokens do not interact in this step.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 2{,}048)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 11{,}008)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 2{,}048)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost: three matrices of $2{,}048 \times 11{,}008$ = 67.63M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (135.27M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(2048, 11008, bias=False)   # gate
W3 = nn.Linear(2048, 11008, bias=False)   # up
W2 = nn.Linear(11008, 2048, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 11008) inside, (1, 6, 2048) out
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Tiny Aya (3.35B) stacks 36 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 2{,}048)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 36
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size='≈262k',
    d_model=2048,
    n_layers=36,
    n_heads=16,
    n_kv_heads=4,
    head_dim=128,
    d_ff=11008,
    tie_embeddings=True,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h_bar = norm(h)
        h = h + attn(h_bar) + ffn(h_bar)   # parallel block
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 36 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**Weight tying.** Tiny Aya (3.35B) reuses the embedding matrix: $W_U = W_E^{\top}$. The same vector that *represents* a token on the way in *detects* it on the way out, and the model saves about 536.58M parameters.

**Step 8.2 · Probabilities.** A softmax over the vocabulary-sized logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Tiny Aya (3.35B) runs again; the keys and values of earlier tokens stay in the KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 3.35B parameters; stored in bf16 (2 bytes each) that is about 6.2 GiB.
- **KV cache:** 36,864 numbers per token over all layers (72.0 KiB in bf16); our 6 tokens use 221,184 numbers, and its full 8,192-token context would use 576.0 MiB.
- **Training compute:** using $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 3.35B$ parameters and $D = 6T$ tokens give $C \approx 1.21 \times 10^{23}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262k and $d_{\text{model}} = 2{,}048$.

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

Query heads share key/value heads in groups: $16$ query heads map onto $4$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

**Why this design:** The 16 query heads share 4 key/value heads, 4 query heads per group, so the KV cache stores 4 heads per layer instead of 16 (a 4× saving) while every query head keeps its own attention pattern.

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

In a 3:1 pattern, 3 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Local layers attend only to the last $w$ tokens, so their cost and KV cache stay constant however long the context gets; with the 3:1 local:global pattern, the global layers carry information across longer distances.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}048$, $d_{ff} = 11{,}008$. In formula form:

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

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Parallel block: one LN feeds both the attention and the FFN, and both outputs join the residual stream in a single add:

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Attn}\big(\mathrm{LN}(h^{(\ell-1)})\big) + \mathrm{FFN}\big(\mathrm{LN}(h^{(\ell-1)})\big)
$$

where

- $\ell$: layer index

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **27 sliding-window + 9 global**. With a 3:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 4 = 0$, and the cheaper mixer otherwise.

$$
h^{(36)} = \big(\mathrm{Block}_{36} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 36,864 cached values over all layers, 72 KiB in bf16.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A710-tiny-aya-a-335b-model-with-strong-multilingual-support)
- [Model configuration](https://huggingface.co/CohereLabs/tiny-aya-base/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2603.11510)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/15_tiny-aya)
- [Model license](https://huggingface.co/CohereLabs/tiny-aya-base/blob/main/README.md)
- [Estimate memory for Tiny Aya 3.35B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tiny-aya-3-35b)

---
Source: [Tiny Aya (3.35B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tiny-aya-3-35b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
