# Llama 3 (8B)

**Meta** · Released 2024-04-18 · #2 of 152 (oldest → newest)

> Reference dense Llama stack used to contrast OLMo 2's normalization and attention choices.

[![Llama 3 (8B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-8b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-8b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8B parameters |
| Context (tokens) | 8,192 |
| License | Llama 3 Community License Agreement |
| Model release date | 2024-04-18 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 32 GQA |
| KV cache / token (bf16) | 128 KiB · Moderate |
| Key detail | Pre-norm baseline; wider than OLMo 2 at a similar scale. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | >15T tokens Pretraining budget for the original April 2024 Llama 3 release. ([Model card](https://huggingface.co/meta-llama/Meta-Llama-3-8B)) |
| Post-training methods | SFT, DPO, RLHF The Instruct variant uses SFT, rejection sampling, PPO, and DPO with preference rankings. These stages apply to the instruct counterpart of the gallery's base configuration. ([Release post](https://ai.meta.com/blog/meta-llama-3/)) |
| AA Intelligence Index v4.3.2 | Total score 4.8 General N/A Scientific 2.5 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 32 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 8 |
| $d_{ff}$ (dense FFN width) | 14,336 |
| $\lvert V\rvert$ (vocabulary) | 128k |
| Context | 8,192 |
| KV cache per token | 65,536 values over all layers (128 KiB in bf16) |

From the architecture diagram:

- RoPE applied inside every attention layer

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>128k × 4,096"]
  subgraph BLK["Decoder block × 32"]
    direction TB
    N1["RMSNorm 1"]
    M1["Grouped-query attention<br/>32 query heads / 8 KV heads<br/>RoPE"]
    N1 --> M1
    A1(("⊕"))
    M1 --> A1
    N2["RMSNorm 2"]
    F1["Feed-forward (SwiGLU)<br/>d_ff = 14,336"]
    N2 --> F1
    A2(("⊕"))
    F1 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 128k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Llama 3 (8B)

*The cat sat on the mat* through Llama 3 (8B), one operation at a time: each step gives Llama 3 (8B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Llama 3 (8B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 4,096 |
| $L$ | number of decoder layers | 32 |
| $\lvert V\rvert$ | vocabulary size | 128,256 |
| $n_h$ | query heads per attention layer | 32 |
| $n_{kv}$ | key/value heads per attention layer | 8 |
| $d_h$ | width of one attention head | 128 (from the KV-cache size) |
| $d_{ff}$ | hidden width of the dense feed-forward network | 14,336 |

#### Step 1. Tokenize the text

**Tokenizer:** Llama 3's tiktoken-based byte-level BPE tokenizer (128,000 regular tokens plus 256 reserved special tokens).

**How its vocabulary was built (byte-level BPE, done once before training):**

1. The training text is pre-split with a regular expression into chunks $c_1, c_2, \dots$ (words with their leading space, numbers, punctuation).
2. Each chunk is written as UTF-8 bytes $b = (b_1, \dots, b_l)$, $b_i \in \{0, \dots, 255\}$; the starting vocabulary is $V_0 = \{0, \dots, 255\}$.
3. For $k = 1, \dots, N$: the most frequent adjacent pair $(p_k, q_k) = \arg\max_{(p,q)} \mathrm{freq}(p, q)$ gets the new id $r_k = 255 + k$, is added to the vocabulary ($V_k = V_{k-1} \cup \{r_k\}$) and is replaced everywhere by $r_k$.
4. With $\lvert V\rvert = 128{,}256$, $N$ is 128{,}000 minus the special tokens. The ordered merge list $\mathcal{M} = ((p_1, q_1) \to r_1, \dots)$ is the tokenizer.

**Encoding our sentence.** Its 22 characters are 22 bytes: `T`=84, `h`=104, `e`=101, `␣`=32, `c`=99, `a`=97, `t`=116, `s`=115, `o`=111, `n`=110, `m`=109. The pre-split gives `The`, `␣cat`, `␣sat`, `␣on`, `␣the`, `␣mat`, and the merges are applied to each chunk in the order they were learned. With a toy merge list $(99, 97) \to 256$, $(256, 116) \to 257$, $(32, 257) \to 258$ (the real list reaches the same result with other ids), `␣cat` goes:

| Step | Merge applied | Sequence |
|---|---|---|
| start | | $[32,\ 99,\ 97,\ 116]$ (`␣` `c` `a` `t`) |
| 1 | $(99, 97) \to 256$ | $[32,\ 256,\ 116]$ (`␣` `ca` `t`) |
| 2 | $(256, 116) \to 257$ | $[32,\ 257]$ (`␣` `cat`) |
| 3 | $(32, 257) \to 258$ | $[258]$ (`␣cat`) |

Every word of the sentence is in the vocabulary as a single piece, so the 22 bytes become $T = 6$ tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Llama 3 also prepends its `<|begin_of_text|>` token, which would make $T = 7$; we leave it out to keep $T = 6$.

```python
ids = tokenizer.encode("The cat sat on the mat")   # 6 integers, each in [0, |V|)
x = torch.tensor([ids])                          # shape (B, T) = (1, 6)
```

#### Step 2. Token embedding

Each id selects one row of Llama 3 (8B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: $128{,}256$ × $4{,}096$ = 525.34M numbers (1,002.0 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 4{,}096)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Llama 3 (8B) the same lookup returns $4{,}096$ numbers per token.

```python
tok_emb = nn.Embedding(128256, 4096)   # W_E: |V| x d_model
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 4096)
```

#### Step 3. Position information

**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer, each query and key vector is rotated by an angle that grows with its position.
- Input: a query or key tensor of shape $(B, n_h, T, d_h)$ = $(1,\ 32,\ 6,\ 128)$.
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

#### Step 4. Normalization

**Llama 3 (8B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 65 norm layers, each with its own $4{,}096$ learned gains $\gamma$ (266.24k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=4096, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal grouped-query self-attention in Llama 3 (8B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 4{,}096)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{4{,}096 \times 4{,}096}$ and $W_K, W_V \in \mathbb{R}^{4{,}096 \times 1{,}024}$. Shapes: $Q$ $(1,\ 6,\ 4{,}096)$, $K$ and $V$ $(1,\ 6,\ 1{,}024)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 32,\ 6,\ 128)$, $K$ and $V$ $(1,\ 8,\ 6,\ 128)$ (batch, heads, tokens, head width).
3. **Position.** Apply RoPE (Step 3) to $Q$ and $K$; $V$ is not rotated.
4. **Share key/value heads.** Each of the 8 KV heads serves 4 query heads, so $K$ and $V$ are repeated to $(1,\ 32,\ 6,\ 128)$. Only the 8 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{128} = 11.31$: shape $(1,\ 32,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 32,\ 6,\ 128)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 4{,}096)$ and multiply by $W_O \in \mathbb{R}^{4{,}096 \times 4{,}096}$, giving $(1,\ 6,\ 4{,}096)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 16.78M, $W_K$ and $W_V$ 4.19M each, $W_O$ 16.78M, so 41.94M parameters, or 1.34B over all 32 layers if every layer uses this attention.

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

```python
q = (h_bar @ W_q).view(B, T, 32, 128).transpose(1, 2)    # (1, 32, 6, 128)
k = (h_bar @ W_k).view(B, T, 8, 128).transpose(1, 2)    # (1, 8, 6, 128)
v = (h_bar @ W_v).view(B, T, 8, 128).transpose(1, 2)    # (1, 8, 6, 128)
q, k = rope(q), rope(k)                                  # Step 3
k = k.repeat_interleave(4, dim=1)                        # (1, 32, 6, 128)
v = v.repeat_interleave(4, dim=1)
scores = q @ k.transpose(-2, -1) / 128 ** 0.5              # (1, 32, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
attn = scores.softmax(dim=-1)                              # rows sum to 1
o = (attn @ v).transpose(1, 2).reshape(B, T, 4096)      # (1, 6, 4096)
h = h + o @ W_o                                           # (1, 6, 4096)
```

#### Step 6. Feed-forward network

Each token goes through Llama 3 (8B)'s feed-forward network on its own; tokens do not interact in this step.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 4{,}096)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 14{,}336)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 4{,}096)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost: three matrices of $4{,}096 \times 14{,}336$ = 176.16M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (352.32M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(4096, 14336, bias=False)   # gate
W3 = nn.Linear(4096, 14336, bias=False)   # up
W2 = nn.Linear(14336, 4096, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 14336) inside, (1, 6, 4096) out
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Llama 3 (8B) stacks 32 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 4{,}096)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 32
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size=128256,
    d_model=4096,
    n_layers=32,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    d_ff=14336,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + attn(norm1(h))      # pre-norm, Step 5
        h = h + ffn(norm2(h))       # Step 6
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 32 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1,\ 6,\ 128{,}256)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Llama 3 (8B) has a separate output matrix with 525.34M more parameters, so input and output token vectors can differ.

**Step 8.2 · Probabilities.** A softmax over the $128{,}256$ logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by undoing the BPE merges of Step 1 (each id expands into its pair until only bytes remain, then UTF-8), so $258 \to (32, 257) \to (32, 256, 116) \to (32, 99, 97, 116) =$ `␣cat`. It is appended to the input and Llama 3 (8B) runs again; the keys and values of earlier tokens stay in the KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, 128256)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 8B parameters; stored in bf16 (2 bytes each) that is about 14.9 GiB.
- **KV cache:** 65,536 numbers per token over all layers (128.0 KiB in bf16); our 6 tokens use 393,216 numbers, and its full 8,192-token context would use 1.0 GiB.
- **Training compute:** using $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 8B$ parameters and $D = 15T$ tokens give $C \approx 7.20 \times 10^{23}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 128k and $d_{\text{model}} = 4{,}096$.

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

**Why this design:** RMSNorm only rescales: there is no mean subtraction and no bias, so it is cheap per token while still resetting the size of every vector before each sublayer reads it.

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $32$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

**Why this design:** The 32 query heads share 8 key/value heads, 4 query heads per group, so the KV cache stores 8 heads per layer instead of 32 (a 4× saving) while every query head keeps its own attention pattern.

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

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 4{,}096$, $d_{ff} = 14{,}336$. In formula form:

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

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\ell$: layer index
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **32 GQA**.

$$
h^{(32)} = \big(\mathrm{Block}_{32} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 65,536 cached values over all layers, 128 KiB in bf16.

Every layer caches one key and one value vector per KV head:

$$
2 \cdot L \cdot n_{kv} \cdot d_h = 2 \cdot 32 \cdot 8 \cdot 128 = 65{,}536
$$

where

- $L$: number of decoder layers
- $n_{kv}$: number of key/value heads

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, and a softmax turns them into next-token probabilities:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v}}{\sum_{u} e^{z_u}}
$$

where

- $z$: vector of vocabulary logits
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $v$: a vocabulary entry
- $u$: summation index over the vocabulary
- $e$: Euler's number (base of the natural exponential)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A723-olmo-2-summary)
- [Model configuration](https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2407.21783)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama)
- [Model license](https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/main/LICENSE)
- [Estimate memory for Llama 3 8B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=llama-3-8b)

---
Source: [Llama 3 (8B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/llama-3-8b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
