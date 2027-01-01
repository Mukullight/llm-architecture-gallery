# Olmicro (2.7B)

**Ai2** · Released 2026-11-30 · #135 of 152 (oldest → newest)

> Ai2's Olmicro base model repeats a block of four Gated DeltaNet layers followed by one full-attention layer. Each of its 30 layers has a dense SwiGLU feed-forward network.

[![Olmicro (2.7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmicro-2-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmicro-2-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.69B parameters (2.53B non-embedding) |
| Context (tokens) | 65,536 |
| Vocabulary | 100,352 |
| License | Apache License 2.0 |
| Model release date | 2026-11-30 |
| Decoder type | Dense hybrid |
| Attention | Gated DeltaNet and gated GQA with 16 query heads and 8 KV heads |
| Layer mix | 24 Gated DeltaNet + 6 full GQA |
| KV cache / token (bf16) | 24 KiB · Very low |
| Key detail | Olmicro uses no positional encoding, even during pretraining. In every layer, RMSNorm appears before and after both the token mixer and the feed-forward network. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 5.07T Dolma 3 tokens Ai2 pretrained Olmicro at an 8,192-token context length. Mid-training added 100B tokens, and a final 100B tokens extended the context to 65,536, for 5.27T tokens in total. ([Ai2 model card, training stages](https://huggingface.co/allenai/olmicro-2.7b-base#training)) |
| Post-training methods | None (base model) Ai2 released the base checkpoint from the end of long-context training. ([Ai2 model card, checkpoints](https://huggingface.co/allenai/olmicro-2.7b-base#checkpoints)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 1,536 |
| $L$ (decoder layers) | 30 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| $\lvert V\rvert$ (vocabulary) | 100,352 |
| Context | 65,536 |
| KV cache per token | 12,288 values over all layers (24 KiB in bf16) |

From the architecture diagram:

- 4:1 pattern: layers 1-4 Gated DeltaNet + SwiGLU, layer 5 gated GQA + SwiGLU, 6 repeats (24 recurrent, 6 full attention); no positional encoding anywhere
- Gated GQA: 16 query heads, 8 KV heads, head dim 128, per-head Q/K RMSNorm, sigmoid output gate
- Gated DeltaNet: 16 heads, Q/K dim 128, V dim 256, conv kernel 4 with SiLU, per-head Q/K L2 norm, SiLU output gate
- Embedding RMSNorm; sandwich norm (pre and post RMSNorm) around each sublayer; dense SwiGLU width 12,288

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>100,352 × 1,536"]
  EMB --> EN["RMSNorm"]
  subgraph BLK["Decoder block × 30"]
    direction TB
    N1["Pre-RMSNorm 1"]
    M1a["Gated DeltaNet"]
    N1 -- "4 of every 5 layers" --> M1a
    M1b["Gated grouped-query attention<br/>16 query heads / 8 KV heads<br/>QK-Norm, NoPE"]
    N1 -- "every 5th layer" --> M1b
    P1["Post-RMSNorm 1"]
    M1a --> P1
    M1b --> P1
    A1(("⊕"))
    P1 --> A1
    N2["Pre-RMSNorm 2"]
    F1["Feed-forward (SwiGLU)<br/>d_ff = 12,288"]
    N2 --> F1
    P2["Post-RMSNorm 2"]
    F1 --> P2
    A2(("⊕"))
    P2 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EN --> N1
  EN -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 100,352 logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Olmicro (2.7B)

*The cat sat on the mat* through Olmicro (2.7B), one operation at a time: each step gives Olmicro (2.7B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Olmicro (2.7B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 1,536 |
| $L$ | number of decoder layers | 30 |
| $\lvert V\rvert$ | vocabulary size | 100,352 |
| $n_h$ | query heads per attention layer | 16 |
| $n_{kv}$ | key/value heads per attention layer | 8 |
| $d_h$ | width of one attention head | 128 |
| $d_{ff}$ | hidden width of the dense feed-forward network | 12,288 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Olmicro (2.7B)'s vocabulary size ($100{,}352$ entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Olmicro (2.7B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: $100{,}352$ × $1{,}536$ = 154.14M numbers (294.0 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 1{,}536)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Olmicro (2.7B) the same lookup returns $1{,}536$ numbers per token.

```python
tok_emb = nn.Embedding(100352, 1536)   # W_E: |V| x d_model
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 1536)
h = embed_norm(h)                       # extra norm right after the embedding
```

#### Step 3. Position information

**No explicit positions (NoPE).** Nothing is added or rotated. The causal mask (Step 5) still breaks the symmetry: *cat* can only see *The* and itself while *mat* sees all six tokens, and the network learns to infer position from that.

The recurrent layers (Gated DeltaNet) need no position signal at all: they process tokens strictly in order, so order is built into their state.

#### Step 4. Normalization

**Olmicro (2.7B) uses RMSNorm.** Each sublayer is wrapped on both sides: one norm on its input and one on its output before the residual add (sandwich norm). Counting the final norm before the output layer, that is 121 norm layers, each with its own $1{,}536$ learned gains $\gamma$ (185.86k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=1536, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector (128 numbers each) before the dot product. It caps how large attention scores can get and keeps training stable.

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal grouped-query self-attention in Olmicro (2.7B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 1{,}536)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{1{,}536 \times 2{,}048}$ and $W_K, W_V \in \mathbb{R}^{1{,}536 \times 1{,}024}$. Shapes: $Q$ $(1,\ 6,\ 2{,}048)$, $K$ and $V$ $(1,\ 6,\ 1{,}024)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 16,\ 6,\ 128)$, $K$ and $V$ $(1,\ 8,\ 6,\ 128)$ (batch, heads, tokens, head width).
3. **Normalize.** Apply QK-Norm to every query and key head.
4. **Share key/value heads.** Each of the 8 KV heads serves 2 query heads, so $K$ and $V$ are repeated to $(1,\ 16,\ 6,\ 128)$. Only the 8 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{128} = 11.31$: shape $(1,\ 16,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 16,\ 6,\ 128)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 2{,}048)$ and multiply by $W_O \in \mathbb{R}^{2{,}048 \times 1{,}536}$, giving $(1,\ 6,\ 1{,}536)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 3.15M, $W_K$ and $W_V$ 1.57M each, $W_O$ 3.15M, so 9.44M parameters.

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

**Output gate.** Before step 9 each head's output is multiplied element-wise by $\sigma(\bar h W_G)$, a sigmoid gate computed from the token, so a head can switch itself off for that token.

```python
q = (h_bar @ W_q).view(B, T, 16, 128).transpose(1, 2)    # (1, 16, 6, 128)
k = (h_bar @ W_k).view(B, T, 8, 128).transpose(1, 2)    # (1, 8, 6, 128)
v = (h_bar @ W_v).view(B, T, 8, 128).transpose(1, 2)    # (1, 8, 6, 128)
q, k = q_norm(q), k_norm(k)                              # QK-Norm per head
k = k.repeat_interleave(2, dim=1)                        # (1, 16, 6, 128)
v = v.repeat_interleave(2, dim=1)
scores = q @ k.transpose(-2, -1) / 128 ** 0.5              # (1, 16, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
attn = scores.softmax(dim=-1)                              # rows sum to 1
o = (attn @ v).transpose(1, 2).reshape(B, T, 2048)      # (1, 6, 2048)
h = h + o @ W_o                                           # (1, 6, 1536)
```

Its Gated DeltaNet layers replace attention with a recurrent memory. For each head they keep a state matrix $S_t$ of fixed size $d_k \times d_v$ and, token by token:
1. compute a key $k_t$, value $v_t$, query $q_t$ and gates from the token (shapes $(1, d_k)$, $(1, d_v)$, $(1, d_k)$);
2. update the state: decay it with a gate $\alpha_t \in (0, 1)$, then write the new association, $S_t = \alpha_t S_{t-1} + \text{(write of } k_t, v_t)$; in the delta-rule variants the write first erases what was stored under $k_t$: $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^{\top}) + \beta_t k_t v_t^{\top}$;
3. read the output $o_t = S_t^{\top} q_t$, gate it and project it back to $d_{\text{model}}$.

For our sentence: *The* writes into an empty state, *cat* reads what *The* wrote and adds itself, and so on to *mat*. The state has the same size after 6 tokens as after 65,536 (the full context), so these layers need no growing KV cache.

Layers alternate in a 4:1 ratio: 4 recurrent layers for every 1 attention layer.

#### Step 6. Feed-forward network

Each token goes through Olmicro (2.7B)'s feed-forward network on its own; tokens do not interact in this step.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 1{,}536)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 12{,}288)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 1{,}536)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost: three matrices of $1{,}536 \times 12{,}288$ = 56.62M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (113.25M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(1536, 12288, bias=False)   # gate
W3 = nn.Linear(1536, 12288, bias=False)   # up
W2 = nn.Linear(12288, 1536, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 12288) inside, (1, 6, 1536) out
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, the mixer of Step 5 (attention or recurrent), add; normalize, feed-forward, add. Olmicro (2.7B) stacks 30 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 1{,}536)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 30
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size=100352,
    d_model=1536,
    n_layers=30,
    n_heads=16,
    n_kv_heads=8,
    head_dim=128,
    d_ff=12288,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + post_norm1(attn(pre_norm1(h)))   # sandwich norm
        h = h + post_norm2(ffn(pre_norm2(h)))
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 30 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1,\ 6,\ 100{,}352)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Olmicro (2.7B) has a separate output matrix with 154.14M more parameters, so input and output token vectors can differ.

**Step 8.2 · Probabilities.** A softmax over the $100{,}352$ logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Olmicro (2.7B) runs again; the recurrent layers carry their state forward and the attention layers keep their KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, 100352)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 2.69B parameters; stored in bf16 (2 bytes each) that is about 5.0 GiB.
- **KV cache:** 12,288 numbers per token over all layers (24.0 KiB in bf16); our 6 tokens use 73,728 numbers, and its full 65,536-token context would use 1.5 GiB.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 100,352 and $d_{\text{model}} = 1{,}536$. The embedding then passes through a RMSNorm before the first block:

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

### 3. Token mixers

Olmicro (2.7B) interleaves softmax attention with linear-time mixers: *Gated DeltaNet and gated GQA with 16 query heads and 8 KV heads*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

**Why this design:** The 16 query heads share 8 key/value heads, 2 query heads per group, so the KV cache stores 8 heads per layer instead of 16 (a 2× saving) while every query head keeps its own attention pattern.

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

**Why this design:** Without explicit positions, the causal mask alone still tells a token what came before it. Dropping positional signals can help a model generalize to contexts longer than it was trained on.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

where

- $q$: query vector of one head
- $k$: key vector of one head

**Why this design:** Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable.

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

#### Token mixer: Gated DeltaNet (linear attention with the delta rule)

A $d_k \times d_v$ state matrix replaces the KV cache. The delta rule overwrites the value stored at key $k_t$, with strength $\beta_t$, and a gate $\alpha_t$ decays old memory:

$$
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^{\top}\big) + \beta_t\, v_t k_t^{\top},\qquad o_t = S_t\, q_t
$$

$$
\alpha_t, \beta_t \in (0,1),\quad \lVert q_t\rVert = \lVert k_t\rVert = 1,\qquad \mathrm{out}_t = \big(\mathrm{RMSNorm}(o_t) \odot \mathrm{SiLU}(g_t)\big)W^O
$$

where

- $S_t$: recurrent state matrix ($d_k \times d_v$) that replaces the KV cache
- $\alpha_t$: decay gate: how much old memory survives
- $a_t$: data-dependent decay of the state, between 0 and 1
- $I$: identity matrix
- $\beta_t$: write strength of the delta-rule update
- $k_t$: key of token $t$ (where to write in the state)
- $v_t$: value vector of token $t$
- $o_t$: attention (or memory read-out) output of token $t$
- $q_t$: query of token $t$ (what to read from the state)
- $\lVert\cdot\rVert$: Euclidean length of a vector
- $\mathrm{out}$: the sublayer's output
- $\mathrm{SiLU}$: sigmoid-weighted linear unit, $\chi\,\sigma(\chi)$
- $g_t$: output gate computed from the token

**Why this design:** Plain linear attention only adds to its memory, so it fills up with noise. The delta rule first removes what is stored at key $k_t$, then writes the new value, and the decay gate forgets old content, so the fixed-size state behaves like an editable memory.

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
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $k_c$: convolution kernel length
- $w_j$: convolution kernel weights (one per lag $j$)

**Why this design:** A convolution over the last few tokens gives cheap local context (like n-gram features), which frees attention layers to focus on long-range structure.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 1{,}536$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$
- $\chi$: argument of the activation function

**Why this design:** The SiLU gate branch decides, per hidden unit, how much of the up-projection passes through, giving the MLP a learned, input-dependent filter.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{FFN}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\ell$: layer index
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **24 Gated DeltaNet + 6 full GQA**. With a 4:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 5 = 0$, and the linear-time mixer otherwise.

$$
h^{(30)} = \big(\mathrm{Block}_{30} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 12,288 cached values over all layers, 24 KiB in bf16.

Only the six full-attention layers grow the KV cache. Each stores a key and a value with 128 elements for each of its eight KV heads. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/allenai/olmicro-2.7b-base/blob/main/config.json)
- [Technical report](https://allenai.org/papers/olmicro)
- [Model license](https://huggingface.co/allenai/olmicro-2.7b-base#license)
- [Estimate memory for Olmicro 2.7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olmicro-2-7b)

---
Source: [Olmicro (2.7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
