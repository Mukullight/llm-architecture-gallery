# Dory2.0 (4B)

**NVIDIA** · Released 2026-12-22 · #148 of 152 (oldest → newest)

> Dory2.0 has 52 layers, and you can run the middle 24 layers one to four times per request. With two passes, for example, a token goes through 14 + 24 + 24 + 14 = 76 layers.

[![Dory2.0 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 131,072 (~131k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-12-22 |
| Decoder type | Dense hybrid |
| Attention | Gated DeltaProduct (3 Householder updates per token) and full GQA (24 query heads, 8 KV heads) |
| Layer mix | 23 Gated DeltaProduct layers + 6 GQA layers + 23 ReLU² feed-forward layers |
| KV cache / token (bf16) | 36 KiB (two passes, separate caches) · Low |
| Key detail | Each pass adds back the output of the 14 input layers. Rank-256 adapters tell the model which pass it’s on and how many passes you requested. |
| Implementation note | With a separate KV cache for each pass, the six attention layers use 24, 36, 48, or 60 KiB per token in bf16 for one, two, three, or four passes. Keeping only the last pass’s keys and values reduces this to 24 KiB in all four cases. ([Dory 2.0 KV cache options](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#reducing-the-kv-cache-memory-overhead)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 7T tokens + 50B context-extension tokens NVIDIA trained Dory2.0 with one pass for the first 3.5T tokens and varied the number of passes for the next 3.5T. NVIDIA then used another 50B tokens to extend the context length from 8K to 256K. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/), [Dory 2.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)) |
| Post-training methods | SFT, RLVR, Distillation After supervised finetuning and 200 steps of GRPO with verifiable rewards, NVIDIA used Dory2.0 as its own teacher. For example, the model running four passes taught the model running three. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 52 |
| $n_h$ (query heads) | 24 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| $\lvert V\rvert$ (vocabulary) | 131k |
| Context | 262,144 |
| KV cache per token | 18,432 values over all layers (36 KiB in bf16) |

From the architecture diagram:

- Looped stack: a 14-layer input block (6 GDP + 2 GQA + 6 FFN), then the same 24 middle layers for 1 to 4 passes, then a 14-layer output block (6 GDP + 1 GQA + 7 FFN); 52 distinct layers, 76 applications at 2 passes
- Each layer is a single sublayer (FFN, Gated DeltaProduct or GQA) with a residual add; middle layers: 10 FFN, 11 GDP, 3 GQA; totals 23 GDP, 6 GQA, 23 FFN
- Before each middle layer, RMSNorm + loop conditioning reads the loop index and pass count through a rank-256 adapter; input reinjection (state + input) before each pass and an adaptive delta update after
- GQA: 24 Q heads, 8 KV heads (group size 3), head dim 128; GDP: 3 Householder updates, 8 key heads of width 64, 96 value heads of width 32; FFN: ReLU² with width 12,288

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>131k × 3,072"]
  subgraph BLK["Block × 52, 1–4 passes"]
    direction TB
    N1["RMSNorm + loop conditioning"] --> S1["One sublayer per layer:<br/>FFN / Gated DeltaProduct / GQA"]
    S1 --> A1(("⊕"))
    X1["Gated DeltaProduct or Grouped-query attention"] -.- S1
    X2["Feed-forward (ReLU² MLP)<br/>d_ff = 12,288"] -.- S1
  end
  EMB --> N1
  EMB -. residual .-> A1
  A1 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 131k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Dory2.0 (4B)

*The cat sat on the mat* through Dory2.0 (4B), one operation at a time: each step gives Dory2.0 (4B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Dory2.0 (4B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 3,072 |
| $L$ | number of decoder layers | 52 |
| $\lvert V\rvert$ | vocabulary size | ≈ 131k |
| $n_h$ | query heads per attention layer | 24 |
| $n_{kv}$ | key/value heads per attention layer | 8 |
| $d_h$ | width of one attention head | 128 |
| $d_{ff}$ | hidden width of the dense feed-forward network | 12,288 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Dory2.0 (4B)'s vocabulary size (about 131k entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Dory2.0 (4B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 131k × $3{,}072$ = about 402.43M numbers (767.6 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 3{,}072)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Dory2.0 (4B) the same lookup returns $3{,}072$ numbers per token.

```python
tok_emb = nn.Embedding(V, 3072)   # W_E: |V| x d_model, V ≈ 131k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 3072)
```

#### Step 3. Position information

**No explicit positions (NoPE).** Nothing is added or rotated. The causal mask (Step 5) still breaks the symmetry: *cat* can only see *The* and itself while *mat* sees all six tokens, and the network learns to infer position from that.

The recurrent layers (Gated DeltaProduct) need no position signal at all: they process tokens strictly in order, so order is built into their state.

#### Step 4. Normalization

**Dory2.0 (4B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 105 norm layers, each with its own $3{,}072$ learned gains $\gamma$ (322.56k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=3072, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal grouped-query self-attention in Dory2.0 (4B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 3{,}072)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{3{,}072 \times 3{,}072}$ and $W_K, W_V \in \mathbb{R}^{3{,}072 \times 1{,}024}$. Shapes: $Q$ $(1,\ 6,\ 3{,}072)$, $K$ and $V$ $(1,\ 6,\ 1{,}024)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 24,\ 6,\ 128)$, $K$ and $V$ $(1,\ 8,\ 6,\ 128)$ (batch, heads, tokens, head width).
3. **Position.** No position signal is applied; order comes only from the causal mask in step 6.
4. **Share key/value heads.** Each of the 8 KV heads serves 3 query heads, so $K$ and $V$ are repeated to $(1,\ 24,\ 6,\ 128)$. Only the 8 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{128} = 11.31$: shape $(1,\ 24,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 24,\ 6,\ 128)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 3{,}072)$ and multiply by $W_O \in \mathbb{R}^{3{,}072 \times 3{,}072}$, giving $(1,\ 6,\ 3{,}072)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 9.44M, $W_K$ and $W_V$ 3.15M each, $W_O$ 9.44M, so 25.17M parameters.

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
q = (h_bar @ W_q).view(B, T, 24, 128).transpose(1, 2)    # (1, 24, 6, 128)
k = (h_bar @ W_k).view(B, T, 8, 128).transpose(1, 2)    # (1, 8, 6, 128)
v = (h_bar @ W_v).view(B, T, 8, 128).transpose(1, 2)    # (1, 8, 6, 128)
k = k.repeat_interleave(3, dim=1)                        # (1, 24, 6, 128)
v = v.repeat_interleave(3, dim=1)
scores = q @ k.transpose(-2, -1) / 128 ** 0.5              # (1, 24, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
attn = scores.softmax(dim=-1)                              # rows sum to 1
o = (attn @ v).transpose(1, 2).reshape(B, T, 3072)      # (1, 6, 3072)
h = h + o @ W_o                                           # (1, 6, 3072)
```

Its Gated DeltaProduct layers replace attention with a recurrent memory. For each head they keep a state matrix $S_t$ of fixed size $d_k \times d_v$ and, token by token:
1. compute a key $k_t$, value $v_t$, query $q_t$ and gates from the token (shapes $(1, d_k)$, $(1, d_v)$, $(1, d_k)$);
2. update the state: decay it with a gate $\alpha_t \in (0, 1)$, then write the new association, $S_t = \alpha_t S_{t-1} + \text{(write of } k_t, v_t)$; in the delta-rule variants the write first erases what was stored under $k_t$: $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^{\top}) + \beta_t k_t v_t^{\top}$;
3. read the output $o_t = S_t^{\top} q_t$, gate it and project it back to $d_{\text{model}}$.

For our sentence: *The* writes into an empty state, *cat* reads what *The* wrote and adds itself, and so on to *mat*. The state has the same size after 6 tokens as after 262,144 (the full context), so these layers need no growing KV cache.

#### Step 6. Feed-forward network

Each token goes through Dory2.0 (4B)'s feed-forward network on its own; tokens do not interact in this step.

**Algorithm 5 · ReLU² feed-forward** (input $\bar h$, shape $(1,\ 6,\ 3{,}072)$)
1. Up projection: $u = \bar h W_1 + b_1$, shape $(1,\ 6,\ 12{,}288)$ (4 × wider).
2. Activation: $a = \mathrm{ReLU}(u)^2$.
3. Down projection: $y = a W_2 + b_2$, back to $(1,\ 6,\ 3{,}072)$.
4. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{ReLU}(2)^2 = 4$, $\mathrm{ReLU}(-2)^2 = 0$: negative inputs switch a unit off completely.

Cost: two matrices of $3{,}072 \times 12{,}288$ = 75.5M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (150.99M FLOPs for each of our 6 tokens).

```python
up, down = nn.Linear(3072, 12288), nn.Linear(12288, 3072)
y = down(torch.relu(up(h_bar))**2)      # (1, 6, 12288) inside, (1, 6, 3072) out
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, the mixer of Step 5 (attention or recurrent), add; normalize, feed-forward, add. Dory2.0 (4B) stacks 52 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 3{,}072)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 52
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size='≈131k',
    d_model=3072,
    n_layers=52,
    n_heads=24,
    n_kv_heads=8,
    head_dim=128,
    d_ff=12288,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + attn(norm1(h))      # pre-norm, Step 5
        h = h + ffn(norm2(h))       # Step 6
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 52 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Dory2.0 (4B) has a separate output matrix with about 402.43M more parameters, so input and output token vectors can differ.

**Step 8.2 · Probabilities.** A softmax over the vocabulary-sized logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Dory2.0 (4B) runs again; the recurrent layers carry their state forward and the attention layers keep their KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 4B parameters; stored in bf16 (2 bytes each) that is about 7.5 GiB.
- **KV cache:** 18,432 numbers per token over all layers (36.0 KiB in bf16); our 6 tokens use 110,592 numbers, and its full 262,144-token context would use 9.0 GiB.
- **Training compute:** using $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 4B$ parameters and $D = 7T$ tokens give $C \approx 1.68 \times 10^{23}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 131k and $d_{\text{model}} = 3{,}072$.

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

### 3. Token mixers

Dory2.0 (4B) interleaves softmax attention with linear-time mixers: *Gated DeltaProduct (3 Householder updates per token) and full GQA (24 query heads, 8 KV heads)*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $24$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

**Why this design:** The 24 query heads share 8 key/value heads, 3 query heads per group, so the KV cache stores 8 heads per layer instead of 24 (a 3× saving) while every query head keeps its own attention pattern.

#### Token mixer: Gated DeltaProduct

DeltaProduct applies $3$ delta-rule (Householder) updates per token instead of one, which gives a more expressive state transition:

$$
S_{t,0} = \alpha_t S_{t-1},\qquad S_{t,j} = S_{t,j-1}\big(I - \beta_{t,j} k_{t,j}k_{t,j}^{\top}\big) + \beta_{t,j} v_{t,j}k_{t,j}^{\top},\quad j = 1..3
$$

$$
S_t = S_{t,3},\qquad o_t = S_t\, q_t
$$

where

- $\alpha_t$: decay gate: how much old memory survives
- $a_t$: data-dependent decay of the state, between 0 and 1
- $S_t$: recurrent state matrix ($d_k \times d_v$) that replaces the KV cache
- $S_{t,j}$: state after the $j$-th Householder update of token $t$
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $I$: identity matrix
- $\beta_t$: write strength of the delta-rule update
- $k_t$: key of token $t$ (where to write in the state)
- $o_t$: attention (or memory read-out) output of token $t$
- $q_t$: query of token $t$ (what to read from the state)

**Why this design:** Several Householder updates per token make the state transition more expressive than one rank-1 update, which improves state tracking at a modest extra cost.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection.

### 5. Decoder block and residual stream

Each layer is a single sublayer $F_\ell$ (FFN, Gated DeltaProduct or GQA) with its own normalized residual update:

$$
h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{FFN},\, \mathrm{GDP},\, \mathrm{GQA}\}
$$

where

- $\ell$: layer index
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Looped (recurrent-depth) stack

The same middle layers run for $P \in \{1,..,4\}$ passes. Before each pass the state is reset to state + input-stack output $\eta$. Each middle layer's RMSNorm is conditioned on the loop index $p$ and pass count $P$ through a rank-256 adapter:

$$
h^{[p]} = f_\theta\big(h^{[p-1]} (+\, \eta)\big),\quad p = 1..P,\qquad \text{block applications} = L_{\text{loop}} \times P
$$

where

- $h^{[p]}$: state after loop pass $p$
- $p$: power in PolyNorm, or loop pass index in a looped stack
- $f_\theta$: the shared (looped) block stack
- $\theta$: weights shared by every pass
- $\eta$: output of the input stack, re-injected before each pass
- $P$: number of passes through the looped layers
- $L_{\text{loop}}$: number of layers inside the loop

**Why this design:** Reusing the same layers for several passes adds depth (more computation per token) without adding parameters. Extra passes act like extra thinking steps.

### 6. Layer stack

Layer mix: **23 Gated DeltaProduct layers + 6 GQA layers + 23 ReLU² feed-forward layers**.

KV cache per token (from the gallery's memory calculator): 18,432 cached values over all layers, 36 KiB in bf16.

The estimate uses the two passes shown in the figure. Three of the six attention layers repeat. With last-loop caching, the KV cache stays at 24 KiB per token in bf16 for any number of passes. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2610.12582)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Dory2.0 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=dory2-0-4b)

---
Source: [Dory2.0 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dory2-0-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
