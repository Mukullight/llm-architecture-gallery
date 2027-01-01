# Olala v1.0 Mini (7A1B)

**OVHai LLM (OVHcloud)** · Released 2026-11-19 · #131 of 152 (oldest → newest)

> Olala v1.0 Mini 7A1B pairs 29 Mamba-3 layers with 7 differential tensor-product attention layers. Each of its 36 layers uses a latent MoE and GeoNorm residual connections.

[![Olala v1.0 Mini (7A1B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olala-v1-0-mini-7a1b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olala-v1-0-mini-7a1b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 6.8B total, ~1B active (~14.7% active) |
| Context (tokens) | 32,768 |
| Vocabulary | 151,936 |
| License | Apache License 2.0 |
| Model release date | 2026-11-19 |
| Decoder type | Hybrid MoE |
| Attention | Differential tensor-product attention (DiffTPA) with 36 signal heads, 12 noise heads, and a gated output |
| Layer mix | 29 Mamba-3 + 7 DiffTPA |
| KV cache / token (bf16) | 15.3125 KiB (rank-4 factorized cache) · Very low |
| Key detail | The router selects 6 of 256 experts from the full 1,536-dimensional input. Those experts operate on 384 dimensions, while one shared expert processes the full input. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 12.8T tokens Main pretraining used 10.4T tokens of multilingual text, code, mathematics, and translations. Annealing added 2.38T tokens with more mathematics, code, and instruction data. ([Model card and training recipe](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B#training)) |
| Post-training methods | SFT, RL Supervised fine-tuning used 36.9M samples (about 162B tokens). Four RL stages covered instruction following and math, code, assistant behavior, and tool use. ([Model card and training recipe](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B#training)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 1,536 |
| $L$ (decoder layers) | 36 |
| Experts per MoE layer | 6 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 768 |
| $d_{\ell}$ (latent expert width) | 384 |
| $\lvert V\rvert$ (vocabulary) | 151,936 |
| Context | 32k |
| Embedding / output | untied |
| KV cache per token | 7,840 values over all layers (15.3125 KiB in bf16) |

From the architecture diagram:

- Normalized token embeddings; untied input/output weights; no final norm shown
- Post-norm style: each sublayer output is added to the residual, then GeoNorm is applied
- 36 mixers: 29 Mamba-3 layers (MIMO rank 4, state size 128, 64 dims per head, SiLU gate) and 7 DiffTPA layers
- DiffTPA: differential tensor-product attention with 48 query heads (36 signal, 12 noise), rank-4 KV cache, no positional encoding, zero-centered SiLU output gate
- Latent MoE: sigmoid router on full input picks 6 of 256 experts (width 768) in a 384-dim latent (down 1,536 to 384, up back), plus 1 shared expert (1,536); squared ReLU in both paths

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>151,936 × 1,536"]
  EMB --> EN["RMSNorm"]
  subgraph BLK["Decoder block × 36"]
    direction TB
    N1["RMSNorm"] --> S1["One sublayer per layer:<br/>Mamba-2 / attention / LatentMoE"]
    S1 --> A1(("⊕"))
    X1["Mamba-3 or Gated DiffTPA"] -.- S1
    X2["LatentMoE (ReLU² MLP experts)<br/>6 of 256 routed + 1 shared<br/>expert width 768<br/>latent width 384"] -.- S1
  end
  EN --> N1
  EN -. residual .-> A1
  A1 --> OUT["Linear output layer<br/>→ 151,936 logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Olala v1.0 Mini (7A1B)

*The cat sat on the mat* through Olala v1.0 Mini (7A1B), one operation at a time: each step gives Olala v1.0 Mini (7A1B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Olala v1.0 Mini (7A1B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 1,536 |
| $L$ | number of decoder layers | 36 |
| $\lvert V\rvert$ | vocabulary size | 151,936 |
| $n_h$ | query heads per attention layer | not given |
| $n_{kv}$ | key/value heads per attention layer | not given |
| $d_h$ | width of one attention head | not given |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 256, 6 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Olala v1.0 Mini (7A1B)'s vocabulary size ($151{,}936$ entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Olala v1.0 Mini (7A1B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: $151{,}936$ × $1{,}536$ = 233.37M numbers (445.1 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 1{,}536)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Olala v1.0 Mini (7A1B) the same lookup returns $1{,}536$ numbers per token.

```python
tok_emb = nn.Embedding(151936, 1536)   # W_E: |V| x d_model
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 1536)
h = embed_norm(h)                       # extra norm right after the embedding
```

#### Step 3. Position information

**No explicit positions (NoPE).** Nothing is added or rotated. The causal mask (Step 5) still breaks the symmetry: *cat* can only see *The* and itself while *mat* sees all six tokens, and the network learns to infer position from that.

The recurrent layers (Mamba-3) need no position signal at all: they process tokens strictly in order, so order is built into their state.

#### Step 4. Normalization

**Olala v1.0 Mini (7A1B) uses RMSNorm.** The norm sits after each residual addition (post-norm). Counting the final norm before the output layer, that is 72 norm layers, each with its own $1{,}536$ learned gains $\gamma$ (110.59k parameters in total).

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

QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector before the dot product. It caps how large attention scores can get and keeps training stable.

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal self-attention**
1. Project the normalized tokens to queries, keys and values and split them into heads.
2. Score every query against every earlier key: $S = QK^{\top}/\sqrt{d_h}$, add the causal mask, softmax each row.
3. Average the value vectors with those weights, merge the heads, project back to $d_{\text{model}}$ and add to the residual stream.

Worked example, one head, the row for *mat*: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ give softmax weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$; *cat*'s row has only *The* and *cat* visible.

Its Mamba-3 layers replace attention with a recurrent memory. For each head they keep a state matrix $S_t$ of fixed size $d_k \times d_v$ and, token by token:
1. compute a key $k_t$, value $v_t$, query $q_t$ and gates from the token (shapes $(1, d_k)$, $(1, d_v)$, $(1, d_k)$);
2. update the state: decay it with a gate $\alpha_t \in (0, 1)$, then write the new association, $S_t = \alpha_t S_{t-1} + \text{(write of } k_t, v_t)$;
3. read the output $o_t = S_t^{\top} q_t$, gate it and project it back to $d_{\text{model}}$.

For our sentence: *The* writes into an empty state, *cat* reads what *The* wrote and adds itself, and so on to *mat*. The state has the same size after 6 tokens as after 32k (the full context), so these layers need no growing KV cache.

#### Step 6. Feed-forward network

Each token goes through Olala v1.0 Mini (7A1B)'s feed-forward network on its own; tokens do not interact in this step.

Olala v1.0 Mini (7A1B) has no dense FFN: every layer uses the mixture of experts below, and each expert is exactly this network with $d_{ff}$ = expert width = 768.

**Algorithm 5 · ReLU² feed-forward** (input $\bar h$, shape $(1,\ 6,\ 1{,}536)$)
1. Up projection: $u = \bar h W_1 + b_1$, shape $(1,\ 6,\ 768)$.
2. Activation: $a = \mathrm{ReLU}(u)^2$.
3. Down projection: $y = a W_2 + b_2$, back to $(1,\ 6,\ 1{,}536)$.
4. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{ReLU}(2)^2 = 4$, $\mathrm{ReLU}(-2)^2 = 0$: negative inputs switch a unit off completely.

Cost of one expert: two matrices of $1{,}536 \times 768$ = 2.36M parameters per expert, and about $2 \times$ that many multiply-adds per token (4.72M FLOPs for each of our 6 tokens).

```python
up, down = nn.Linear(1536, 768), nn.Linear(768, 1536)
y = down(torch.relu(up(h_bar))**2)      # (1, 6, 768) inside, (1, 6, 1536) out
h = h + y
```

**Algorithm 5b · Mixture of experts.** In Olala v1.0 Mini (7A1B) the FFN is a mixture of experts. Each MoE layer holds 256 experts of width 768.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 256)$.
2. **Select.** Keep the top 6 scores per token: an index tensor of shape $(1,\ 6,\ 6)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small ReLU² MLP, and sum their outputs with the weights; add the output of the 1 shared expert, which every token uses.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

Cost in Olala v1.0 Mini (7A1B): one expert has 2.36M parameters, so one MoE layer stores 603.98M in routed experts, but each token runs only 7 experts (16.52M).

```python
logits = router(h_bar)                          # (1, 6, 256)
weights, idx = logits.softmax(-1).topk(6, dim=-1)   # (1, 6, 6) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
y = y + shared_expert(h_bar)
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, the mixer of Step 5 (attention or recurrent), add; normalize, feed-forward, add. Olala v1.0 Mini (7A1B) stacks 36 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 1{,}536)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 36
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size=151936,
    d_model=1536,
    n_layers=36,
    n_heads=?,
    n_kv_heads=?,
    head_dim=?,
    n_experts=256,
    top_k=6,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = norm1(h + attn(h))      # post-norm
        h = norm2(h + ffn(h))
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 36 blocks
        h = block(h)
    pass                                 # no separate final norm
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1,\ 6,\ 151{,}936)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Olala v1.0 Mini (7A1B) has a separate output matrix with 233.37M more parameters, so input and output token vectors can differ.

**Step 8.2 · Probabilities.** A softmax over the $151{,}936$ logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Olala v1.0 Mini (7A1B) runs again; the recurrent layers carry their state forward and the attention layers keep their KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, 151936)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 6.8B parameters, 1B active per token; stored in bf16 (2 bytes each) that is about 12.7 GiB.
- **KV cache:** 7,840 numbers per token over all layers (15.3 KiB in bf16); our 6 tokens use 47,040 numbers, and its full 32k-token context would use 490.0 MiB.
- **Training compute:** using $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 1B$ active parameters and $D = 12.8T$ tokens give $C \approx 7.68 \times 10^{22}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 151,936 and $d_{\text{model}} = 1{,}536$. The embedding then passes through a RMSNorm before the first block:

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

The blocks use GeoNorm, applied after each residual add (see section 5).

**Why this design:** RMSNorm only rescales: there is no mean subtraction and no bias, so it is cheap per token while still resetting the size of every vector before each sublayer reads it.

### 3. Token mixers

Olala v1.0 Mini (7A1B) interleaves softmax attention with linear-time mixers: *Differential tensor-product attention (DiffTPA) with 36 signal heads, 12 noise heads, and a gated output*.

#### Attention: DiffTPA (differential tensor-product attention)

Queries, keys and values are built as sums of rank-1 tensor products, which keeps the KV cache small. The differential form subtracts a second "noise" attention map from the "signal" map, and a gate scales the output:

$$
Q_t = \tfrac{1}{R}\sum_{r=1}^{R} a^{Q}_r(\bar h_t) \otimes b^{Q}_r(\bar h_t)\quad(\text{same for } K, V)
$$

$$
O = \Big(\mathrm{softmax}\big(\tfrac{Q_1K_1^\top}{\sqrt{d_h}}+M\big) - \lambda\,\mathrm{softmax}\big(\tfrac{Q_2K_2^\top}{\sqrt{d_h}}+M\big)\Big)V,\qquad \mathrm{out} = (O \odot \sigma(\bar h W_g))\,W^O
$$

where

- $Q_i$: queries of head $i$ (one $d_h$-wide row per token)
- $R$: rank of the tensor-product factorization
- $r$: rank index
- $a^{Q}_r, b^{Q}_r$: rank-1 factor vectors computed from the token
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $\otimes$: tensor (outer) product
- $b$: RoPE base (sets the range of rotation frequencies)
- $O$: attention output for all heads
- $\mathrm{softmax}$: exponentiates scores and normalizes them to weights that sum to 1
- $Q_1, K_1, Q_2, K_2$: signal and noise query/key pairs of the differential attention
- ${}^{\top}$: transpose
- $M$: causal mask: $0$ where the key is not in the future ($s \le t$), $-\infty$ otherwise
- $d_h$: width of one attention head
- $\lambda$: learned weight of the subtracted noise attention map
- $\mathrm{out}$: the sublayer's output
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $W_g$: gate projection matrix
- $W^O$: output projection that maps the concatenated heads back to $d_{\text{model}}$

**Why this design:** Factorizing Q, K and V into a few rank-1 terms shrinks the KV cache. Subtracting a second attention map cancels attention that both maps put on irrelevant tokens, which sharpens what is left.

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
- $O_i$: output of head $i$: attention-weighted sum of values
- $W^{G}_i$: gate projection of head $i$
- $\mathrm{Attn}$: the attention sublayer
- $[\,\cdot\,;\cdot\,]$: concatenation of the head outputs
- $n_h$: number of query heads

**Why this design:** The gate lets each head switch its output off for tokens where it is not useful. This adds a cheap non-linearity and removes the need for heads to dump attention on a dummy token.

#### Token mixer: Mamba-3 (selective SSM)

Mamba-2 is a selective state-space layer. A data-dependent scalar decay $a_t$ updates a matrix state. It runs as a scan in $O(T)$ time with a constant-size cache:

$$
a_t = \exp(-\Delta_t\, e^{A}),\qquad H_t = a_t\, H_{t-1} + \Delta_t\, \xi_t B_t^{\top},\qquad y_t = H_t\, C_t + D \odot \xi_t
$$

$$
\mathrm{out}_t = \big(y_t \odot \mathrm{SiLU}(g_t)\big)\, W^{\text{out}},\qquad (\xi_t, g_t, B_t, C_t, \Delta_t) = \text{projections of } \mathrm{Conv1D}(\bar h)_t
$$

where

- $a_t$: data-dependent decay of the state, between 0 and 1
- $\Delta_t$: data-dependent step size (how strongly token $t$ writes)
- $e$: Euler's number (base of the natural exponential)
- $A$: learned state-decay parameter
- $H_t$: the layer's recurrent state matrix after token $t$
- $t$: position of the current token (the query position)
- $\xi_t$: the layer's input channels for token $t$
- $i_t, f_t$: input and forget gates
- $B_t$: write (input) vector: where token $t$ is stored in the state
- $y_t$: the mixer's output before the final projection
- $C_t$: read (output) vector: what is read out of the state
- $D$: learned skip connection from input to output
- $\mathrm{SiLU}$: sigmoid-weighted linear unit, $\chi\,\sigma(\chi)$
- $g_t$: output gate computed from the token
- $W^{\text{in}}, W^{\text{out}}$: input and output projections of the mixer
- $\mathrm{Conv1D}$: short causal depthwise convolution over recent tokens

Mamba-3 replaces the Euler step with a trapezoidal discretization and uses complex-valued (rotary) state transitions.

**Why this design:** A state-space layer compresses the whole past into a fixed-size state. The data-dependent decay and step size let it decide per token what to keep, giving linear time and constant memory in the sequence length.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection.

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $6$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 768$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 384$ (from $d_{\text{model}} = 1{,}536$). The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

where

- $s_j$: router score of expert $j$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $W_{\downarrow}, W_{\uparrow}$: down- and up-projection around the latent experts
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token
- $d_{\ell}$: latent width the routed experts run in
- $\ell$: layer index

**Why this design:** Each token runs 6 of 256 routed experts plus 1 shared expert, so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs. The shared expert handles what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Post-norm: each sublayer output is added to the residual stream, and the sum is then normalized with GeoNorm. The sublayers read the stream without a pre-norm:

$$
u^{(\ell)} = \mathrm{GeoNorm}\big(h^{(\ell-1)} + \mathrm{Mix}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = \mathrm{GeoNorm}\big(u^{(\ell)} + \mathrm{MoE}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{GeoNorm}$: the model's post-residual normalization layer
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **29 Mamba-3 + 7 DiffTPA**.

$$
h^{(36)} = \big(\mathrm{Block}_{36} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 7,840 cached values over all layers, 15.3125 KiB in bf16.

The seven attention layers need 15,680 bytes per token if the rank-4 K/V factors are cached. The released Transformers code stores expanded keys and values, which use 42 KiB per token. Both figures exclude fixed-size Mamba-3 state. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The output matrix $W_U$ is a separate (untied) parameter. The final normalized hidden state is projected to vocabulary logits, and a softmax turns them into next-token probabilities:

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

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/config.json)
- [Technical report](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/Olala-v1.0-mini.pdf)
- [Model license](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/LICENSE)
- [Estimate memory for Olala v1.0 Mini 7A1B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olala-v1-0-mini-7a1b)

---
Source: [Olala v1.0 Mini (7A1B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olala-v1-0-mini-7a1b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
