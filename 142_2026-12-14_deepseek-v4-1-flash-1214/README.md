# DeepSeek-V4.1-Flash-1214 (552B)

**DeepSeek** · Released 2026-12-14 · #142 of 152 (oldest → newest)

> The December 14 checkpoint uses a 20-layer causal encoder and a 20-layer decoder with CSA2 cache sharing and Engram memory. The figure shows the text backbone.

[![DeepSeek-V4.1-Flash-1214 (552B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-1-flash-1214.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-1-flash-1214.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 552B backbone + 196B Engram; 8B active prefill, 16B active decode (2.9% of backbone) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 129,280 |
| License | MIT License |
| Model release date | 2026-12-14 |
| Decoder type | Sparse MoE (causal encoder-decoder) |
| Attention | MLA-style CSA2 + SWA with cross-layer KV and sparse-index reuse |
| Layer mix | 20 encoder + 20 decoder layers; 2 SWA-only + 38 CSA2/SWA |
| KV cache / token (bf16) | 3.125 KiB (growing global cache only) · Very low |
| Key detail | Decoder global KV comes from final encoder states. Single-Pass mHC mixes four residual streams around each attention and MoE sublayer. The three draft layers implement DSpark. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 45T tokens (original model) DeepSeek trained the original Flash model on text and images. The 1214 release notes do not give an additional token count. ([DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Original DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)) |
| Post-training methods | Not disclosed DeepSeek used SFT, RL, and on-policy distillation for the original Flash model. The 1214 release notes do not specify how the post-training recipe changed. ([DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Original DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)) |
| AA Intelligence Index v5.1 | Total score 37.7 Knowledge Work 56.9 Coding 38.3 Science 19.5 General 35.9 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 5,120 |
| $L$ (decoder layers) | 40 |
| Experts per MoE layer | 6 of 384 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 2,304 |
| $\lvert V\rvert$ (vocabulary) | 129k |
| Context | 64k pretraining, 1M with YaRN |
| KV cache per token | 1,600 values over all layers (3.125 KiB in bf16) |

From the architecture diagram:

- Causal encoder (20 layers: 2 x SWA+MoE, 3 x [CSA2(2,Full)+MoE then 5 x CSA2(2,Reuse)+MoE]) feeding a decoder (20 layers) that reads a shared CED global KV
- CSA2(ratio, mode): Full builds global KV and sparse indices, Reindex recomputes indices from a hierarchical-indexer candidate pool, Reuse shares both; CSA2 includes SWA
- Single-pass mHC with 4 residual streams around every attention and MoE sublayer; each sublayer computes the pre-mix weights for the next; final 4-to-1 pre-mix before the last RMSNorm
- Engram: 196B of n-gram lookup tables in encoder blocks 2 and 15; MoE with 6 of 384 routed experts (width 2,304) plus 1 shared; 8B active for prefill, 16B for decoding

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>129k × 5,120"]
  NG["N-gram / Engram lookup<br/>hashed recent tokens"] -.-> BLK
  EMB --> ENC["Causal encoder<br/>SWA + compressed sparse attention, MoE"]
  ENC --> KV["Shared global KV<br/>from final encoder states"]
  ENC --> DEC["Decoder<br/>CSA2 layers reading the shared KV, MoE"]
  KV -.-> DEC
  BLK["mHC: 4 residual streams around every sublayer"] -.-> ENC
  DEC --> HD["mHC head (4 → 1)"]
  HD --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 129k logits"]
  OUT --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### Step-by-step walkthrough: one sentence through DeepSeek-V4.1-Flash-1214 (552B)

*The cat sat on the mat* through DeepSeek-V4.1-Flash-1214 (552B), one operation at a time: each step gives DeepSeek-V4.1-Flash-1214 (552B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in DeepSeek-V4.1-Flash-1214 (552B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 5,120 |
| $L$ | number of decoder layers | 40 |
| $\lvert V\rvert$ | vocabulary size | ≈ 129k |
| $n_h$ | query heads per attention layer | not given |
| $n_{kv}$ | key/value heads per attention layer | not given |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 384, 6 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives DeepSeek-V4.1-Flash-1214 (552B)'s vocabulary size (about 129k entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of DeepSeek-V4.1-Flash-1214 (552B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 129k × $5{,}120$ = about 660.48M numbers (1.2 GiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 5{,}120)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in DeepSeek-V4.1-Flash-1214 (552B) the same lookup returns $5{,}120$ numbers per token.

```python
tok_emb = nn.Embedding(V, 5120)   # W_E: |V| x d_model, V ≈ 129k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 5120)
```

A second lookup adds hashed n-gram embeddings: the ids of the last few tokens (for *mat*, the pair `␣the ␣mat`) are hashed into rows of extra tables, and those rows are added to the token's vector, giving the model cheap access to short phrases.

#### Step 3. Position information

**Algorithm 2 · Rotary position embedding (RoPE).** Nothing is added to the embedding. Instead, inside every attention layer, each query and key vector is rotated by an angle that grows with its position.
- Input: a query or key tensor of shape $(B, n_h, T, d_h)$.
- Split each head vector into $d_h/2$ pairs of numbers $(x_{2j}, x_{2j+1})$.
- Pair $j$ has frequency $\theta_j = b^{-2j/d_h}$, where $b$ is the model's RoPE base (a hyperparameter not shown in the diagram).
- Rotate pair $j$ of the token at position $t$ by the angle $t\,\theta_j$:

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos t\theta_j & -\sin t\theta_j \\ \sin t\theta_j & \cos t\theta_j \end{pmatrix} \begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix}
$$

Why this encodes *relative* position: the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$. Rotations compose, so their dot product only sees the difference, $(5 - 1)\theta_j = 4\theta_j$. Fast pairs (small $j$) distinguish neighbouring tokens; slow pairs change so little that they track distances of thousands of tokens. Toy check: the pair $(1, 0)$ rotated by 2 radians (pair 0 of *sat*) becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$; its length stays 1.

```python
inv_freq = base ** (-torch.arange(0, d_h, 2) / d_h)   # theta_j, shape (d_h/2,)
angles = torch.arange(T)[:, None] * inv_freq[None, :]     # (T, d_h/2) = (6, d_h/2)
cos, sin = angles.cos(), angles.sin()
def rope(x):                                  # x: (B, n_h, T, d_h)
    x1, x2 = x[..., 0::2], x[..., 1::2]       # the two halves of every pair
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
```

DeepSeek-V4.1-Flash-1214 (552B) rotates only part of each head (partial RoPE); the other dimensions carry no position and compare pure content.

With MLA, keys are stored as a compressed latent, so RoPE is applied to a separate narrow slice of each query and key (the decoupled RoPE part) and the latent itself stays position-free.

#### Step 4. Normalization

**DeepSeek-V4.1-Flash-1214 (552B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 81 norm layers, each with its own $5{,}120$ learned gains $\gamma$ (414.72k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=5120, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

#### Step 5. Mixing information across tokens

**Algorithm 4 · Multi-head latent attention (MLA)**
1. **Compress.** Each token's normalized vector, shape $(1,\ 6,\ 5{,}120)$, is projected down to a small latent $c^{KV}_t$ of width $d_c$. Only this latent (plus a narrow RoPE key of width $d_R$) is stored in the KV cache.
2. **Expand.** Per-head keys and values are recomputed from the latent with up-projections $W^{UK}_i$, $W^{UV}_i$; queries come from their own compressed latent.
3. **Position.** The narrow RoPE slices of queries and keys are rotated (Step 3) and concatenated to the content parts.
4. **Scores, mask, softmax, weighted sum** exactly as in standard attention: $A = \mathrm{softmax}(QK^{\top}/\sqrt{d_h + d_R} + M)$, $O = AV$.
5. **Merge and project** back to $(1,\ 6,\ 5{,}120)$ and add to the residual stream.

**Sparse selection.** A small, cheap indexer first scores all earlier tokens for each query and keeps only the top-scoring ones; full attention then runs on that subset. With 6 tokens everything is kept; at 100k tokens this saves most of the work.

**Compressed KV.** Older tokens are pooled in blocks into single compressed keys and values, so a query attends to a few block summaries for the distant past and to full-detail tokens nearby.

Worked example, one head, the row for *mat*: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ give softmax weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$; *cat*'s row has only *The* and *cat* visible.

#### Step 6. Feed-forward network

Each token goes through DeepSeek-V4.1-Flash-1214 (552B)'s feed-forward network on its own; tokens do not interact in this step.

DeepSeek-V4.1-Flash-1214 (552B) has no dense FFN: every layer uses the mixture of experts below, and each expert is exactly this network with $d_{ff}$ = expert width = 2{,}304.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 5{,}120)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 2{,}304)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 5{,}120)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost of one expert: three matrices of $5{,}120 \times 2{,}304$ = 35.39M parameters per expert, and about $2 \times$ that many multiply-adds per token (70.78M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(5120, 2304, bias=False)   # gate
W3 = nn.Linear(5120, 2304, bias=False)   # up
W2 = nn.Linear(2304, 5120, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 2304) inside, (1, 6, 5120) out
h = h + y
```

**Algorithm 5b · Mixture of experts.** In DeepSeek-V4.1-Flash-1214 (552B) the FFN is a mixture of experts. Each MoE layer holds 384 experts of width 2,304.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 384)$.
2. **Select.** Keep the top 6 scores per token: an index tensor of shape $(1,\ 6,\ 6)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small SwiGLU MLP, and sum their outputs with the weights; add the output of the 1 shared expert, which every token uses.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

Cost in DeepSeek-V4.1-Flash-1214 (552B): one expert has 35.39M parameters, so one MoE layer stores 13.59B in routed experts, but each token runs only 7 experts (247.73M).

```python
logits = router(h_bar)                          # (1, 6, 384)
weights, idx = logits.softmax(-1).topk(6, dim=-1)   # (1, 6, 6) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
y = y + shared_expert(h_bar)
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. DeepSeek-V4.1-Flash-1214 (552B) stacks 40 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 5{,}120)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 40
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size='≈129k',
    d_model=5120,
    n_layers=40,
    n_heads=?,
    n_experts=384,
    top_k=6,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + attn(norm1(h))      # pre-norm, Step 5
        h = h + ffn(norm2(h))       # Step 6
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 40 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** DeepSeek-V4.1-Flash-1214 (552B) has a separate output matrix with about 660.48M more parameters, so input and output token vectors can differ.

**Step 8.2 · Probabilities.** A softmax over the vocabulary-sized logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and DeepSeek-V4.1-Flash-1214 (552B) runs again; the keys and values of earlier tokens stay in the KV cache, so each new step processes only the new token.

**Multi-token prediction.** DeepSeek-V4.1-Flash-1214 (552B) has an extra head that also predicts the token after next during training; at inference it drafts tokens that the main model verifies in one pass.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 552B parameters, 8B active per token; stored in bf16 (2 bytes each) that is about 1,028.2 GiB.
- **KV cache:** 1,600 numbers per token over all layers (3.1 KiB in bf16); our 6 tokens use 9,600 numbers, and its full 64k-token context would use 200.0 MiB.
- **Training compute:** using $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 8B$ active parameters and $D = 45T$ tokens give $C \approx 2.16 \times 10^{24}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. A hashed n-gram embedding adds context from the preceding tokens at an early layer: Here $|V| \approx$ 129k and $d_{\text{model}} = 5{,}120$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

$$
h_t \leftarrow h_t + \sum_{j=1}^{N_{\text{hash}}} E_j\big[\mathrm{hash}_j(x_{t-N+1},\dots,x_t)\big]
$$

where

- $h^{(\ell)}$: residual stream (hidden state) after layer $\ell$; $h^{(0)}$ is the embedding output
- $W_E$: token embedding matrix, one learned row per vocabulary entry
- $x_t$: id of the token at position $t$
- $\mathbb{R}$: real numbers; $\mathbb{R}^{a\times b}$ is a real $a\times b$ matrix
- $d_{\text{model}}$: model width: the length of every residual-stream vector
- $|V|$: vocabulary size
- $h_t$: hidden state of token $t$
- $\leftarrow$: is replaced by (an in-place update)
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $N_{\text{hash}}$: number of hash tables
- $E_j$: the $j$-th hashed n-gram embedding table
- $t$: position of the current token (the query position)
- $N$: n-gram order (how many recent tokens are hashed together)
- $\mathrm{hash}_j$: the $j$-th hash function, mapping the last $N$ token ids to a table row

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

### 3. Attention: MLA (multi-head latent attention)

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key).

$$
c^{KV}_t = \bar h_t W^{DKV} \in \mathbb{R}^{d_c},\qquad k^{C}_{t,i} = c^{KV}_t W^{UK}_i,\qquad v_{t,i} = c^{KV}_t W^{UV}_i
$$

$$
c^{Q}_t = \bar h_t W^{DQ},\qquad q_{t,i} = \big[\,c^{Q}_t W^{UQ}_i\;;\;\mathrm{RoPE}(c^{Q}_t W^{QR}_i)\,\big],\qquad k_{t,i} = \big[\,k^{C}_{t,i}\;;\;\mathrm{RoPE}(\bar h_t W^{KR})\,\big]
$$

$$
o_{t,i} = \sum_{s \le t} \mathrm{softmax}_s\!\Big(\frac{q_{t,i}^{\top} k_{s,i}}{\sqrt{d_h + d_R}}\Big) v_{s,i},\qquad \text{KV cache per token per layer} = d_c + d_R
$$

where

- $c^{KV}_t$: compressed key/value latent of token $t$: the only per-token entry cached
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $W^{DKV}$: down-projection from the hidden state to the KV latent
- $d_c$: width of the compressed latent
- $k^{C}_{t,i}$: content (position-free) part of head $i$'s key
- $W^{UK}_i, W^{UV}_i$: up-projections from the latent to head $i$'s key and value
- $q_{t,i}, k_{t,i}, v_{t,i}, o_{t,i}$: query, key, value and output of head $i$ at position $t$
- $c^{Q}_t$: compressed query latent
- $W^{DQ}$: down-projection to the query latent
- $W^{UQ}_i$: up-projection from the query latent to head $i$'s query
- $\mathrm{RoPE}$: rotary position embedding (rotates channel pairs by a position-dependent angle)
- $W^{QR}_i, W^{KR}$: projections producing the narrow query/key parts that carry RoPE
- $s$: position of an earlier token (a key position), $s \le t$
- $\mathrm{softmax}$: exponentiates scores and normalizes them to weights that sum to 1
- ${}^{\top}$: transpose
- $d_h$: width of one attention head
- $d_R$: width of the decoupled RoPE key

**Why this design:** Caching one small latent per token instead of full keys and values cuts memory by an order of magnitude. The up-projections recreate per-head keys and values on the fly, and the separate RoPE key keeps position information out of the compressed part.

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

where

- $\theta_j$: rotation frequency of channel pair $j$
- $b$: RoPE base (sets the range of rotation frequencies)

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

where

- $M$: causal mask: $0$ where the key is not in the future ($s \le t$), $-\infty$ otherwise
- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Local layers attend only to the last $w$ tokens, so their cost and KV cache stay constant however long the context gets; the global layers carry information across longer distances.

#### Compressed attention (CSA / HCA)

Keys and values of each block of $m$ tokens are pooled into one compressed entry. Queries attend to the compressed past plus an uncompressed sliding window:

$$
\tilde k_j = \sum_{s \in \text{block } j} \alpha_s\, k_s,\quad \tilde v_j = \sum_{s \in \text{block } j} \alpha_s\, v_s,\qquad o_t = \mathrm{Attn}\big(q_t,\; \{\tilde k_j,\tilde v_j\}_{j} \cup \{k_s, v_s\}_{t-w<s\le t}\big)
$$

where

- $\tilde k_j, \tilde v_j$: compressed key and value of block $j$
- $\alpha_s$: learned pooling weights inside a block
- $o_t$: attention (or memory read-out) output of token $t$
- $\mathrm{Attn}$: the attention sublayer
- $q_t$: query of token $t$ (what to read from the state)

**Why this design:** Pooling blocks of tokens into single entries makes the distant past cheap to attend to, while the uncompressed window keeps full detail for nearby tokens.

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions:

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

where

- $I_{t,s}$: indexer score: how relevant key $s$ looks to query $t$
- $H_I$: number of indexer heads
- $w_{t,j}$: weight of indexer head $j$ for query $t$
- $\mathrm{ReLU}$: rectified linear unit, $\max(0,\cdot)$
- $I$: identity matrix
- $q^{I}_{t,j}, k^{I}_{s}$: small indexer query and key
- $\mathcal{S}_t$: set of key positions selected for query $t$
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $S_i$: attention scores (logits) of head $i$, one per query-key pair

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

**Why this design:** Only a small fraction of past tokens matter for any one query. A cheap indexer finds them, so the expensive attention runs over $k$ tokens instead of the whole context.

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

Each MoE layer holds $384$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $6$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 2{,}304$.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{384},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

where

- $s_j$: router score of expert $j$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token

**Why this design:** Each token runs 6 of 384 routed experts plus 1 shared expert, so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs. The shared expert handles what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Manifold-constrained hyper-connections (mHC)

The residual stream widens to $n = 4$ parallel streams $H \in \mathbb{R}^{n\times d}$. Learned maps read from the streams, write to them, and mix them. The mixing matrix is kept doubly stochastic (Sinkhorn), so the signal norm stays stable:

$$
H^{(\ell)} = \mathcal{H}^{\text{res}}_\ell\, H^{(\ell-1)} + (\mathcal{H}^{\text{post}}_\ell)^{\top}\, F\big(\mathcal{H}^{\text{pre}}_\ell H^{(\ell-1)}\big),\qquad \mathcal{H}^{\text{res}}_\ell \in \text{Birkhoff polytope}
$$

where

- $H^{(\ell)}$: the $n$ parallel residual streams after layer $\ell$
- $\mathcal{H}^{\text{res}}_\ell$: stream-mixing matrix (doubly stochastic)
- $\mathcal{H}^{\text{pre}}_\ell, \mathcal{H}^{\text{post}}_\ell$: maps that read the sublayer input from the streams and write its output back
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

Before the final norm an mHC head mixes the 4 streams back into one (4 to 1).

**Why this design:** Widening the residual stream into several streams increases its capacity. Constraining the mixing matrix to be doubly stochastic stops the signal from growing or shrinking across many layers.

### 6. Layer stack

Layer mix: **20 encoder + 20 decoder layers; 2 SWA-only + 38 CSA2/SWA**.

KV cache per token (from the gallery's memory calculator): 1,600 cached values over all layers, 3.125 KiB in bf16.

CSA2 shares global KV and indexer keys across layers while keeping per-layer sliding-window state. The per-token value describes growing global caches only; a total-cache estimate is not shown. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(\delta)}_t = \mathrm{Block}_\delta\big(W_\delta[\mathrm{RMSNorm}(h'^{(\delta-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+\delta}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda_{\text{MTP}}}{D_{\text{MTP}}}\sum_{\delta=1}^{D_{\text{MTP}}} \mathcal{L}^{(\delta)}_{\text{MTP}}
$$

where

- $h'^{(\delta)}_t$: hidden state of MTP depth $\delta$
- $\delta$: MTP depth: how many tokens ahead this module predicts
- $\mathrm{Block}_\delta$: the MTP module's transformer block
- $W_\delta$: projection merging the previous state with the next token's embedding
- $\mathcal{L}$: training loss
- $\mathcal{L}_{\text{main}}, \mathcal{L}^{(\delta)}_{\text{MTP}}$: next-token loss and the depth-$\delta$ MTP loss
- $\lambda_{\text{MTP}}$: weight of the MTP loss
- $D_{\text{MTP}}$: number of extra tokens predicted (MTP depth)

This model splits its stack into a causal encoder and a decoder. The decoder's global attention reads K/V computed from the final encoder states.

**Why this design:** Predicting several tokens ahead gives a denser training signal, and the extra heads can propose draft tokens that the main model verifies in one pass, which speeds up generation.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [KV Sharing](https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/kimi-k3-1-pro-vs-deepseek-v4-1-flash.html#deepseek-v4-1-flash-1214)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)
- [Technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/LICENSE)
- [Estimate memory for DeepSeek-V4.1-Flash-1214](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v4-1-flash-1214)

---
Source: [DeepSeek-V4.1-Flash-1214 (552B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-1-flash-1214/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
