# Tencent Hy4.1-flash (220B-A12B)

**Tencent** · Released 2026-12-24 · #151 of 152 (oldest → newest)

> Hy4.1 Flash uses the same 42-layer text decoder and vision encoder as Hy4-flash. For speculative decoding, Tencent replaced DFly2 with DFly2.1.

[![Tencent Hy4.1-flash (220B-A12B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-1-flash-220b-a12b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-1-flash-220b-a12b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 220B total (155.5B backbone, 63.5B Engram, plus vision encoder and drafter), 11.3B active per text token (5.1% of total, 7.3% of backbone) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 120,832 |
| License | Tencent Hy License 1.0 |
| Model release date | 2026-12-24 |
| Decoder type | Sparse MoE |
| Attention | Gated MLA with 512-token sliding windows and IndexPool, a variant of DeepSeek Sparse Attention |
| Layer mix | 2 sparse MLA + 10 × (3 sliding-window MLA + 1 sparse MLA) |
| KV cache / token (bf16) | 14.25 KiB (growing global cache only) · Very low |
| Key detail | The first layer has a dense feedforward network. In each of the next 41 layers, the router selects 16 of 512 experts per token. The routed experts work on a 1,536-dimensional projection, while the shared expert receives the full 3,072-dimensional input. |
| Implementation note | Tencent increased the draft block size from 6 to 8. The five layers of DFly2.1 reuse the KV cache and sparse attention indices from layers 26, 30, 34, 38, and 42 of the text decoder. ([DFly2.1 for speculative decoding](https://huggingface.co/tencent/Hy4.1-flash#dfly21-for-speculative-decoding)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Tencent reports using synthetic instruction examples during mid-training. The model card gives no pretraining token count. ([Model card, pretrained model capability](https://huggingface.co/tencent/Hy4.1-flash#pretrained-model-capability)) |
| Post-training methods | RL Tencent used its WorkBuddy environment for reinforcement learning on tasks such as editing slides and working with spreadsheets. ([Model card, key improvements](https://huggingface.co/tencent/Hy4.1-flash#key-improvements)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 42 |
| MLA query rank $d_c'$ | 1,024 |
| MLA KV rank $d_c$ | 512 |
| $w$ (sliding window) | 512 tokens |
| $d_{ff}$ (dense FFN width) | 13,824 |
| Experts per MoE layer | 16 of 512 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 1,536 |
| $d_{\ell}$ (latent expert width) | 1,536 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 121k |
| Context | 1M |
| KV cache per token | 7,296 values over all layers (14.25 KiB in bf16) |

From the architecture diagram:

- Hybrid gated MLA with sinks (Q rank 1,024, KV rank 512): 12 sparse layers (32 heads, 4x IndexPool, 16 index heads, top-2,048) and 30 SWA layers (64 heads, window 512); order 2 x Sparse + 10 x (3 x SWA + Sparse); partial MRoPE on 64 of 256 dims
- iHC with 4 residual branches: iHC Read (RMSNorm the 4-stream state, scalar gate per stream, gated sum), iHC Write R_i <- R_i + s_i y; final iHC head
- Sandwich norm (pre- and post-RMSNorm) around both sublayers
- Engram (63.5B): bigram/trigram lookup with 8 hash heads x 96 dims at layers 2, 12, 22, 32
- Layer 1 dense FFN (13,824); layers 2-42 LatentMoE: sigmoid router on the full input picks 16 of 512 experts, input down-projected 3,072 to 1,536, SwiGLU with clip limit 10, weighted sum up-projected back, plus 1 shared expert (1,536) and a post-RMSNorm

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>121k × 3,072"]
  NG["N-gram / Engram lookup<br/>hashed recent tokens"] -.-> BLK
  subgraph BLK["Decoder block × 42"]
    direction TB
    R1["iHC read<br/>4 branches → 1"]
    N1["Pre-RMSNorm 1"]
    R1 --> N1
    M1["Gated MLA (latent attention)<br/>partial RoPE, sinks, sparse (indexer top-k)<br/>local (window 512) and global layers"]
    N1 --> M1
    P1["Post-RMSNorm 1"]
    M1 --> P1
    A1(["iHC write<br/>to all branches"])
    P1 --> A1
    R2["iHC read<br/>4 branches → 1"]
    N2["Pre-RMSNorm 2"]
    R2 --> N2
    F1["LatentMoE (SwiGLU experts)<br/>16 of 512 routed + 1 shared<br/>expert width 1,536<br/>latent width 1,536<br/>layer 1: dense FFN (13,824)"]
    N2 --> F1
    P2["Post-RMSNorm 2"]
    F1 --> P2
    A2(["iHC write<br/>to all branches"])
    P2 --> A2
    A1 --> R2
    A1 -. residual .-> A2
  end
  EMB --> R1
  EMB -. residual .-> A1
  A2 --> HD["iHC head (4 → 1)"]
  HD --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 121k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Tencent Hy4.1-flash (220B-A12B)

*The cat sat on the mat* through Tencent Hy4.1-flash (220B-A12B), one operation at a time: each step gives Tencent Hy4.1-flash (220B-A12B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Tencent Hy4.1-flash (220B-A12B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 3,072 |
| $L$ | number of decoder layers | 42 |
| $\lvert V\rvert$ | vocabulary size | ≈ 121k |
| $n_h$ | query heads per attention layer | not given |
| $n_{kv}$ | key/value heads per attention layer | not given |
| $d_c$ | width of the compressed key/value latent (what MLA caches) | 512 |
| $d_c'$ | width of the compressed query latent | 1,024 |
| $d_{ff}$ | hidden width of the dense feed-forward network | 13,824 |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 512, 16 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Tencent Hy4.1-flash (220B-A12B)'s vocabulary size (about 121k entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Tencent Hy4.1-flash (220B-A12B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 121k × $3{,}072$ = about 371.71M numbers (709.0 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 3{,}072)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Tencent Hy4.1-flash (220B-A12B) the same lookup returns $3{,}072$ numbers per token.

```python
tok_emb = nn.Embedding(V, 3072)   # W_E: |V| x d_model, V ≈ 121k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 3072)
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

Tencent Hy4.1-flash (220B-A12B) rotates only part of each head (partial RoPE); the other dimensions carry no position and compare pure content.

With MLA, keys are stored as a compressed latent, so RoPE is applied to a separate narrow slice of each query and key (the decoupled RoPE part) and the latent itself stays position-free.

#### Step 4. Normalization

**Tencent Hy4.1-flash (220B-A12B) uses RMSNorm.** Each sublayer is wrapped on both sides: one norm on its input and one on its output before the residual add (sandwich norm). Counting the final norm before the output layer, that is 169 norm layers, each with its own $3{,}072$ learned gains $\gamma$ (519.17k parameters in total).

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

**Algorithm 4 · Multi-head latent attention (MLA)**
1. **Compress.** Each token's normalized vector, shape $(1,\ 6,\ 3{,}072)$, is projected down to a small latent $c^{KV}_t$ of width $d_c$ = 512. Only this latent (plus a narrow RoPE key of width $d_R$) is stored in the KV cache.
2. **Expand.** Per-head keys and values are recomputed from the latent with up-projections $W^{UK}_i$, $W^{UV}_i$; queries come from their own compressed latent.
3. **Position.** The narrow RoPE slices of queries and keys are rotated (Step 3) and concatenated to the content parts.
4. **Scores, mask, softmax, weighted sum** exactly as in standard attention: $A = \mathrm{softmax}(QK^{\top}/\sqrt{d_h + d_R} + M)$, $O = AV$.
5. **Merge and project** back to $(1,\ 6,\ 3{,}072)$ and add to the residual stream.

**Sparse selection.** A small, cheap indexer first scores all earlier tokens for each query and keeps only the top-scoring ones; full attention then runs on that subset. With 6 tokens everything is kept; at 100k tokens this saves most of the work.

Worked example, one head, the row for *mat*: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ give softmax weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$; *cat*'s row has only *The* and *cat* visible.

#### Step 6. Feed-forward network

Each token goes through Tencent Hy4.1-flash (220B-A12B)'s feed-forward network on its own; tokens do not interact in this step.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 3{,}072)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 13{,}824)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 3{,}072)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost: three matrices of $3{,}072 \times 13{,}824$ = 127.4M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (254.8M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(3072, 13824, bias=False)   # gate
W3 = nn.Linear(3072, 13824, bias=False)   # up
W2 = nn.Linear(13824, 3072, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 13824) inside, (1, 6, 3072) out
h = h + y
```

**Algorithm 5b · Mixture of experts.** In Tencent Hy4.1-flash (220B-A12B), the first 1 layer uses the dense FFN above; the rest replace it with a mixture of experts. Each MoE layer holds 512 experts of width 1,536.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 512)$.
2. **Select.** Keep the top 16 scores per token: an index tensor of shape $(1,\ 6,\ 16)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small SwiGLU MLP, and sum their outputs with the weights; add the output of the 1 shared expert, which every token uses.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

Cost in Tencent Hy4.1-flash (220B-A12B): one expert has 14.16M parameters, so one MoE layer stores 7.25B in routed experts, but each token runs only 17 experts (240.65M).

```python
logits = router(h_bar)                          # (1, 6, 512)
weights, idx = logits.softmax(-1).topk(16, dim=-1)   # (1, 6, 16) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
y = y + shared_expert(h_bar)
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Tencent Hy4.1-flash (220B-A12B) stacks 42 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 3{,}072)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 42
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size='≈121k',
    d_model=3072,
    n_layers=42,
    n_heads=?,
    kv_latent_dim=512,
    d_ff=13824,
    n_experts=512,
    top_k=16,
    tie_embeddings=False,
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
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Tencent Hy4.1-flash (220B-A12B) has a separate output matrix with about 371.71M more parameters, so input and output token vectors can differ.

**Step 8.2 · Probabilities.** A softmax over the vocabulary-sized logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Tencent Hy4.1-flash (220B-A12B) runs again; the keys and values of earlier tokens stay in the KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 220B parameters, 11.3B active per token; stored in bf16 (2 bytes each) that is about 409.8 GiB.
- **KV cache:** 7,296 numbers per token over all layers (14.2 KiB in bf16); our 6 tokens use 43,776 numbers, and its full 1M-token context would use 14.2 GiB.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. A hashed n-gram embedding adds context from the preceding tokens at an early layer: Here $|V| \approx$ 121k and $d_{\text{model}} = 3{,}072$.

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

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key). In this model: KV latent $d_c = 512$, query latent $d_c' = 1{,}024$.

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
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 512
$$

where

- $M$: causal mask: $0$ where the key is not in the future ($s \le t$), $-\infty$ otherwise
- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Local layers attend only to the last 512 tokens, so their cost and KV cache stay constant however long the context gets; the global layers carry information across longer distances.

#### Attention sinks

A learned per-head logit $\zeta_i$ joins the softmax denominator, so a head can put weight on "nothing":

$$
A_{i,ts} = \frac{e^{S_{i,ts}}}{e^{\zeta_i} + \sum_{s'} e^{S_{i,ts'}}}
$$

where

- $A_{i,ts}$: attention weight of head $i$ from query $t$ to key $s$
- $e$: Euler's number (base of the natural exponential)
- $S_i$: attention scores (logits) of head $i$, one per query-key pair
- $\zeta_i$: learned sink logit of head $i$ (attention mass that goes nowhere)
- $a_i$: learned read-gate logit of branch $i$
- $s'$: summation index running over all key positions

**Why this design:** A head that has nothing useful to attend to can park its weight on the sink instead of on an arbitrary real token, which keeps the outputs of other tokens clean.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

where

- $\tilde O_i$: head output after the sigmoid gate
- $O_i$: output of head $i$: attention-weighted sum of values
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $W^{G}_i$: gate projection of head $i$
- $\mathrm{Attn}$: the attention sublayer
- $[\,\cdot\,;\cdot\,]$: concatenation of the head outputs
- $n_h$: number of query heads
- $W^O$: output projection that maps the concatenated heads back to $d_{\text{model}}$

**Why this design:** The gate lets each head switch its output off for tokens where it is not useful. This adds a cheap non-linearity and removes the need for heads to dump attention on a dummy token.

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
- $o_t$: attention (or memory read-out) output of token $t$

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

**Why this design:** Only a small fraction of past tokens matter for any one query. A cheap indexer finds them, so the expensive attention runs over $k$ tokens instead of the whole context.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 13{,}824$. It is used in the first 1 layer, before the MoE layers begin. In formula form:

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

Each MoE layer holds $512$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $16$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 1{,}536$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 1{,}536$ (from $d_{\text{model}} = 3{,}072$). The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 16),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

where

- $s_j$: router score of expert $j$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $W_{\downarrow}, W_{\uparrow}$: down- and up-projection around the latent experts
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token
- $d_{\ell}$: latent width the routed experts run in
- $\ell$: layer index

**Why this design:** Each token runs 16 of 512 routed experts plus 1 shared expert, so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs. The shared expert handles what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{MoE}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Identity hyper-connections (iHC)

The residual stream is kept as $n = 4$ parallel branches $r_1..r_4$. iHC Read RMSNorms the 4-branch state and collapses it with one scalar gate per branch. iHC Write adds the sublayer output to every branch with its own scalar gate. Unlike mHC there is no branch-mixing matrix $\mathcal{H}^{\text{res}}$:

$$
x^{\text{in}} = \sum_{i=1}^{4} \sigma(a_i)\, \mathrm{RMSNorm}(r)_i,\qquad r_i \leftarrow r_i + s_i\, F(x^{\text{in}}),\quad i = 1..4
$$

where

- $x^{\text{in}}$: sublayer input collapsed from the parallel residual branches
- $r$: rank index
- $r_i$: the $i$-th residual branch
- $s_i$: learned write gate of branch $i$
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** Several residual branches give the network more room to route information across depth. Keeping every branch's update a plain gated addition makes this cheaper than a full mixing matrix.

### 6. Layer stack

Layer mix: **2 sparse MLA + 10 × (3 sliding-window MLA + 1 sparse MLA)**.

KV cache per token (from the gallery's memory calculator): 7,296 cached values over all layers, 14.25 KiB in bf16.

Each layer stores a 512-element MLA latent and a 64-element rotary key per retained token. The 12 global layers also store one 128-element indexer key per four tokens. The 30 sliding-window layers each retain up to 512 tokens. DFly2.1 reuses the backbone's cache. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy4.1-flash/blob/main/config.json)
- [Model license](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE)
- [Estimate memory for Tencent Hy4.1-flash 220B-A12B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy4-1-flash-220b-a12b)

---
Source: [Tencent Hy4.1-flash (220B-A12B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-1-flash-220b-a12b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
