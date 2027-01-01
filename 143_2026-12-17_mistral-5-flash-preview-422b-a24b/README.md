# Mistral 5 Flash Preview (422B-A24B)

**Mistral AI** · Released 2026-12-17 · #143 of 152 (oldest → newest)

> Mistral 5 Flash is a vision-language model. Its text decoder combines 40 Gated DeltaProduct layers with 12 sparse multi-query attention layers.

[![Mistral 5 Flash Preview (422B-A24B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-flash-preview-422b-a24b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-flash-preview-422b-a24b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 422.1B total, 24.1B active (5.7% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Mistral 5 Ecosystem Open-Weight License |
| Model release date | 2026-12-17 |
| Decoder type | Hybrid MoE |
| Attention | Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 32 query heads. |
| Layer mix | 52 blocks (40 Gated DeltaProduct + 12 sparse MQA). 36 use shortcut latent MoE, 4 use a dense FFN, and 12 skip the FFN. |
| KV cache / token (bf16) | 15 KiB (includes indexer keys) · Very low |
| Key detail | The router selects 10 of 512 experts before the attention layer runs. These experts can run in parallel with attention. The shared expert uses the attention output. |
| Implementation note | The router reads all 5,632 input dimensions. The routed experts work in 1,536 dimensions. The model applies RMSNorm to their weighted sum before projecting it back to 5,632 dimensions. ([Mistral 5 MoE implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 30T tokens Mistral and NVIDIA pretrained Flash from scratch in two stages (21T and 9T tokens) using sequences of 8,192 tokens. Mistral supplied 91.31% of the data and NVIDIA supplied 8.69%. ([Mistral 5 Flash model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview#model-provenance)) |
| Post-training methods | Not disclosed Mistral post-trained Flash using the same alignment and safety approach as in earlier releases. The model card does not specify the methods. ([Mistral 5 release](https://mistral.ai/news/mistral-5/), [Mistral 5 Flash model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview#model-provenance)) |
| AA Intelligence Index v5.1 | Total score 36.7 Knowledge Work 60.6 Coding 32.7 Science 14.5 General 38.8 |
| AA Intelligence Index v5.0.2 | Total score 40.4 Knowledge Work 54.9 Coding 32.7 Science 35.1 General 38.8 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 5,632 |
| $L$ (decoder layers) | 52 |
| $d_{ff}$ (dense FFN width) | 22,528 |
| Experts per MoE layer | 10 of 512 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 7,168 |
| $d_{\ell}$ (latent expert width) | 1,536 |
| $\lvert V\rvert$ (vocabulary) | 262,144 |
| Context | 1M |
| KV cache per token | 7,680 values over all layers (15 KiB in bf16) |

From the architecture diagram:

- 52 blocks, 92 sublayers: 40 Gated DeltaProduct and 12 sparse MQA mixers; 36 latent MoE layers, 4 dense FFNs (blocks 1-2 and 51-52) and 12 blocks with no FFN
- Gated DeltaProduct: 40 heads, 128 dims per query/key, 64 per value, Conv1D kernel 4, 3 Householder (delta-rule) updates per token, RMSNorm and SiLU output gate
- Sparse MQA: 32 query heads, 1 KV head, 256 dims per head, NoPE, 8 indexer heads of size 128 picking up to 2,048 tokens per query
- 3 residual streams with pre-RMSNorm
- Shortcut latent MoE: sigmoid router reads the input before the mixer; routed path down-projects 5,632 to 1,536, 10 of 512 experts (width 7,168), RMSNorm and up-projects back; 1 shared expert (7,168) on the input after the mixer; clamped squared ReLU; dense FFN 5,632 to 22,528

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>262,144 × 5,632"]
  subgraph BLK["Decoder block × 52"]
    direction TB
    R1["mHC pre<br/>3 streams → 1"]
    N1["RMSNorm 1"]
    R1 --> N1
    M1a["Gated DeltaProduct"]
    N1 -- "most layers" --> M1a
    M1b["Multi-query attention<br/>NoPE, sparse (indexer top-k)"]
    N1 -- "some layers" --> M1b
    A1(["mHC post<br/>+ residual"])
    M1a --> A1
    M1b --> A1
    R2["mHC pre<br/>3 streams → 1"]
    N2["RMSNorm 2"]
    R2 --> N2
    F1["LatentMoE (ReLU² MLP experts)<br/>10 of 512 routed + 1 shared<br/>expert width 7,168<br/>latent width 1,536"]
    N2 --> F1
    A2(["mHC post<br/>+ residual"])
    F1 --> A2
    A1 --> R2
    A1 -. residual .-> A2
    SC["Shortcut MoE"]
    A1 -.-> SC
    SC -.-> A2
  end
  EMB --> R1
  EMB -. residual .-> A1
  A2 --> HD["mHC head (3 → 1)"]
  HD --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 262,144 logits"]
  OUT --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### Step-by-step walkthrough: one sentence through Mistral 5 Flash Preview (422B-A24B)

*The cat sat on the mat* through Mistral 5 Flash Preview (422B-A24B), one operation at a time: each step gives Mistral 5 Flash Preview (422B-A24B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Mistral 5 Flash Preview (422B-A24B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 5,632 |
| $L$ | number of decoder layers | 52 |
| $\lvert V\rvert$ | vocabulary size | 262,144 |
| $n_h$ | query heads per attention layer | 32 |
| $n_{kv}$ | key/value heads per attention layer | not given |
| $d_h$ | width of one attention head | not given |
| $d_{ff}$ | hidden width of the dense feed-forward network | 22,528 |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 512, 10 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Mistral 5 Flash Preview (422B-A24B)'s vocabulary size ($262{,}144$ entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Mistral 5 Flash Preview (422B-A24B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: $262{,}144$ × $5{,}632$ = 1.48B numbers (2.8 GiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 5{,}632)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Mistral 5 Flash Preview (422B-A24B) the same lookup returns $5{,}632$ numbers per token.

```python
tok_emb = nn.Embedding(262144, 5632)   # W_E: |V| x d_model
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 5632)
```

#### Step 3. Position information

**No explicit positions (NoPE).** Nothing is added or rotated. The causal mask (Step 5) still breaks the symmetry: *cat* can only see *The* and itself while *mat* sees all six tokens, and the network learns to infer position from that.

The recurrent layers (Gated DeltaProduct) need no position signal at all: they process tokens strictly in order, so order is built into their state.

#### Step 4. Normalization

**Mistral 5 Flash Preview (422B-A24B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 105 norm layers, each with its own $5{,}632$ learned gains $\gamma$ (591.36k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=5632, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal self-attention**
1. Project the normalized tokens to queries, keys and values and split them into heads.
2. Score every query against every earlier key: $S = QK^{\top}/\sqrt{d_h}$, add the causal mask, softmax each row.
3. Average the value vectors with those weights, merge the heads, project back to $d_{\text{model}}$ and add to the residual stream.

**Sparse selection.** A small, cheap indexer first scores all earlier tokens for each query and keeps only the top-scoring ones; full attention then runs on that subset. With 6 tokens everything is kept; at 100k tokens this saves most of the work.

Worked example, one head, the row for *mat*: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ give softmax weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$; *cat*'s row has only *The* and *cat* visible.

Its Gated DeltaProduct layers replace attention with a recurrent memory. For each head they keep a state matrix $S_t$ of fixed size $d_k \times d_v$ and, token by token:
1. compute a key $k_t$, value $v_t$, query $q_t$ and gates from the token (shapes $(1, d_k)$, $(1, d_v)$, $(1, d_k)$);
2. update the state: decay it with a gate $\alpha_t \in (0, 1)$, then write the new association, $S_t = \alpha_t S_{t-1} + \text{(write of } k_t, v_t)$; in the delta-rule variants the write first erases what was stored under $k_t$: $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^{\top}) + \beta_t k_t v_t^{\top}$;
3. read the output $o_t = S_t^{\top} q_t$, gate it and project it back to $d_{\text{model}}$.

For our sentence: *The* writes into an empty state, *cat* reads what *The* wrote and adds itself, and so on to *mat*. The state has the same size after 6 tokens as after 1M (the full context), so these layers need no growing KV cache.

#### Step 6. Feed-forward network

Each token goes through Mistral 5 Flash Preview (422B-A24B)'s feed-forward network on its own; tokens do not interact in this step.

**Algorithm 5 · ReLU² feed-forward** (input $\bar h$, shape $(1,\ 6,\ 5{,}632)$)
1. Up projection: $u = \bar h W_1 + b_1$, shape $(1,\ 6,\ 22{,}528)$ (4 × wider).
2. Activation: $a = \mathrm{ReLU}(u)^2$.
3. Down projection: $y = a W_2 + b_2$, back to $(1,\ 6,\ 5{,}632)$.
4. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{ReLU}(2)^2 = 4$, $\mathrm{ReLU}(-2)^2 = 0$: negative inputs switch a unit off completely.

Cost: two matrices of $5{,}632 \times 22{,}528$ = 253.76M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (507.51M FLOPs for each of our 6 tokens).

```python
up, down = nn.Linear(5632, 22528), nn.Linear(22528, 5632)
y = down(torch.relu(up(h_bar))**2)      # (1, 6, 22528) inside, (1, 6, 5632) out
h = h + y
```

**Algorithm 5b · Mixture of experts.** In Mistral 5 Flash Preview (422B-A24B) the FFN is a mixture of experts. Each MoE layer holds 512 experts of width 7,168.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 512)$.
2. **Select.** Keep the top 10 scores per token: an index tensor of shape $(1,\ 6,\ 10)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small ReLU² MLP, and sum their outputs with the weights; add the output of the 1 shared expert, which every token uses.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

Cost in Mistral 5 Flash Preview (422B-A24B): one expert has 80.74M parameters, so one MoE layer stores 41.34B in routed experts, but each token runs only 11 experts (888.14M).

```python
logits = router(h_bar)                          # (1, 6, 512)
weights, idx = logits.softmax(-1).topk(10, dim=-1)   # (1, 6, 10) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
y = y + shared_expert(h_bar)
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, the mixer of Step 5 (attention or recurrent), add; normalize, feed-forward, add. Mistral 5 Flash Preview (422B-A24B) stacks 52 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 5{,}632)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 52
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size=262144,
    d_model=5632,
    n_layers=52,
    n_heads=32,
    n_kv_heads=?,
    head_dim=?,
    d_ff=22528,
    n_experts=512,
    top_k=10,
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

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1,\ 6,\ 262{,}144)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Mistral 5 Flash Preview (422B-A24B) has a separate output matrix with 1.48B more parameters, so input and output token vectors can differ.

**Step 8.2 · Probabilities.** A softmax over the $262{,}144$ logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Mistral 5 Flash Preview (422B-A24B) runs again; the recurrent layers carry their state forward and the attention layers keep their KV cache, so each new step processes only the new token.

**Multi-token prediction.** Mistral 5 Flash Preview (422B-A24B) has an extra head that also predicts the token after next during training; at inference it drafts tokens that the main model verifies in one pass.

```python
logits = final_norm(h) @ W_U                # (1, 6, 262144)
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 422.1B parameters, 24.1B active per token; stored in bf16 (2 bytes each) that is about 786.2 GiB.
- **KV cache:** 7,680 numbers per token over all layers (15.0 KiB in bf16); our 6 tokens use 46,080 numbers, and its full 1M-token context would use 15.0 GiB.
- **Training compute:** using $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 24.1B$ active parameters and $D = 30T$ tokens give $C \approx 4.34 \times 10^{24}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262,144 and $d_{\text{model}} = 5{,}632$.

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

Mistral 5 Flash Preview (422B-A24B) interleaves softmax attention with linear-time mixers: *Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 32 query heads.*.

#### Attention: MQA (multi-query attention)

All query heads share a single key/value head ($n_{kv} = 1$). Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{1} = \bar h\, W^K_{1},\quad V_{1} = \bar h\, W^V_{1},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{1}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{1},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

where

- $Q_i$: queries of head $i$ (one $d_h$-wide row per token)
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $W^Q_i, W^K, W^V$: learned query / key / value projections, $d_{\text{model}} \times d_h$ each
- $K_{g(i)}$: keys read by query head $i$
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

**Why this design:** All 32 query heads share one key/value head, so the KV cache holds a single head per layer, 32 times less than one per query head.

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

**Why this design:** Without explicit positions, the causal mask alone still tells a token what came before it. Dropping positional signals can help a model generalize to contexts longer than it was trained on.

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions:

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

where

- $I_{t,s}$: indexer score: how relevant key $s$ looks to query $t$
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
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

#### Token mixer: Gated DeltaProduct

DeltaProduct applies $n_r$ delta-rule (Householder) updates per token instead of one, which gives a more expressive state transition:

$$
S_{t,0} = \alpha_t S_{t-1},\qquad S_{t,j} = S_{t,j-1}\big(I - \beta_{t,j} k_{t,j}k_{t,j}^{\top}\big) + \beta_{t,j} v_{t,j}k_{t,j}^{\top},\quad j = 1..n_r
$$

$$
S_t = S_{t,n_r},\qquad o_t = S_t\, q_t
$$

where

- $\alpha_t$: decay gate: how much old memory survives
- $a_t$: data-dependent decay of the state, between 0 and 1
- $S_t$: recurrent state matrix ($d_k \times d_v$) that replaces the KV cache
- $S_{t,j}$: state after the $j$-th Householder update of token $t$
- $\beta_t$: write strength of the delta-rule update
- $k_t$: key of token $t$ (where to write in the state)
- $n_r$: number of Householder (delta-rule) steps per token
- $q_t$: query of token $t$ (what to read from the state)

**Why this design:** Several Householder updates per token make the state transition more expressive than one rank-1 update, which improves state tracking at a modest extra cost.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 5{,}632$, $d_{ff} = 22{,}528$. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection.

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $10$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 7{,}168$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 1{,}536$ (from $d_{\text{model}} = 5{,}632$). The shared expert stays at full width. The MoE is a shortcut branch: it reads the stream earlier in the block and its output is added at the end of the block, so it runs in parallel with the attention sublayers (section 5).

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 10),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

where

- $s_j$: router score of expert $j$
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $W_{\downarrow}, W_{\uparrow}$: down- and up-projection around the latent experts
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token
- $d_{\ell}$: latent width the routed experts run in
- $\ell$: layer index

**Why this design:** Each token runs 10 of 512 routed experts plus 1 shared expert, so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs. The shared expert handles what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Shortcut MoE

The MoE branch reads the stream part-way through the block, and its output is added only at the end, so it overlaps with the dense sublayers in between:

$$
h^{(\ell)} = \mathrm{DenseSublayers}\big(h^{(\ell-1)}\big) + \mathrm{MoE}\big(\mathrm{RMSNorm}(h^{\text{mid}})\big)
$$

where

- $\mathrm{DenseSublayers}$: the block's attention and dense-FFN sublayers
- $h^{\text{mid}}$: residual stream part-way through the block

**Why this design:** Starting the MoE early and adding its result late lets its expert communication overlap with the dense sublayers, which hides most of the MoE latency.

### Manifold-constrained hyper-connections (mHC)

The residual stream widens to $n = 3$ parallel streams $H \in \mathbb{R}^{n\times d}$. Learned maps read from the streams, write to them, and mix them. The mixing matrix is kept doubly stochastic (Sinkhorn), so the signal norm stays stable:

$$
H^{(\ell)} = \mathcal{H}^{\text{res}}_\ell\, H^{(\ell-1)} + (\mathcal{H}^{\text{post}}_\ell)^{\top}\, F\big(\mathcal{H}^{\text{pre}}_\ell H^{(\ell-1)}\big),\qquad \mathcal{H}^{\text{res}}_\ell \in \text{Birkhoff polytope}
$$

where

- $H^{(\ell)}$: the $n$ parallel residual streams after layer $\ell$
- $\mathcal{H}^{\text{res}}_\ell$: stream-mixing matrix (doubly stochastic)
- $\mathcal{H}^{\text{pre}}_\ell, \mathcal{H}^{\text{post}}_\ell$: maps that read the sublayer input from the streams and write its output back
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

Before the final norm an mHC head mixes the 3 streams back into one (3 to 1).

**Why this design:** Widening the residual stream into several streams increases its capacity. Constraining the mixing matrix to be doubly stochastic stops the signal from growing or shrinking across many layers.

### 6. Layer stack

Layer mix: **52 blocks (40 Gated DeltaProduct + 12 sparse MQA). 36 use shortcut latent MoE, 4 use a dense FFN, and 12 skip the FFN.**.

$$
h^{(52)} = \big(\mathrm{Block}_{52} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 7,680 cached values over all layers, 15 KiB in bf16.

Each of the 12 sparse MQA layers stores a 256-element key, a 256-element value, and a 128-element indexer key per token. The estimate excludes the fixed-size Gated DeltaProduct state and the multi-token predictor. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

**Why this design:** Predicting several tokens ahead gives a denser training signal, and the extra heads can propose draft tokens that the main model verifies in one pass, which speeds up generation.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html#mistral-5-flash)
- [Model configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/params.json)
- [Model license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md)
- [Estimate memory for Mistral 5 Flash Preview 422B-A24B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-5-flash-preview-422b-a24b)

---
Source: [Mistral 5 Flash Preview (422B-A24B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-5-flash-preview-422b-a24b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
