# Inkling 2 Mini (26.4B)

**Thinking Machines Lab** · Released 2026-11-20 · #132 of 152 (oldest → newest)

> Inkling 2 Mini runs its middle 12 layers three times with shared weights. The first and last six layers each run once, giving 48 layer applications per token from 24 distinct layers.

[![Inkling 2 Mini (26.4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-mini.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-mini.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 26.4B total, 3.4B unique active (12.9% active), 5.4B weight activations per token |
| Context (tokens) | 1,048,576 |
| Vocabulary | 200,058 (padded to 201,024) |
| License | Apache License 2.0 |
| Model release date | 2026-11-20 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with learned relative-position bias, 24 query heads, and 8 KV heads |
| Layer mix | 5 sliding-window (1,024 tokens) + 1 global GQA per block |
| KV cache / token (bf16) | 192 KiB · High |
| Key detail | All three passes start from the output of layers 1–6. Passes two and three also receive a gated message from the previous pass. Each MoE layer selects 8 of 128 experts per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 1T tokens after expert pruning During mid-training, each layer went from 384 experts to 128. The remaining experts trained on 1T tokens distilled from a larger Inkling model. The full pretraining token count is undisclosed. ([Pruning and healing](https://thinkingmachines.ai/news/inkling-2-mini/#pruning-and-healing)) |
| Post-training methods | SFT, RL, Distillation Supervised fine-tuning was followed by 2.2T tokens of RL over 2,000 steps. The team also used on-policy distillation for alignment. ([Training overview](https://thinkingmachines.ai/news/inkling-2-mini/#training-inkling-2-mini)) |
| AA Intelligence Index v5.1 | Total score 19.0 Knowledge Work 36.9 Coding 11.3 Science 0.9 General 27.0 |
| AA Intelligence Index v5.0.2 | Total score 20.1 Knowledge Work 34.6 Coding 11.3 Science 7.7 General 27.0 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,304 |
| $L$ (decoder layers) | 24 |
| $n_h$ (query heads) | 24 |
| $n_{kv}$ (KV heads) | 8 |
| $w$ (sliding window) | 1,024 tokens |
| Experts per MoE layer | 8 of 128 routed |
| $d_{ff}^{(e)}$ (expert width) | 1,152 |
| $\lvert V\rvert$ (vocabulary) | 200,058 |
| Context | 1M |
| KV cache per token | 98,304 values over all layers (192 KiB in bf16) |

From the architecture diagram:

- Looped stack: layers 1-6 run once, the same 12 middle layers run 3 passes (gated message on passes 2-3), layers 19-24 run once; 24 distinct layers, 48 applications
- Gated GQA: 24 query heads, 8 KV heads, 5 local (window 1,024) then 1 global; learned relative-position bias, K/V short convs, Q/K L2 clip, V norm
- Short conv (kernel 4) after attention and after MoE; Embedding RMSNorm; logit softcap 30
- Block Attention Residuals: 4 AttnRes blocks of 6 layers, over token embeddings and earlier block sums; global layers mix Q, K, V inputs separately
- MoE: 8 of 128 experts (width 1,152), no shared; softcapped SiLU SwiGLU; 3.4B unique active, 5.4B weight activations per token

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>200,058 × 2,304"]
  EMB --> EN["RMSNorm"]
  subgraph BLK["Block × 24, 3 passes"]
    direction TB
    R1["AttnRes: weighted mix<br/>of earlier block outputs"]
    N1["RMSNorm 1"]
    R1 --> N1
    M1a["Gated short conv"]
    N1 -- "5 of every 6 layers" --> M1a
    M1b["Gated grouped-query attention<br/>24 query heads / 8 KV heads"]
    N1 -- "every 6th layer" --> M1b
    C1["Short conv (kernel 4)"]
    M1a --> C1
    M1b --> C1
    A1(["⊕ add to<br/>block sum"])
    C1 --> A1
    R2["AttnRes: weighted mix<br/>of earlier block outputs"]
    N2["RMSNorm 2"]
    R2 --> N2
    F1["MoE (SwiGLU experts)<br/>8 of 128 routed<br/>expert width 1,152"]
    N2 --> F1
    C2["Short conv (kernel 4)"]
    F1 --> C2
    A2(["⊕ add to<br/>updated sum"])
    C2 --> A2
    A1 --> R2
    A1 -. residual .-> A2
  end
  EN --> R1
  EN -. residual .-> A1
  A2 --> FA["Final block AttnRes"]
  FA --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 200,058 logits"]
  OUT --> CAP["Logit soft-cap (30)"]
  CAP --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Inkling 2 Mini (26.4B)

*The cat sat on the mat* through Inkling 2 Mini (26.4B), one operation at a time: each step gives Inkling 2 Mini (26.4B)'s algorithm, the tensor shape after every operation with its real sizes, a PyTorch snippet, and a small worked example. Toy vectors are made up and kept to 4 numbers so they can be checked by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Inkling 2 Mini (26.4B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 2,304 |
| $L$ | number of decoder layers | 24 |
| $\lvert V\rvert$ | vocabulary size | 200,058 |
| $n_h$ | query heads per attention layer | 24 |
| $n_{kv}$ | key/value heads per attention layer | 8 |
| $d_h$ | width of one attention head | 96 (assumed $d_{\text{model}}/n_h$; the diagram does not give it) |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 128, 8 |

#### Step 1. Tokenize the text

**Tokenizer:** the diagram gives Inkling 2 Mini (26.4B)'s vocabulary size ($200{,}058$ entries) but not the tokenizer itself, so only the vocabulary size is used below.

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

Each id selects one row of Inkling 2 Mini (26.4B)'s embedding matrix: a table lookup, nothing is computed.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: $200{,}058$ × $2{,}304$ = 460.93M numbers (879.2 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 2{,}304)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, that row is the vector for *cat*; in Inkling 2 Mini (26.4B) the same lookup returns $2{,}304$ numbers per token.

```python
tok_emb = nn.Embedding(200058, 2304)   # W_E: |V| x d_model
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 2304)
h = embed_norm(h)                       # extra norm right after the embedding
```

#### Step 3. Position information

**Learned relative position bias.** No vector is added. Each head instead adds a learned bias $b_i(t - s)$ to the attention score between query position $t$ and key position $s$, with distances grouped into buckets. The score from *mat* ($t = 5$) to *cat* ($s = 1$) gets the bias for distance 4, wherever in the text the pair occurs.

#### Step 4. Normalization

**Inkling 2 Mini (26.4B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 49 norm layers, each with its own $2{,}304$ learned gains $\gamma$ (112.9k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=2304, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

#### Step 5. Mixing information across tokens

**Algorithm 4 · Causal grouped-query self-attention in Inkling 2 Mini (26.4B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 2{,}304)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{2{,}304 \times 2{,}304}$ and $W_K, W_V \in \mathbb{R}^{2{,}304 \times 768}$. Shapes: $Q$ $(1,\ 6,\ 2{,}304)$, $K$ and $V$ $(1,\ 6,\ 768)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 24,\ 6,\ 96)$, $K$ and $V$ $(1,\ 8,\ 6,\ 96)$ (batch, heads, tokens, head width).
3. **Position.** The learned distance bias $b_i(t - s)$ is added to the scores in step 5.
4. **Share key/value heads.** Each of the 8 KV heads serves 3 query heads, so $K$ and $V$ are repeated to $(1,\ 24,\ 6,\ 96)$. Only the 8 distinct heads are stored in the KV cache.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{96} = 9.8$: shape $(1,\ 24,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 24,\ 6,\ 96)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 2{,}304)$ and multiply by $W_O \in \mathbb{R}^{2{,}304 \times 2{,}304}$, giving $(1,\ 6,\ 2{,}304)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 5.31M, $W_K$ and $W_V$ 1.77M each, $W_O$ 5.31M, so 14.16M parameters, or 339.74M over all 24 layers if every layer uses this attention.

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

**Sliding window.** In Inkling 2 Mini (26.4B)'s local layers the mask also hides keys more than $1{,}024$ positions back: $M_{ts} = -\infty$ unless $t - 1{,}024 < s \le t$. Our 6 tokens all fit, so nothing changes here, but at the end of its 1M-token context a local layer still sees only the last $1{,}024$ tokens; the global layers still see everything, and their outputs carry distant information forward.

**Output gate.** Before step 9 each head's output is multiplied element-wise by $\sigma(\bar h W_G)$, a sigmoid gate computed from the token, so a head can switch itself off for that token.

```python
q = (h_bar @ W_q).view(B, T, 24, 96).transpose(1, 2)    # (1, 24, 6, 96)
k = (h_bar @ W_k).view(B, T, 8, 96).transpose(1, 2)    # (1, 8, 6, 96)
v = (h_bar @ W_v).view(B, T, 8, 96).transpose(1, 2)    # (1, 8, 6, 96)
k = k.repeat_interleave(3, dim=1)                        # (1, 24, 6, 96)
v = v.repeat_interleave(3, dim=1)
scores = q @ k.transpose(-2, -1) / 96 ** 0.5              # (1, 24, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
# local layers also mask keys older than the window: s <= t - 1024
attn = scores.softmax(dim=-1)                              # rows sum to 1
o = (attn @ v).transpose(1, 2).reshape(B, T, 2304)      # (1, 6, 2304)
h = h + o @ W_o                                           # (1, 6, 2304)
```

#### Step 6. Feed-forward network

Each token goes through Inkling 2 Mini (26.4B)'s feed-forward network on its own; tokens do not interact in this step.

Inkling 2 Mini (26.4B) has no dense FFN: every layer uses the mixture of experts below, and each expert is exactly this network with $d_{ff}$ = expert width = 1{,}152.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 2{,}304)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 1{,}152)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 2{,}304)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost of one expert: three matrices of $2{,}304 \times 1{,}152$ = 7.96M parameters per expert, and about $2 \times$ that many multiply-adds per token (15.93M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(2304, 1152, bias=False)   # gate
W3 = nn.Linear(2304, 1152, bias=False)   # up
W2 = nn.Linear(1152, 2304, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 1152) inside, (1, 6, 2304) out
h = h + y
```

**Algorithm 5b · Mixture of experts.** In Inkling 2 Mini (26.4B) the FFN is a mixture of experts. Each MoE layer holds 128 experts of width 1,152.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 128)$.
2. **Select.** Keep the top 8 scores per token: an index tensor of shape $(1,\ 6,\ 8)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small SwiGLU MLP, and sum their outputs with the weights.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

Cost in Inkling 2 Mini (26.4B): one expert has 7.96M parameters, so one MoE layer stores 1.02B in routed experts, but each token runs only 8 experts (63.7M).

```python
logits = router(h_bar)                          # (1, 6, 128)
weights, idx = logits.softmax(-1).topk(8, dim=-1)   # (1, 6, 8) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
h = h + y
```

#### Step 7. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. Inkling 2 Mini (26.4B) stacks 24 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 2{,}304)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 24
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$.

```python
config = dict(
    vocab_size=200058,
    d_model=2304,
    n_layers=24,
    n_heads=24,
    n_kv_heads=8,
    head_dim=96,
    n_experts=128,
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
    for block in blocks:                 # 24 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 8: (B, T, |V|) logits
```

#### Step 8. Unembedding: from hidden state to the next token

**Step 8.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1,\ 6,\ 200{,}058)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Inkling 2 Mini (26.4B) has a separate output matrix with 460.93M more parameters, so input and output token vectors can differ.

**Soft-capping.** The logits are squashed: $z \leftarrow c \tanh(z / c)$ with $c = 30$. A raw logit of 50 becomes $27.9$; no logit can exceed 30.

**Step 8.2 · Probabilities.** A softmax over the $200{,}058$ logits of the last row gives the next-token distribution, $P(v) = e^{z_v} / \sum_u e^{z_u}$.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$.

**Step 8.3 · Decode and continue.** The chosen id is turned back into text by mapping it back to its text piece. It is appended to the input and Inkling 2 Mini (26.4B) runs again; the keys and values of earlier tokens stay in the KV cache, so each new step processes only the new token.

```python
logits = final_norm(h) @ W_U                # (1, 6, 200058)
logits = 30 * torch.tanh(logits / 30)      # soft-cap
probs = logits[:, -1].softmax(-1)            # next-token distribution after 'mat'
```

#### Step 9. Model card arithmetic
- **Weights:** 26.4B parameters; stored in bf16 (2 bytes each) that is about 49.2 GiB.
- **KV cache:** 98,304 numbers per token over all layers (192.0 KiB in bf16); our 6 tokens use 589,824 numbers, and its full 1M-token context would use 192.0 GiB.
- **Training compute:** using $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 26.4B$ parameters and $D = 1T$ tokens give $C \approx 1.58 \times 10^{23}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 200,058 and $d_{\text{model}} = 2{,}304$. The embedding then passes through a RMSNorm before the first block:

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

Inkling 2 Mini (26.4B) interleaves softmax attention with linear-time mixers: *Gated GQA with learned relative-position bias, 24 query heads, and 8 KV heads*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $24$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Position: learned relative bias

Each head adds a learned bias indexed by the query–key distance:

$$
S_{i,ts} \leftarrow S_{i,ts} + b_i(t - s)
$$

where

- $b_i(t-s)$: learned bias of head $i$ for query-key distance $t-s$

**Why this design:** A bias per distance lets each head learn how quickly its attention should fall off with distance.

#### Sliding-window attention

Local and global layers alternate 5:1: 5 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 1{,}024
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Local layers attend only to the last 1,024 tokens, so their cost and KV cache stay constant however long the context gets; with the 5:1 local:global pattern, the global layers carry information across longer distances.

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
- $\mathrm{out}$: the sublayer's output

**Why this design:** A convolution over the last few tokens gives cheap local context (like n-gram features), which frees attention layers to focus on long-range structure.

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

Each MoE layer holds $128$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. Each routed expert has width $d_{ff}^{(e)} = 1{,}152$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x)
$$

where

- $s_j$: router score of expert $j$
- $W_r$: router weight matrix
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)

**Why this design:** Each token runs 8 of 128 routed experts, so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\ell$: layer index
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Short convolution on sublayer outputs

A depthwise causal convolution with kernel 4 follows the attention output and the MoE output, before each residual add:

$$
h \leftarrow h + \mathrm{Conv}_4\big(F(\mathrm{Norm}(h))\big),\qquad \mathrm{Conv}_4(y)_t = \sum_{j=0}^{3} w_j \odot y_{t-j}
$$

where

- $h$: the token's residual-stream vector being updated in place
- $\mathrm{Conv}_4$: causal depthwise convolution with kernel size 4
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $y$: input sequence of the convolution

**Why this design:** A convolution over the last few tokens gives cheap local context (like n-gram features), which frees attention layers to focus on long-range structure.

### Block attention residuals

Each sublayer input is a learned softmax-weighted mix of the earlier block outputs $m_0..m_{j-1}$ (and the current partial sum), rather than their plain sum. The layers are grouped into 4 blocks; $m_0$ is the token embedding and $m_i$ the summary of block $i$. A final block AttnRes mixes all summaries before the last norm.

$$
h^{\text{in}}_{j} = \sum_{i<j} \alpha_{j,i}\, m_i,\qquad \alpha_{j,\cdot} = \mathrm{softmax}_i\big((q^{\text{res}}_j)^{\top}\,\mathrm{RMSNorm}(m_i)\big)
$$

where

- $h^{\text{in}}_j$: input of sublayer $j$ after the depth-wise attention
- $\alpha_{j,i}$: weight sublayer $j$ gives to earlier block output $i$
- $m_i$: output summary of block $i$ ($m_0$ is the embedding)
- $q^{\text{res}}_j$: learned query of sublayer $j$ over depth

**Why this design:** Instead of summing every earlier output equally, each layer learns which earlier depths to listen to, so useful early features are not drowned out in very deep stacks.

### Looped (recurrent-depth) stack

The same block weights $\theta$ are applied for $P = 3$ passes. Some models re-inject the input-stack output $\eta$ before each pass:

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

Layer mix: **5 sliding-window (1,024 tokens) + 1 global GQA per block**. With a 5:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 6 = 0$, and the sliding-window attention otherwise.

KV cache per token (from the gallery's memory calculator): 98,304 cached values over all layers, 192 KiB in bf16.

Each of the 48 layer applications keeps its own KV cache. The estimate assumes full retention before sliding-window eviction and excludes the optional drafter and fixed-size short-convolution state.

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

Logits are soft-capped at $\mathrm{cap} = 30$ before the softmax:

$$
z \leftarrow \mathrm{cap} \cdot \tanh(z / \mathrm{cap})
$$

where

- $\mathrm{cap}$: logit soft-cap value

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)
- [Technical report](https://thinkingmachines.ai/model-card/inkling-2-mini/)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Inkling 2 Mini](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=inkling-2-mini)

---
Source: [Inkling 2 Mini (26.4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-mini/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
