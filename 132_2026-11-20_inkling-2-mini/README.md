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

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart below redraws the architecture diagram as the path a token takes through the model.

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

**Why this design:** RMSNorm keeps only the rescaling part of LayerNorm. It costs less, has no bias, and in practice trains as stably, which is why nearly every modern decoder uses it.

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

**Why this design:** Grouped-query attention sits between MHA and MQA: groups of query heads share one KV head, so the KV cache shrinks by $n_h / n_{kv}$ while quality stays close to full multi-head attention.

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

**Why this design:** Most useful context is local. Restricting most layers to a window of $w$ tokens keeps their cost and cache constant in the context length, while the few global layers still connect distant tokens.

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

**Why this design:** The gate branch decides, per hidden unit, how much of the up-projection passes through. Gated MLPs consistently beat plain ones at the same parameter count.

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

**Why this design:** An MoE layer stores many expert FFNs but runs only $k$ of them per token, so total capacity grows with $E$ while compute per token stays close to that of one small FFN. A shared expert learns what every token needs, leaving the routed experts free to specialise.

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

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

where

- $z$: vector of vocabulary logits
- $L$: number of decoder layers
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $v$: a vocabulary entry
- $u$: summation index over the vocabulary
- $e$: Euler's number (base of the natural exponential)
- $\tau$: sampling temperature (lower is more deterministic)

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
