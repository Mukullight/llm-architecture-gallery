# Nemotron 3 Nano (4B)

**NVIDIA** · Released 2026-03-16 · #54 of 152 (oldest → newest)

> Compact on-device hybrid that compresses Nemotron Nano 9B v2 into a mostly Mamba-2 stack with only four attention layers.

[![Nemotron 3 Nano (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-nano-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-nano-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| License | NVIDIA Nemotron Open Model License |
| Model release date | 2026-03-16 |
| Decoder type | Dense hybrid |
| Attention | GQA with NoPE in 4 attention layers |
| Layer mix | 4 GQA + 21 Mamba-2 + 17 FFN |
| KV cache / token (bf16) | 16 KiB · Very low |
| Key detail | Its 17 feed-forward blocks apply an up-projection, squared ReLU, and a down-projection. The separate Mamba-2 blocks have their own gate. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 213B recovery-distillation tokens Compressed from Nano 9B v2, descended from a 20T-token pretrained 12B model. The 4B recovery stages use 63B and 150B tokens; this is additional recovery training, not a from-scratch pretraining total. ([NVIDIA Nano 4B training details](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b), [NVIDIA Nemotron Nano 2 technical report](https://research.nvidia.com/labs/adlr/files/NVIDIA-Nemotron-Nano-2-Technical-Report.pdf)) |
| Post-training methods | Distillation, SFT, RLVR Compression recovery distillation, two SFT stages, and three RLVR stages for instruction following and tool use. ([NVIDIA Nano 4B training details](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 0.0 Science N/A General 7.1 |
| AA Intelligence Index v5.0.2 | Total score 1.8 Knowledge Work 0.2 Coding 0.0 Science 0.0 General 7.1 |
| AA Intelligence Index v4.3.2 | Total score 4.8 General 8.8 Scientific 2.4 Coding 8.0 Agents 0.1 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart below redraws the architecture diagram as the path a token takes through the model.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,136 |
| $L$ (decoder layers) | 42 |
| $n_h$ (query heads) | 40 |
| $n_{kv}$ (KV heads) | 8 |
| $d_{ff}$ (dense FFN width) | 12,544 |
| Context | 262,144 |
| KV cache per token | 8,192 values over all layers (16 KiB in bf16) |

From the architecture diagram:

- 42 layers: 21 Mamba-2, 17 FFN and 4 GQA attention layers, each its own residual layer
- GQA layers: 40 query heads, 8 KV heads, no positional encoding (NoPE)
- FFN layers are ungated: Linear 3,136 to 12,544, ReLU squared, Linear back
- Mamba-2 path: Linear, Conv1D, SSM state update, times a SiLU gate, RMSNorm, Linear

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding"]
  subgraph BLK["Decoder block × 42"]
    direction TB
    N1["RMSNorm"] --> S1["One sublayer per layer:<br/>Mamba-2 / attention / MoE"]
    S1 --> A1(("⊕"))
    X1["Mamba-2 or Grouped-query attention"] -.- S1
    X2["Feed-forward (ReLU² MLP)<br/>d_ff = 12,544"] -.- S1
  end
  EMB --> N1
  EMB -. residual .-> A1
  A1 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer"]
  OUT --> P("softmax → next-token probabilities")
```

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention.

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

**Why this design:** RMSNorm keeps only the rescaling part of LayerNorm. It costs less, has no bias, and in practice trains as stably, which is why nearly every modern decoder uses it.

### 3. Token mixers

Nemotron 3 Nano (4B) interleaves softmax attention with linear-time mixers: *GQA with NoPE in 4 attention layers*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $40$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

**Why this design:** Without explicit positions, the causal mask alone still tells a token what came before it. Dropping positional signals can help a model generalize to contexts longer than it was trained on.

#### Token mixer: Mamba-2 (selective SSM)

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
- $\xi_t$: the layer's input channels for token $t$
- $i_t, f_t$: input and forget gates
- $B_t$: write (input) vector: where token $t$ is stored in the state
- $y_t$: the mixer's output before the final projection
- $C_t$: read (output) vector: what is read out of the state
- $D$: learned skip connection from input to output
- $\mathrm{out}$: the sublayer's output
- $\mathrm{SiLU}$: sigmoid-weighted linear unit, $\chi\,\sigma(\chi)$
- $g_t$: output gate computed from the token
- $W^{\text{in}}, W^{\text{out}}$: input and output projections of the mixer
- $\mathrm{Conv1D}$: short causal depthwise convolution over recent tokens

**Why this design:** A state-space layer compresses the whole past into a fixed-size state. The data-dependent decay and step size let it decide per token what to keep, giving linear time and constant memory in the sequence length.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 3{,}136$, $d_{ff} = 12{,}544$. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection.

### 5. Decoder block and residual stream

In this stack the token mixers and the FFN/MoE layers are separate layers, not paired inside one block. Each layer $F$ (attention, Mamba or FFN/MoE) has its own pre-norm residual update:

$$
h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{Attn},\, \mathrm{Mamba},\, \mathrm{FFN/MoE}\}
$$

where

- $\ell$: layer index
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **4 GQA + 21 Mamba-2 + 17 FFN**.

$$
h^{(42)} = \big(\mathrm{Block}_{42} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 8,192 cached values over all layers, 16 KiB in bf16.

Recurrent layers keep a fixed-size state instead, whatever the context length.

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
- $\tau$: sampling temperature (lower is more deterministic)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b)
- [Model license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)
- [Estimate memory for Nemotron 3 Nano 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-nano-4b)

---
Source: [Nemotron 3 Nano (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-nano-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
