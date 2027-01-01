# xLSTM (7B)

**NXAI** · Released 2025-03-17 · #10 of 152 (oldest → newest)

> Recurrent 7B language model that replaces self-attention with xLSTM blocks built around matrix memory.

[![xLSTM (7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xlstm-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xlstm-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 7B parameters |
| Context (tokens) | No explicit limit |
| License | NXAI Community License Agreement |
| Model release date | 2025-03-17 |
| Decoder type | Recurrent |
| Attention | No self-attention; mLSTM recurrent layers with matrix memory |
| Layer mix | 32 mLSTM |
| KV cache / token (bf16) | 0 B · No cache |
| Key detail | Stateful recurrent architecture aimed at fast long-context inference without an explicit context window. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~2.3T tokens DCLM and selected high-quality data. ([Model card](https://huggingface.co/NX-AI/xLSTM-7b)) |
| Post-training methods | None (base model) The linked xLSTM-7b release is a pretrained completion model. ([Model card](https://huggingface.co/NX-AI/xLSTM-7b)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart below redraws the architecture diagram as the path a token takes through the model.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 32 |
| $d_{ff}$ (dense FFN width) | 10,944 |
| $\lvert V\rvert$ (vocabulary) | 50k |
| Context | 8k training, no fixed limit |

From the architecture diagram:

- mLSTM layer: Q, K, V from linear projections; forget gate through a sigmoid, input gate through exp
- mLSTM output passes RMSNorm, then is multiplied by a sigmoid output gate and projected by a final linear layer
- Each block is pre-norm: RMSNorm 1 then the xLSTM mixer, RMSNorm 2 then a SwiGLU FFN

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>50k × 4,096"]
  subgraph BLK["Decoder block × 32"]
    direction TB
    N1["RMSNorm 1"]
    M1["mLSTM"]
    N1 --> M1
    A1(("⊕"))
    M1 --> A1
    N2["RMSNorm 2"]
    F1["Feed-forward (SwiGLU)<br/>d_ff = 10,944"]
    N2 --> F1
    A2(("⊕"))
    F1 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 50k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 50k and $d_{\text{model}} = 4{,}096$.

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

### 3. Token mixer: mLSTM (matrix-memory LSTM)

xLSTM replaces attention with a recurrent matrix memory. Exponential input and forget gates write outer products into $\mathcal{C}_t$:

$$
\mathcal{C}_t = f_t\, \mathcal{C}_{t-1} + i_t\, v_t k_t^{\top},\qquad \nu_t = f_t\, \nu_{t-1} + i_t\, k_t
$$

$$
\tilde y_t = \frac{\mathcal{C}_t\, q_t}{\max\{|\nu_t^{\top} q_t|,\, 1\}},\qquad y_t = \omega_t \odot \tilde y_t,\qquad i_t = e^{\tilde\imath_t},\; f_t = \sigma(\tilde f_t)
$$

where

- $\mathcal{C}_t$: matrix memory of the mLSTM
- $t$: position of the current token (the query position)
- $i_t, f_t$: input and forget gates
- $v_t$: value vector of token $t$
- $k_t$: key of token $t$ (where to write in the state)
- ${}^{\top}$: transpose
- $\nu_t$: normalizer state (running sum of keys)
- $\tilde y_t$: normalized memory read-out
- $q_t$: query of token $t$ (what to read from the state)
- $y_t$: the mixer's output before the final projection
- $\omega_t$: output gate
- $a_t$: data-dependent decay of the state, between 0 and 1
- $e$: Euler's number (base of the natural exponential)
- $\tilde\imath_t, \tilde f_t$: gate pre-activations
- $h_t$: hidden state of token $t$
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$

**Why this design:** The matrix memory stores key-value associations like linear attention, and the exponential gates let the model overwrite old associations sharply when needed.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 4{,}096$, $d_{ff} = 10{,}944$. In formula form:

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

Layer mix: **32 mLSTM**.

$$
h^{(32)} = \big(\mathrm{Block}_{32} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (bf16, from the fact sheet): 0 B · No cache. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/)

## Further reading and tools

- [Model configuration](https://huggingface.co/NX-AI/xLSTM-7b/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2503.13427)
- [Model license](https://huggingface.co/NX-AI/xLSTM-7b/blob/main/LICENSE)
- [Estimate memory for xLSTM 7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xlstm-7b)

---
Source: [xLSTM (7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xlstm-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
