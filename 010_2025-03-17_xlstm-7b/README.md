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

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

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

### Step-by-step walkthrough: one sentence through xLSTM (7B)

This section follows the sentence *The cat sat on the mat* through xLSTM (7B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

xLSTM (7B) uses a subword (BPE-style) tokenizer with about 50k entries. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 4,096 numbers per vocabulary entry, so it is 50k × 4,096 and holds about 204.8M parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 4{,}096$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

#### Step 3. Add position information

xLSTM (7B) adds no position vector. Its recurrent layers read the tokens strictly in order and update a running state, so *cat* is processed after *The* and before *sat*; the order is built into the computation itself.

#### Step 4. Normalize

xLSTM (7B) uses **RMSNorm**. Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 65 norm layers, each with its own 4,096 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

#### Step 5. Mix information across tokens

xLSTM (7B)'s mLSTM layers work differently: they read the tokens left to right and keep a fixed-size memory state. *The* writes into the state, then *cat* reads from it and writes again, and so on. The state has the same size after 6 tokens as after 100,000, which is why these layers need no growing key/value cache.

The mixer's output (shape $6 \times 4{,}096$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through the same SiLU feed-forward network on its own ($6 \times 4{,}096 \to 6 \times 10{,}944 \to 6 \times 4{,}096$); tokens do not interact here. The wide middle layer is where most of the parameters, and much of the stored knowledge, sit.

Toy values: $\mathrm{SiLU}(2) = 2\,\sigma(2) \approx 1.762$ and $\mathrm{SiLU}(-2) \approx -0.238$. In the gated version the activated value multiplies a second projection: with gate input 2 and up value 0.5 the unit outputs $1.762 \times 0.5 = 0.881$.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and xLSTM (7B) repeats the block 32 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like xLSTM (7B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (4,096 × 50k). The result is one logit per vocabulary entry for each of the 6 positions: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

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
