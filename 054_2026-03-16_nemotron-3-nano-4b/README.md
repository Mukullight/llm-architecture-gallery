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

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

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

### Step-by-step walkthrough: one sentence through Nemotron 3 Nano (4B)

This section follows the sentence *The cat sat on the mat* through Nemotron 3 Nano (4B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

Nemotron 3 Nano (4B) uses a subword (BPE-style) tokenizer with a fixed vocabulary. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 3,136 numbers per vocabulary entry. Looking up the 6 token ids picks 6 rows, giving a $6 \times 3{,}136$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

#### Step 3. Add position information

No explicit position signal is used in attention (NoPE). The causal mask in Step 5 still gives order: *cat* can only attend to *The* and itself, *mat* to all six tokens, and the network learns to infer positions from that.

The recurrent (linear-time) layers need no position signal at all: they process the tokens strictly in order, so the order is built into their running state.

#### Step 4. Normalize

Nemotron 3 Nano (4B) uses **RMSNorm**. Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 85 norm layers, each with its own 3,136 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

#### Step 5. Mix information across tokens

In an attention layer of Nemotron 3 Nano (4B), every 5 query heads share one key/value head (GQA). Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

Its Mamba-2 layers work differently: they read the tokens left to right and keep a fixed-size memory state. *The* writes into the state, then *cat* reads from it and writes again, and so on. The state has the same size after 6 tokens as after 100,000, which is why these layers need no growing key/value cache.

The mixer's output (shape $6 \times 3{,}136$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through the same ReLU² feed-forward network on its own ($6 \times 3{,}136 \to 6 \times 12{,}544 \to 6 \times 3{,}136$); tokens do not interact here. The wide middle layer is where most of the parameters, and much of the stored knowledge, sit.

Toy values: $\mathrm{ReLU}(2)^2 = 4$ and $\mathrm{ReLU}(-2)^2 = 0$, so negative inputs switch a unit off completely.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and Nemotron 3 Nano (4B) repeats the block 42 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like Nemotron 3 Nano (4B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$. The result is one logit per vocabulary entry for each of the 6 positions: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

While generating, the keys and values of past tokens are cached so they are not recomputed: 8,192 numbers per token across all layers, so our 6-token sentence occupies 49,152 cached numbers (96 KiB in bf16).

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
