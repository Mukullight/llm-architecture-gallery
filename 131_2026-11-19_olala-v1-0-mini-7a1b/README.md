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

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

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

This section follows the sentence *The cat sat on the mat* through Olala v1.0 Mini (7A1B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

Olala v1.0 Mini (7A1B) uses a subword (BPE-style) tokenizer with $\lvert V\rvert = 151{,}936$. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 1,536 numbers per vocabulary entry, so it is 151,936 × 1,536 and holds 233.4M parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 1{,}536$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

The diagram shows an extra norm right after the embedding, so the vectors are normalized (Step 4) before the first layer sees them.

#### Step 3. Add position information

No explicit position signal is used in attention (NoPE). The causal mask in Step 5 still gives order: *cat* can only attend to *The* and itself, *mat* to all six tokens, and the network learns to infer positions from that.

The recurrent (linear-time) layers need no position signal at all: they process the tokens strictly in order, so the order is built into their running state.

#### Step 4. Normalize

Olala v1.0 Mini (7A1B) uses **RMSNorm**. The norm sits after each residual addition (post-norm). Counting the final norm before the output layer, that is 72 norm layers, each with its own 1,536 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector before the dot product, which keeps attention scores from growing too large.

#### Step 5. Mix information across tokens

In an attention layer of Olala v1.0 Mini (7A1B), each token is projected to a query, a key and a value. Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

A sigmoid output gate then scales each head's output between 0 and 1 before the heads are concatenated.

Its Mamba-3 layers work differently: they read the tokens left to right and keep a fixed-size memory state. *The* writes into the state, then *cat* reads from it and writes again, and so on. The state has the same size after 6 tokens as after 100,000, which is why these layers need no growing key/value cache.

The mixer's output (shape $6 \times 1{,}536$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through a feed-forward network on its own; tokens do not interact here.

The other layers use a mixture of experts: 256 expert networks of width 768. A router scores every expert for every token and keeps the top 6, plus 1 shared expert that every token uses.

Toy example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3. Their weights are renormalized to $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, and the output is $0.5625 \cdot \mathrm{FFN}_1(x) + 0.4375 \cdot \mathrm{FFN}_3(x)$. *mat* may pick completely different experts. In Olala v1.0 Mini (7A1B), only 6 of 256 experts run per token, so most parameters sit idle for any one token.

Toy values: $\mathrm{ReLU}(2)^2 = 4$ and $\mathrm{ReLU}(-2)^2 = 0$, so negative inputs switch a unit off completely.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and Olala v1.0 Mini (7A1B) repeats the block 36 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like Olala v1.0 Mini (7A1B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (1,536 × 151,936). The result is a $6 \times 151{,}936$ table of logits: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

While generating, the keys and values of past tokens are cached so they are not recomputed: 7,840 numbers per token across all layers, so our 6-token sentence occupies 47,040 cached numbers (91.9 KiB in bf16).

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

**Why this design:** RMSNorm keeps only the rescaling part of LayerNorm. It costs less, has no bias, and in practice trains as stably, which is why nearly every modern decoder uses it.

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

**Why this design:** An MoE layer stores many expert FFNs but runs only $k$ of them per token, so total capacity grows with $E$ while compute per token stays close to that of one small FFN. A shared expert learns what every token needs, leaving the routed experts free to specialise.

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

The output matrix $W_U$ is a separate (untied) parameter. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/config.json)
- [Technical report](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/Olala-v1.0-mini.pdf)
- [Model license](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/LICENSE)
- [Estimate memory for Olala v1.0 Mini 7A1B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olala-v1-0-mini-7a1b)

---
Source: [Olala v1.0 Mini (7A1B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olala-v1-0-mini-7a1b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
