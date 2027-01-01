# Dory2.0 (4B)

**NVIDIA** · Released 2026-12-22 · #148 of 152 (oldest → newest)

> Dory2.0 has 52 layers, and you can run the middle 24 layers one to four times per request. With two passes, for example, a token goes through 14 + 24 + 24 + 14 = 76 layers.

[![Dory2.0 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 131,072 (~131k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-12-22 |
| Decoder type | Dense hybrid |
| Attention | Gated DeltaProduct (3 Householder updates per token) and full GQA (24 query heads, 8 KV heads) |
| Layer mix | 23 Gated DeltaProduct layers + 6 GQA layers + 23 ReLU² feed-forward layers |
| KV cache / token (bf16) | 36 KiB (two passes, separate caches) · Low |
| Key detail | Each pass adds back the output of the 14 input layers. Rank-256 adapters tell the model which pass it’s on and how many passes you requested. |
| Implementation note | With a separate KV cache for each pass, the six attention layers use 24, 36, 48, or 60 KiB per token in bf16 for one, two, three, or four passes. Keeping only the last pass’s keys and values reduces this to 24 KiB in all four cases. ([Dory 2.0 KV cache options](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#reducing-the-kv-cache-memory-overhead)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 7T tokens + 50B context-extension tokens NVIDIA trained Dory2.0 with one pass for the first 3.5T tokens and varied the number of passes for the next 3.5T. NVIDIA then used another 50B tokens to extend the context length from 8K to 256K. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/), [Dory 2.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)) |
| Post-training methods | SFT, RLVR, Distillation After supervised finetuning and 200 steps of GRPO with verifiable rewards, NVIDIA used Dory2.0 as its own teacher. For example, the model running four passes taught the model running three. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 52 |
| $n_h$ (query heads) | 24 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| $\lvert V\rvert$ (vocabulary) | 131k |
| Context | 262,144 |
| KV cache per token | 18,432 values over all layers (36 KiB in bf16) |

From the architecture diagram:

- Looped stack: a 14-layer input block (6 GDP + 2 GQA + 6 FFN), then the same 24 middle layers for 1 to 4 passes, then a 14-layer output block (6 GDP + 1 GQA + 7 FFN); 52 distinct layers, 76 applications at 2 passes
- Each layer is a single sublayer (FFN, Gated DeltaProduct or GQA) with a residual add; middle layers: 10 FFN, 11 GDP, 3 GQA; totals 23 GDP, 6 GQA, 23 FFN
- Before each middle layer, RMSNorm + loop conditioning reads the loop index and pass count through a rank-256 adapter; input reinjection (state + input) before each pass and an adaptive delta update after
- GQA: 24 Q heads, 8 KV heads (group size 3), head dim 128; GDP: 3 Householder updates, 8 key heads of width 64, 96 value heads of width 32; FFN: ReLU² with width 12,288

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>131k × 3,072"]
  subgraph BLK["Block × 52, 1–4 passes"]
    direction TB
    N1["RMSNorm + loop conditioning"] --> S1["One sublayer per layer:<br/>FFN / Gated DeltaProduct / GQA"]
    S1 --> A1(("⊕"))
    X1["Gated DeltaProduct or Grouped-query attention"] -.- S1
    X2["Feed-forward (ReLU² MLP)<br/>d_ff = 12,288"] -.- S1
  end
  EMB --> N1
  EMB -. residual .-> A1
  A1 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 131k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Dory2.0 (4B)

This section follows the sentence *The cat sat on the mat* through Dory2.0 (4B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

Dory2.0 (4B) uses a subword (BPE-style) tokenizer with about 131k entries. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 3,072 numbers per vocabulary entry, so it is 131k × 3,072 and holds about 402.4M parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 3{,}072$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

#### Step 3. Add position information

No explicit position signal is used in attention (NoPE). The causal mask in Step 5 still gives order: *cat* can only attend to *The* and itself, *mat* to all six tokens, and the network learns to infer positions from that.

The recurrent (linear-time) layers need no position signal at all: they process the tokens strictly in order, so the order is built into their running state.

#### Step 4. Normalize

Dory2.0 (4B) uses **RMSNorm**. Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 105 norm layers, each with its own 3,072 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

#### Step 5. Mix information across tokens

In an attention layer of Dory2.0 (4B), the normalized $6 \times 3{,}072$ matrix is projected to queries of shape $6 \times 24 \times 128$ and keys and values of shape $6 \times 8 \times 128$ (tokens × heads × head width); every 3 query heads share one key/value head (GQA). Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

Its Gated DeltaProduct layers work differently: they read the tokens left to right and keep a fixed-size memory state. *The* writes into the state, then *cat* reads from it and writes again, and so on. The state has the same size after 6 tokens as after 100,000, which is why these layers need no growing key/value cache.

The mixer's output (shape $6 \times 3{,}072$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through the same ReLU² feed-forward network on its own ($6 \times 3{,}072 \to 6 \times 12{,}288 \to 6 \times 3{,}072$); tokens do not interact here. The wide middle layer is where most of the parameters, and much of the stored knowledge, sit.

Toy values: $\mathrm{ReLU}(2)^2 = 4$ and $\mathrm{ReLU}(-2)^2 = 0$, so negative inputs switch a unit off completely.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and Dory2.0 (4B) repeats the block 52 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like Dory2.0 (4B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (3,072 × 131k). The result is one logit per vocabulary entry for each of the 6 positions: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

While generating, the keys and values of past tokens are cached so they are not recomputed: 18,432 numbers per token across all layers, so our 6-token sentence occupies 110,592 cached numbers (216 KiB in bf16).

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 131k and $d_{\text{model}} = 3{,}072$.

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

Dory2.0 (4B) interleaves softmax attention with linear-time mixers: *Gated DeltaProduct (3 Householder updates per token) and full GQA (24 query heads, 8 KV heads)*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $24$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Token mixer: Gated DeltaProduct

DeltaProduct applies $3$ delta-rule (Householder) updates per token instead of one, which gives a more expressive state transition:

$$
S_{t,0} = \alpha_t S_{t-1},\qquad S_{t,j} = S_{t,j-1}\big(I - \beta_{t,j} k_{t,j}k_{t,j}^{\top}\big) + \beta_{t,j} v_{t,j}k_{t,j}^{\top},\quad j = 1..3
$$

$$
S_t = S_{t,3},\qquad o_t = S_t\, q_t
$$

where

- $\alpha_t$: decay gate: how much old memory survives
- $a_t$: data-dependent decay of the state, between 0 and 1
- $S_t$: recurrent state matrix ($d_k \times d_v$) that replaces the KV cache
- $S_{t,j}$: state after the $j$-th Householder update of token $t$
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $I$: identity matrix
- $\beta_t$: write strength of the delta-rule update
- $k_t$: key of token $t$ (where to write in the state)
- $o_t$: attention (or memory read-out) output of token $t$
- $q_t$: query of token $t$ (what to read from the state)

**Why this design:** Several Householder updates per token make the state transition more expressive than one rank-1 update, which improves state tracking at a modest extra cost.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection.

### 5. Decoder block and residual stream

Each layer is a single sublayer $F_\ell$ (FFN, Gated DeltaProduct or GQA) with its own normalized residual update:

$$
h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{FFN},\, \mathrm{GDP},\, \mathrm{GQA}\}
$$

where

- $\ell$: layer index
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Looped (recurrent-depth) stack

The same middle layers run for $P \in \{1,..,4\}$ passes. Before each pass the state is reset to state + input-stack output $\eta$. Each middle layer's RMSNorm is conditioned on the loop index $p$ and pass count $P$ through a rank-256 adapter:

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

Layer mix: **23 Gated DeltaProduct layers + 6 GQA layers + 23 ReLU² feed-forward layers**.

KV cache per token (from the gallery's memory calculator): 18,432 cached values over all layers, 36 KiB in bf16.

The estimate uses the two passes shown in the figure. Three of the six attention layers repeat. With last-loop caching, the KV cache stays at 24 KiB per token in bf16 for any number of passes. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2610.12582)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Dory2.0 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=dory2-0-4b)

---
Source: [Dory2.0 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dory2-0-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
