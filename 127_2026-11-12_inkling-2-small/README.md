# Inkling 2 Small (594B)

**Thinking Machines Lab** · Released 2026-11-12 · #127 of 152 (oldest → newest)

> Multimodal sparse MoE with a 48-layer decoder, 8-of-384 expert routing, and block attention residuals.

[![Inkling 2 Small (594B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-small.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-small.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 594B total, 17B active (2.9% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 200,058 (~200k; padded to 201,024) |
| License | Apache License 2.0 |
| Model release date | 2026-11-12 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with Q/K L2 clipping and learned relative-position bias in a 5:1 sliding-window/global pattern |
| Layer mix | 40 sliding-window + 8 global GQA |
| KV cache / token (bf16) | 192 KiB · High |
| Key detail | Groups the decoder into eight 6-layer AttnRes blocks and adds kernel-4 short convolutions. The figure omits the vision encoder and 5-layer DSpark draft. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 8.4T + 3.8T tokens (H1 + H2) H1 covers natural language, code, and images; H2 uses newer, higher-quality data at 512K context. H3 uses about 320B tokens of reasoning and agent trajectories alongside pretraining replay, and H4 uses about 34B agent-trajectory tokens. ([Training overview](https://thinkingmachines.ai/news/inkling-2-small/)) |
| Post-training methods | RL Joint asynchronous RL with StableReinforce across 1,075 steps, over 17M rollouts, and over 3T tokens. Task-specific graders include unit tests, reference answers, LLM judges, and pairwise reward models. ([Training overview](https://thinkingmachines.ai/news/inkling-2-small/)) |
| AA Intelligence Index v5.1 | Total score 27.8 Knowledge Work 46.3 Coding 20.7 Science 4.4 General 39.7 |
| AA Intelligence Index v5.0.2 | Total score 30.7 Knowledge Work 45.0 Coding 20.7 Science 17.4 General 39.7 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,608 |
| $L$ (decoder layers) | 48 |
| $n_h$ (query heads) | 48 |
| $n_{kv}$ (KV heads) | 8 |
| Experts per MoE layer | 8 of 384 routed |
| $d_{ff}^{(e)}$ (expert width) | 2,304 |
| $\lvert V\rvert$ (vocabulary) | 200k |
| Context | 1M |
| KV cache per token | 98,304 values over all layers (192 KiB in bf16) |

From the architecture diagram:

- Embedding RMSNorm after the token embedding
- Gated GQA (global) and sliding-window attention in a 5:1 ratio (SWA:global); 48 Q heads, 8 KV heads; learned relative-position bias, K/V short convs, Q/K L2 clip and V norm
- A short conv (kernel 4) follows both the attention output and the MoE output before each residual add
- Block Attention Residuals: 8 AttnRes blocks of 6 layers; depth sources are the token embeddings and earlier block sums; global layers mix the Q, K and V inputs separately; final block AttnRes before the last RMSNorm
- MoE: 8 of 384 routed experts (width 2,304), no shared; SwiGLU with softcapped SiLU and softcapped linear branch; logit softcap 30; 17B of 594B active

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>200k × 4,608"]
  EMB --> EN["RMSNorm"]
  subgraph BLK["Decoder block × 48"]
    direction TB
    R1["AttnRes: weighted mix<br/>of earlier block outputs"]
    N1["RMSNorm 1"]
    R1 --> N1
    M1a["Gated short conv"]
    N1 -- "5 of every 6 layers" --> M1a
    M1b["Gated grouped-query attention<br/>48 query heads / 8 KV heads"]
    N1 -- "every 6th layer" --> M1b
    C1["Short conv (kernel 4)"]
    M1a --> C1
    M1b --> C1
    A1(["⊕ add to<br/>block sum"])
    C1 --> A1
    R2["AttnRes: weighted mix<br/>of earlier block outputs"]
    N2["RMSNorm 2"]
    R2 --> N2
    F1["MoE (SwiGLU experts)<br/>8 of 384 routed<br/>expert width 2,304"]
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
  FN --> OUT["Linear output layer<br/>→ 200k logits"]
  OUT --> CAP["Logit soft-cap (30)"]
  CAP --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### Step-by-step walkthrough: one sentence through Inkling 2 Small (594B)

This section follows the sentence *The cat sat on the mat* through Inkling 2 Small (594B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

Inkling 2 Small (594B) uses a subword (BPE-style) tokenizer with about 200k entries. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 4,608 numbers per vocabulary entry, so it is 200k × 4,608 and holds about 921.6M parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 4{,}608$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

The diagram shows an extra norm right after the embedding, so the vectors are normalized (Step 4) before the first layer sees them.

#### Step 3. Add position information

No position vector is added. Instead, every attention score gets a learned bias that depends only on the distance between the two tokens, grouped into distance buckets. The score from *mat* (position 5) to *cat* (position 1) gets the bias for distance 4, whichever positions the two words are at.

#### Step 4. Normalize

Inkling 2 Small (594B) uses **RMSNorm**. Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 97 norm layers, each with its own 4,608 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

#### Step 5. Mix information across tokens

In an attention layer of Inkling 2 Small (594B), the normalized $6 \times 4{,}608$ matrix is projected to queries of shape $6 \times 48 \times 96$ and keys and values of shape $6 \times 8 \times 96$ (tokens × heads × head width); every 6 query heads share one key/value head (GQA). Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

Sliding-window layers only look back $w$ tokens. With 6 tokens the window changes nothing, but a token at position 5,000 in a local layer would see only the last $w$ tokens; the global layers still see everything.

A sigmoid output gate then scales each head's output between 0 and 1 before the heads are concatenated.

The mixer's output (shape $6 \times 4{,}608$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through a feed-forward network on its own; tokens do not interact here.

The other layers use a mixture of experts: 384 expert networks of width 2,304. A router scores every expert for every token and keeps the top 8.

Toy example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3. Their weights are renormalized to $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, and the output is $0.5625 \cdot \mathrm{FFN}_1(x) + 0.4375 \cdot \mathrm{FFN}_3(x)$. *mat* may pick completely different experts. In Inkling 2 Small (594B), only 8 of 384 experts run per token, so most parameters sit idle for any one token.

Toy values: $\mathrm{SiLU}(2) = 2\,\sigma(2) \approx 1.762$ and $\mathrm{SiLU}(-2) \approx -0.238$. In the gated version the activated value multiplies a second projection: with gate input 2 and up value 0.5 the unit outputs $1.762 \times 0.5 = 0.881$.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and Inkling 2 Small (594B) repeats the block 48 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like Inkling 2 Small (594B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (4,608 × 200k). The result is one logit per vocabulary entry for each of the 6 positions: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Inkling 2 Small (594B) soft-caps the logits: $z \leftarrow c \tanh(z / c)$ with $c = 30$, so a raw logit of 50 becomes $27.9$ and no logit can exceed 30.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

The extra multi-token-prediction head also predicts the token after next during training; at inference it can draft tokens that the main model then checks in one pass.

While generating, the keys and values of past tokens are cached so they are not recomputed: 98,304 numbers per token across all layers, so our 6-token sentence occupies 589,824 cached numbers (1,152 KiB in bf16).

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 200k and $d_{\text{model}} = 4{,}608$. The embedding then passes through a RMSNorm before the first block:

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

Inkling 2 Small (594B) interleaves softmax attention with linear-time mixers: *Gated GQA with Q/K L2 clipping and learned relative-position bias in a 5:1 sliding-window/global pattern*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $48$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### QK-Norm

Queries and keys are L2-normalized (or clipped) per head before the dot product:

$$
\hat q = \frac{q}{\lVert q\rVert_2},\quad \hat k = \frac{k}{\lVert k\rVert_2},\qquad S_{ts} = \kappa\, \hat q_t^{\top}\hat k_s
$$

where

- $\hat q, \hat k$: query and key scaled to unit length
- $q$: query vector of one head
- $\lVert\cdot\rVert$: Euclidean length of a vector
- $k$: key vector of one head
- $\kappa$: learned logit scale (inverse temperature)
- $q_t$: query of token $t$ (what to read from the state)

**Why this design:** Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable.

#### Sliding-window attention

Local and global layers alternate 5:1: 5 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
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

Each MoE layer holds $384$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. Each routed expert has width $d_{ff}^{(e)} = 2{,}304$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{384},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Each sublayer input is a learned softmax-weighted mix of the earlier block outputs $m_0..m_{j-1}$ (and the current partial sum), rather than their plain sum. The layers are grouped into 8 blocks; $m_0$ is the token embedding and $m_i$ the summary of block $i$. A final block AttnRes mixes all summaries before the last norm.

$$
h^{\text{in}}_{j} = \sum_{i<j} \alpha_{j,i}\, m_i,\qquad \alpha_{j,\cdot} = \mathrm{softmax}_i\big((q^{\text{res}}_j)^{\top}\,\mathrm{RMSNorm}(m_i)\big)
$$

where

- $h^{\text{in}}_j$: input of sublayer $j$ after the depth-wise attention
- $\alpha_{j,i}$: weight sublayer $j$ gives to earlier block output $i$
- $m_i$: output summary of block $i$ ($m_0$ is the embedding)
- $q^{\text{res}}_j$: learned query of sublayer $j$ over depth

**Why this design:** Instead of summing every earlier output equally, each layer learns which earlier depths to listen to, so useful early features are not drowned out in very deep stacks.

### 6. Layer stack

Layer mix: **40 sliding-window + 8 global GQA**. With a 5:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 6 = 0$, and the sliding-window attention otherwise.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 98,304 cached values over all layers, 192 KiB in bf16.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json)
- [Technical report](https://thinkingmachines.ai/news/inkling-2-small/)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Inkling 2 Small](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=inkling-2-small)

---
Source: [Inkling 2 Small (594B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-small/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
