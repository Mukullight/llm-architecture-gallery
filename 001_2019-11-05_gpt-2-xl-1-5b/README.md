# GPT-2 XL (1.5B)

**OpenAI** · Released 2019-11-05 · #1 of 152 (oldest → newest)

> Late-2019 dense baseline included here as a reference point for how much decoder stacks have changed since GPT-2.

[![GPT-2 XL (1.5B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-2-xl.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-2-xl.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.5B parameters |
| Context (tokens) | 1,024 |
| License | OpenAI "Modified MIT" license |
| Model release date | 2019-11-05 |
| Decoder type | Dense |
| Attention | MHA with learned absolute positional embeddings |
| Layer mix | 48 MHA |
| KV cache / token (bf16) | 300 KiB · High |
| Key detail | Classic GPT-2 recipe with dropout, GELU, LayerNorm, and full multi-head attention. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 40 GB of text; over 8M documents WebText corpus size after filtering and deduplication. The report does not provide a total training-token count. ([GPT-2 report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)) |
| Post-training methods | None (base model) Original pretrained language model; no instruction or preference post-training in this release. ([GPT-2 report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 1,600 |
| $L$ (decoder layers) | 48 |
| $n_h$ (query heads) | 25 |
| $d_{ff}$ (dense FFN width) | 6,400 |
| $\lvert V\rvert$ (vocabulary) | 50k |
| Context | 1,024 |
| Embedding / output | tied |
| KV cache per token | 153,600 values over all layers (300 KiB in bf16) |

From the architecture diagram:

- Dropout after the embeddings and after each sublayer
- Pre-LN: LayerNorm 1 before attention, LayerNorm 2 before the FFN, final LayerNorm before the tied output layer

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>50k × 1,600"]
  POS["Learned position embedding"] --> EMB
  subgraph BLK["Decoder block × 48"]
    direction TB
    N1["LayerNorm 1"]
    M1["Multi-head attention<br/>25 heads"]
    N1 --> M1
    A1(("⊕"))
    M1 --> A1
    N2["LayerNorm 2"]
    F1["Feed-forward (GELU MLP)<br/>d_ff = 6,400"]
    N2 --> F1
    A2(("⊕"))
    F1 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final LayerNorm"]
  FN --> OUT["Linear output layer (tied to embedding)<br/>→ 50k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through GPT-2 XL (1.5B)

This section follows the sentence *The cat sat on the mat* through GPT-2 XL (1.5B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

GPT-2 XL (1.5B) uses GPT-2's byte-level BPE tokenizer (50,257 tokens). Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 1,600 numbers per vocabulary entry, so it is 50k × 1,600 and holds about 80.0M parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 1{,}600$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

#### Step 3. Add position information

GPT-2 XL (1.5B) learns a second table $W_P$ with one row per position (up to 1,024 positions), each with 1,600 numbers. The vector for token $t$ is $W_E[x_t] + W_P[t]$: the *cat* vector gets row 1 of $W_P$ added, the *mat* vector gets row 5.

Toy example: $W_E[x_1] = [0.1,\ -0.3,\ 0.8,\ 0.05]$ and $W_P[1] = [0.02,\ 0.1,\ -0.05,\ 0.0]$ give $[0.12,\ -0.2,\ 0.75,\ 0.05]$. The same word at a different position gets a different vector. Positions past the end of the table cannot be represented, which is what fixes the context length.

#### Step 4. Normalize

GPT-2 XL (1.5B) uses **LayerNorm**. Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 97 norm layers, each with its own 1,600 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the mean is $\mu = 1$, the centred vector is $[1,\ -2,\ -1,\ 2]$, its variance is $(1 + 4 + 1 + 4)/4 = 2.5$, so the standard deviation is $1.581$. Dividing gives $[0.632,\ -1.265,\ -0.632,\ 1.265]$, then each channel is scaled by $\gamma$ and shifted by $\beta$ (ones and zeros at initialization).

#### Step 5. Mix information across tokens

In an attention layer of GPT-2 XL (1.5B), the normalized $6 \times 1{,}600$ matrix is projected to queries of shape $6 \times 25 \times 64$ and keys and values of shape $6 \times 25 \times 64$ (tokens × heads × head width). Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

The mixer's output (shape $6 \times 1{,}600$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through the same GELU feed-forward network on its own ($6 \times 1{,}600 \to 6 \times 6{,}400 \to 6 \times 1{,}600$); tokens do not interact here. The wide middle layer is where most of the parameters, and much of the stored knowledge, sit.

Toy values: $\mathrm{GELU}(2) \approx 1.955$ and $\mathrm{GELU}(-2) \approx -0.045$: positive inputs pass almost unchanged, negative ones are squashed towards 0.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and GPT-2 XL (1.5B) repeats the block 48 times, each time with its own weights.

#### Step 7. Dropout (training only)

GPT-2 XL (1.5B) uses dropout with probability $p = 0.1$ in three places during training: on the embedding sum (Step 3), on the attention weights, and on each sublayer output just before it is added to the residual stream. Each number is independently zeroed with probability $p$, and the survivors are divided by $1 - p$ so the expected value stays the same.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (1,600 × 50k), which is the transposed embedding matrix (tied weights), so no extra parameters are needed. The result is one logit per vocabulary entry for each of the 6 positions: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

While generating, the keys and values of past tokens are cached so they are not recomputed: 153,600 numbers per token across all layers, so our 6-token sentence occupies 921,600 cached numbers (1,800 KiB in bf16).

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. A second learned table adds absolute position, followed by dropout: Here $|V| \approx$ 50k and $d_{\text{model}} = 1{,}600$.

$$
h^{(0)}_t = \mathrm{Dropout}\big(W_E[x_t] + W_P[t]\big), \qquad W_P \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}
$$

where

- $h^{(\ell)}$: residual stream (hidden state) after layer $\ell$; $h^{(0)}$ is the embedding output
- $\mathrm{Dropout}$: randomly zeroes activations during training (identity at inference)
- $t$: position of the current token (the query position)
- $W_E$: token embedding matrix, one learned row per vocabulary entry
- $x_t$: id of the token at position $t$
- $W_P$: learned absolute-position embedding table
- $\mathbb{R}$: real numbers; $\mathbb{R}^{a\times b}$ is a real $a\times b$ matrix
- $T_{\max}$: maximum context length
- $d_{\text{model}}$: model width: the length of every residual-stream vector

**Why this design:** A lookup table is the cheapest way to turn a discrete id into a vector the network can add and multiply. Everything downstream only ever sees these vectors, so the embedding width sets the size of every later layer.

### 2. Normalization: LayerNorm

LayerNorm centres and rescales each token vector, with a learned gain $\gamma$ and bias $\beta$:

$$
\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \quad \mu = \tfrac{1}{d}\textstyle\sum_i x_i,\; \sigma^2 = \tfrac{1}{d}\textstyle\sum_i (x_i-\mu)^2
$$

where

- $\mathrm{LN}$: LayerNorm (section 2)
- $x$: input vector of the function (a token's hidden state)
- $\gamma$: learned per-channel gain (scale) of the norm
- $\odot$: element-wise (Hadamard) product
- $\mu$: mean of the components of $x$
- $\sigma^2$: variance of the components of $x$
- $\varepsilon$: small constant that avoids division by zero
- $\beta$: learned per-channel bias (shift) of LayerNorm
- $d$: width of the vector being normalized or mixed (here $d_{\text{model}}$)
- $m_i$: output summary of block $i$ ($m_0$ is the embedding)
- $x_i$: the $i$-th component of $x$

**Why this design:** Normalizing each token vector keeps activations at a steady scale as depth grows, so gradients neither explode nor vanish. The learned $\gamma$ and $\beta$ let each channel recover any scale and offset it needs.

### 3. Attention: MHA (multi-head attention)

Every query head $i$ has its own key and value head ($n_{kv} = n_h$). Here $n_h = n_{kv} = 25$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask. GPT-2 uses one fused $W_{c\_attn} \in \mathbb{R}^{d\times 3d}$ with biases for Q, K and V.

$$
Q_i = \bar h\, W^Q_i,\quad K_{i} = \bar h\, W^K_{i},\quad V_{i} = \bar h\, W^V_{i},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{i}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{i},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

where

- $Q_i$: queries of head $i$ (one $d_h$-wide row per token)
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $W^Q_i, W^K, W^V$: learned query / key / value projections, $d_{\text{model}} \times d_h$ each
- $K_{g(i)}$: keys read by query head $i$
- $i$: index: attention head, vector component or residual branch, depending on the equation
- $V_{g(i)}$: values read by query head $i$
- $d_h$: width of one attention head
- $S_i$: attention scores (logits) of head $i$, one per query-key pair
- ${}^{\top}$: transpose
- $M$: causal mask: $0$ where the key is not in the future ($s \le t$), $-\infty$ otherwise
- $s$: position of an earlier token (a key position), $s \le t$
- $O_i$: output of head $i$: attention-weighted sum of values
- $\mathrm{softmax}$: exponentiates scores and normalizes them to weights that sum to 1
- $\mathrm{Attn}$: the attention sublayer
- $[\,\cdot\,;\cdot\,]$: concatenation of the head outputs
- $n_h$: number of query heads
- $W^O$: output projection that maps the concatenated heads back to $d_{\text{model}}$

**Why this design:** Several heads let the layer look for several relations at once (syntax, coreference, copying), each in its own $d_h$-wide subspace.

### 4. Feed-forward: GELU MLP

A position-wise two-layer MLP with $d_{ff} = 4\,d_{\text{model}}$:

$$
\mathrm{FFN}(x) = \mathrm{GELU}(x W_1 + b_1)\, W_2 + b_2,\qquad \mathrm{GELU}(\chi) = \chi\,\Phi(\chi) \approx \tfrac{\chi}{2}\Big(1+\tanh\big[\sqrt{2/\pi}\,(\chi + 0.044715 \chi^3)\big]\Big)
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $\mathrm{GELU}$: Gaussian error linear unit
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $b_1, b_2$: bias vectors of the MLP
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$
- $\chi$: argument of the activation function
- $\Phi$: cumulative distribution function of the standard normal

**Why this design:** The MLP processes each token independently. It holds most of the parameters and is where much of the model's factual knowledge is stored.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{LN}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{LN}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\ell$: layer index
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **48 MHA**.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 153,600 cached values over all layers, 300 KiB in bf16.

Every layer caches one key and one value vector per KV head:

$$
2 \cdot L \cdot n_{kv} \cdot d_h = 2 \cdot 48 \cdot 25 \cdot 64 = 153{,}600
$$

where

- $L$: number of decoder layers
- $n_{kv}$: number of key/value heads

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{LN}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

where

- $z$: vector of vocabulary logits
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $|V|$: vocabulary size
- $v$: a vocabulary entry
- $e$: Euler's number (base of the natural exponential)
- $u$: summation index over the vocabulary
- $\tau$: sampling temperature (lower is more deterministic)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[MHA](https://sebastianraschka.com/llm-architecture-gallery/mha/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the#%C2%A72-coming-from-gpt-2)
- [Model configuration](https://huggingface.co/openai-community/gpt2-xl/blob/main/config.json)
- [Technical report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Model license](https://github.com/openai/gpt-2)
- [Estimate memory for GPT-2 XL 1.5B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gpt-2-xl-1-5b)

---
Source: [GPT-2 XL (1.5B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-2-xl-1-5b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
