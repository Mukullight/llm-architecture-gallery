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

This walkthrough follows *The cat sat on the mat* through GPT-2 XL (1.5B) from raw text to a next-token probability, one operation at a time. Each step gives the algorithm, the tensor shape after every operation (with this model's real sizes), a short PyTorch snippet that does the same thing, and a small worked example. The toy vectors are made up and kept to 4 numbers so you can check them by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in GPT-2 XL (1.5B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 1,600 |
| $L$ | number of decoder layers | 48 |
| $\lvert V\rvert$ | vocabulary size | 50,257 |
| $n_h$ | query heads per attention layer | 25 |
| $n_{kv}$ | key/value heads per attention layer | 25 |
| $d_h$ | width of one attention head | 64 (from the KV-cache size) |
| $d_{ff}$ | hidden width of the dense feed-forward network | 6,400 |

#### Step 1. Tokenize the text (byte-pair encoding)

A network can only multiply numbers, so the text first becomes a list of integers. Two extremes don't work well: one id per *word* needs millions of ids and still fails on new words, while one id per *byte* needs only 256 ids but makes every sentence 3 to 4 times longer, and attention cost grows with the square of the length. Subword tokenizers sit in between: common words are one token, rare words are split into a few pieces, and any string can still be written, because single bytes remain in the vocabulary.

**Tokenizer of GPT-2 XL (1.5B):** GPT-2's byte-level BPE tokenizer: 256 byte tokens, 50,000 learned merges and one `<|endoftext|>` token, 50,257 in total.

**Training the merges (done once, before the model is trained).** Byte-level BPE learns its vocabulary from a large text sample:

1. Pre-split the text with a regular expression into chunks $c_1, c_2, \dots$ (words with their leading space, numbers, punctuation), so merges never cross a word boundary.
2. Write each chunk as UTF-8 bytes $b = (b_1, \dots, b_l)$ with $b_i \in \{0, \dots, 255\}$. The starting vocabulary is the 256 bytes, $V_0 = \{0, \dots, 255\}$.
3. For $k = 1, 2, \dots, N$: count every adjacent pair of ids in the whole sample, take the most frequent pair $(p_k, q_k) = \arg\max_{(p,q)} \mathrm{freq}(p, q)$, give it a new id $r_k = 255 + k$, add it to the vocabulary ($V_k = V_{k-1} \cup \{r_k\}$) and replace every occurrence of the pair by $r_k$.
4. Stop after $N$ merges. With $\lvert V\rvert = 50{,}257$, $N$ is about 50{,}001 minus the special tokens. The ordered merge list $\mathcal{M} = ((p_1, q_1) \to r_1, \dots)$ *is* the tokenizer.

**Encoding our sentence.** The 22 characters of *The cat sat on the mat* are 22 bytes (all ASCII): `T`=84, `h`=104, `e`=101, `␣`=32, `c`=99, `a`=97, `t`=116, `s`=115, `o`=111, `n`=110, `m`=109. After pre-splitting into `The`, `␣cat`, `␣sat`, `␣on`, `␣the`, `␣mat`, the merges are applied to each chunk in the order they were learned. With a toy merge list $(99, 97) \to 256$, $(256, 116) \to 257$, $(32, 257) \to 258$, the chunk `␣cat` goes:

| Step | Merge applied | Sequence |
|---|---|---|
| start | | $[32,\ 99,\ 97,\ 116]$ (`␣` `c` `a` `t`) |
| 1 | $(99, 97) \to 256$ | $[32,\ 256,\ 116]$ (`␣` `ca` `t`) |
| 2 | $(256, 116) \to 257$ | $[32,\ 257]$ (`␣` `cat`) |
| 3 | $(32, 257) \to 258$ | $[258]$ (`␣cat`) |

The real tokenizer learned these merges at other positions in its list, so the real id of `␣cat` is a different number, but the procedure is exactly this. Every word in our sentence is common, so each chunk collapses to a single token: 22 bytes become $T = 6$ tokens, about 3.7 bytes per token, which is typical for English.

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

`The` and `␣the` are different tokens (capital letter, leading space). A rare word such as *tokenization* would end as two or three pieces, for example `token` + `ization`. Many models also prepend a beginning-of-sequence token, which would make $T = 7$; we keep $T = 6$.

**Decoding** runs the merges backwards: each id $r_k$ expands into its pair $(p_k, q_k)$, recursively, until only bytes remain; the bytes are then read as UTF-8. So $258 \to (32, 257) \to (32, 256, 116) \to (32, 99, 97, 116) \to$ `␣cat`. Encoding and then decoding always gives back the original text.

| Scheme | How it works | Used by |
|---|---|---|
| Byte-level BPE | Start from the 256 bytes, repeatedly merge the most frequent adjacent pair | GPT-2/3/4, Llama 3, Qwen, DeepSeek, most current LLMs |
| WordPiece | Like BPE, but merges the pair that most increases the likelihood of the training text | BERT |
| Unigram LM | Start from a large piece set and prune the pieces whose removal hurts likelihood least | T5, ALBERT (via SentencePiece) |
| SentencePiece | A library that runs BPE or Unigram directly on raw text, writing spaces as `▁` | Gemma, Llama 1/2, T5 |

GPT-2 XL (1.5B) uses **BPE**. In code, tokenization is one call, and the result is a $(B, T)$ tensor of integers:

```python
ids = tokenizer.encode("The cat sat on the mat")   # 6 integers, each in [0, |V|)
x = torch.tensor([ids])                          # shape (B, T) = (1, 6)
```

#### Step 2. Token embedding

Each id is replaced by a learned vector of $d_{\text{model}}$ numbers. The vectors are trained so that geometry carries meaning: tokens used in similar ways point in similar directions, so their dot product is large. Nothing is computed at this step beyond a table lookup.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: $50{,}257$ × $1{,}600$ = 80.41M numbers (153.4 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 1{,}600)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$ and row $x_2$ (`␣sat`) is $[0.0,\ 0.5,\ 0.1,\ -0.2]$, those two rows are the vectors for *cat* and *sat*. Their dot product, $0.1 \cdot 0 + (-0.3)(0.5) + 0.8 \cdot 0.1 + 0.05(-0.2) = -0.08$, is close to zero: in this toy space the two words are unrelated.

```python
tok_emb = nn.Embedding(50257, 1600)   # W_E: |V| x d_model
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 1600)
```

#### Step 3. Position information

Attention compares every token with every other token and, on its own, has no idea of order: *The cat sat on the mat* and *The mat sat on the cat* would contain the same set of vectors. Position has to be injected somewhere.

**Algorithm 2 · Learned absolute position embedding**
- Parameter: a second table $W_P \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}$ with one row per position, $T_{\max} = 1,024$: $1{,}024 \times 1{,}600$ = 1.64M numbers.
- Positions: $\mathrm{pos} = [0, 1, \dots, T-1] = [0, 1, 2, 3, 4, 5]$.
- Lookup: $P_{t,:} = W_P[t, :]$, shape $(T, d_{\text{model}})$, shared by every sentence in the batch.
- Combine: $h^{(0)} = \mathrm{Dropout}(E + P)$, shape $(1,\ 6,\ 1{,}600)$. This is the input to the first decoder block.

Toy example: $W_E[x_1] = [0.1,\ -0.3,\ 0.8,\ 0.05]$ plus $W_P[1] = [0.02,\ 0.1,\ -0.05,\ 0.0]$ gives $[0.12,\ -0.2,\ 0.75,\ 0.05]$. *cat* at position 4 would get a different vector. A position beyond $T_{\max}$ has no row, which is what fixes the context length.

```python
pos_emb = nn.Embedding(1024, 1600)      # W_P
pos = torch.arange(T)                              # [0, 1, 2, 3, 4, 5]
h = drop(tok_emb(x) + pos_emb(pos))                # (1, 6, 1600), dropout p = 0.1
```

#### Step 4. Normalization

Sums of many vectors drift in size from layer to layer. A norm layer rescales each token vector to a standard size before a sublayer reads it, which keeps activations and gradients in a range where training is stable.

**GPT-2 XL (1.5B) uses LayerNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 97 norm layers, each with its own $1{,}600$ learned gains $\gamma$ (155.2k parameters in total).

**Algorithm 3 · LayerNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean: $\mu = \frac{1}{d_{\text{model}}} \sum_i x_i$.
2. Variance: $\sigma^2 = \frac{1}{d_{\text{model}}} \sum_i (x_i - \mu)^2$.
3. Standardize: $\hat x = (x - \mu) / \sqrt{\sigma^2 + \varepsilon}$, where $\varepsilon$ (about $10^{-5}$) prevents division by zero.
4. Learned gain and bias per channel: $y = \gamma \odot \hat x + \beta$.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\mu = 1$; centred $[1,\ -2,\ -1,\ 2]$; $\sigma^2 = (1 + 4 + 1 + 4)/4 = 2.5$; $\sigma = 1.581$; so $\hat x = [0.632,\ -1.265,\ -0.632,\ 1.265]$ (mean 0, variance 1), then $y = \gamma \odot \hat x + \beta$ with $\gamma = 1$, $\beta = 0$ at initialization.

```python
ln = nn.LayerNorm(1600, eps=1e-5)   # gamma and beta, 3200 parameters
y = ln(x)                               # (B, T, d_model) -> (B, T, d_model)
```

#### Step 5. Mixing information across tokens

This is the only step where tokens exchange information. Each token asks a question (query), advertises what it contains (key) and offers content (value); a token's output is a weighted average of the values of the tokens whose keys match its query.

**Algorithm 4 · Causal multi-head self-attention in GPT-2 XL (1.5B)** (input: normalized $\bar h$ of shape $(1,\ 6,\ 1{,}600)$)
1. **Project.** $Q = \bar h W_Q$, $K = \bar h W_K$, $V = \bar h W_V$ with $W_Q \in \mathbb{R}^{1{,}600 \times 1{,}600}$ and $W_K, W_V \in \mathbb{R}^{1{,}600 \times 1{,}600}$. Shapes: $Q$ $(1,\ 6,\ 1{,}600)$, $K$ and $V$ $(1,\ 6,\ 1{,}600)$.
2. **Split into heads.** Reshape and transpose: $Q$ $(1,\ 25,\ 6,\ 64)$, $K$ and $V$ $(1,\ 25,\ 6,\ 64)$ (batch, heads, tokens, head width).
3. **Position.** No rotation here; the position signal is already in $\bar h$ or comes from the mask.
4. **Heads.** Every query head has its own key and value head.
5. **Scores.** $S = QK^{\top} / \sqrt{d_h}$ with $\sqrt{64} = 8$: shape $(1,\ 25,\ 6,\ 6)$, one $6 \times 6$ table per head. Dividing by $\sqrt{d_h}$ keeps the scores near unit scale; without it they grow with $d_h$ and the softmax would put almost all weight on one token.
6. **Causal mask.** Add $M$ with $M_{ts} = 0$ if $s \le t$ and $-\infty$ if $s > t$, so no token can see the future (table below).
7. **Softmax** over each row: $A_{ts} = e^{S_{ts}} / \sum_{s'} e^{S_{ts'}}$. Masked entries become exactly 0 and each row sums to 1.
8. **Weighted sum.** $O = AV$: shape $(1,\ 25,\ 6,\ 64)$. Each output is a convex combination of value vectors.
9. **Merge heads and project.** Concatenate the heads to $(1,\ 6,\ 1{,}600)$ and multiply by $W_O \in \mathbb{R}^{1{,}600 \times 1{,}600}$, giving $(1,\ 6,\ 1{,}600)$.
10. **Residual add.** $h \leftarrow h + \mathrm{Attn}(\bar h)$: the result is added to the stream, not substituted for it.

Weights per attention layer: $W_Q$ 2.56M, $W_K$ and $W_V$ 2.56M each, $W_O$ 2.56M, so 10.24M parameters, or 491.52M over all 48 layers if every layer uses this attention.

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

```python
q = (h_bar @ W_q).view(B, T, 25, 64).transpose(1, 2)    # (1, 25, 6, 64)
k = (h_bar @ W_k).view(B, T, 25, 64).transpose(1, 2)    # (1, 25, 6, 64)
v = (h_bar @ W_v).view(B, T, 25, 64).transpose(1, 2)    # (1, 25, 6, 64)
scores = q @ k.transpose(-2, -1) / 64 ** 0.5              # (1, 25, 6, 6)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float('-inf'))         # causal mask M
attn = drop(scores.softmax(dim=-1))                        # rows sum to 1; dropout p = 0.1
o = (attn @ v).transpose(1, 2).reshape(B, T, 1600)      # (1, 6, 1600)
h = h + drop(o @ W_o)                                     # (1, 6, 1600)
```

In practice the whole block is one fused kernel call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, which computes the same thing without materializing the $T \times T$ table.

#### Step 6. Feed-forward network

After attention has mixed information across tokens, every token is transformed on its own by the same MLP: tokens do not interact here. The MLP holds most of the model's parameters and is where much of its factual knowledge is stored.

**Algorithm 5 · GELU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 1{,}600)$)
1. Up projection: $u = \bar h W_1 + b_1$, shape $(1,\ 6,\ 6{,}400)$ (4 × wider).
2. Activation: $a = \mathrm{GELU}(u)$.
3. Down projection: $y = a W_2 + b_2$, back to $(1,\ 6,\ 1{,}600)$.
4. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{GELU}(\chi) = \chi\,\Phi(\chi)$ with $\Phi$ the standard normal CDF, so $\mathrm{GELU}(2) \approx 1.955$ and $\mathrm{GELU}(-2) \approx -0.045$: positive inputs pass almost unchanged, negative ones are squashed towards 0.

Cost: two matrices of $1{,}600 \times 6{,}400$ = 20.48M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (40.96M FLOPs for each of our 6 tokens).

```python
up, down = nn.Linear(1600, 6400), nn.Linear(6400, 1600)
y = down(F.gelu(up(h_bar)))      # (1, 6, 6400) inside, (1, 6, 1600) out
h = h + drop(y)                                    # dropout p = 0.1
```

#### Step 7. Dropout (training only)

**Algorithm 6 · Dropout with rate $p$.** During training, draw a random keep-mask $\mu_i \sim \mathrm{Bernoulli}(1 - p)$ for every number, zero the dropped ones and divide the rest by $1 - p$: $y_i = \mu_i x_i / (1 - p)$. The division keeps the expected value $\mathbb{E}[y_i] = x_i$, so nothing has to change at inference, where dropout is switched off ($y = x$).

GPT-2 XL (1.5B) uses $p = 0.1$ at the three places marked `drop(...)` in the snippets above: on the embedding sum (Step 3), on the attention weights (Step 5) and on each sublayer output just before the residual add (Steps 5 and 6).

Worked example with $p = 0.25$: $x = [0.5,\ 1,\ -0.2,\ 0.8]$ and mask $\mu = [1,\ 0,\ 1,\ 1]$ give $y = [0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75 = 1.333$).

#### Step 8. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, attention, add; normalize, feed-forward, add. GPT-2 XL (1.5B) stacks 48 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 1{,}600)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 48
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. Each sublayer only nudges the stream, which keeps a direct path from the output back to the embeddings for gradients.

```python
config = dict(
    vocab_size=50257,
    d_model=1600,
    n_layers=48,
    n_heads=25,
    n_kv_heads=25,
    head_dim=64,
    d_ff=6400,
    dropout=0.1,
    tie_embeddings=True,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + attn(norm1(h))      # pre-norm, Step 5
        h = h + ffn(norm2(h))       # Step 6
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 48 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 9: (B, T, |V|) logits
```

#### Step 9. Unembedding: from hidden state to the next token

**Step 9.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1,\ 6,\ 50{,}257)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**Weight tying.** GPT-2 XL (1.5B) reuses the embedding matrix: $W_U = W_E^{\top}$. The same vector that *represents* a token on the way in *detects* it on the way out, and the model saves 80.41M parameters.

**Step 9.2 · Softmax with temperature.** $P(v) = e^{z_v/\tau} / \sum_u e^{z_u/\tau}$. Temperature $\tau < 1$ sharpens the distribution, $\tau > 1$ flattens it, $\tau \to 0$ becomes greedy.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. At $\tau = 1$: $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$. At $\tau = 0.7$: $P = [0.785,\ 0.163,\ 0.052]$, more peaked.

**Step 9.3 · Select a token.** Greedy decoding takes $\arg\max_v P(v)$ (here `.`); sampling draws $v \sim P$, usually after keeping only the top-$k$ tokens or the smallest set whose probabilities add up to $p$ (top-$p$).

**Step 9.4 · Decode.** The chosen id is turned back into bytes by undoing the BPE merges (Step 1) and appended to the text. The new token is appended to $x$ and the model runs again for the next one; keys and values of earlier tokens are cached, so each new step only processes one token.

**Training loss.** The target for position $t$ is the real token $x_{t+1}$. If the model gave `.` probability $0.675$, that position's loss is $-\ln 0.675 = 0.393$. The loss is averaged over all positions and all training text, and backpropagation adjusts every weight above to lower it.

```python
logits = final_norm(h) @ W_U                # (1, 6, 50257)
probs = (logits[:, -1] / temperature).softmax(-1)   # next-token distribution after 'mat'
next_id = torch.multinomial(probs, 1)        # or probs.argmax(-1) for greedy
loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten())   # training
```

#### Step 10. Model card arithmetic
- **Weights:** 1.5B parameters; stored in bf16 (2 bytes each) that is about 2.8 GiB.
- **KV cache:** 153,600 numbers per token over all layers (300.0 KiB in bf16); our 6 tokens use 921,600 numbers, and a full context of 100,000 tokens would use 28.6 GiB.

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
