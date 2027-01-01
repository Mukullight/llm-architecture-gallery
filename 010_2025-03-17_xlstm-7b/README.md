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

This walkthrough follows *The cat sat on the mat* through xLSTM (7B) from raw text to a next-token probability, one operation at a time. Each step gives the algorithm, the tensor shape after every operation (with this model's real sizes), a short PyTorch snippet that does the same thing, and a small worked example. The toy vectors are made up and kept to 4 numbers so you can check them by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in xLSTM (7B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 4,096 |
| $L$ | number of decoder layers | 32 |
| $\lvert V\rvert$ | vocabulary size | ≈ 50k |
| $d_{ff}$ | hidden width of the dense feed-forward network | 10,944 |

#### Step 1. Tokenize the text (byte-pair encoding)

A network can only multiply numbers, so the text first becomes a list of integers. Two extremes don't work well: one id per *word* needs millions of ids and still fails on new words, while one id per *byte* needs only 256 ids but makes every sentence 3 to 4 times longer, and attention cost grows with the square of the length. Subword tokenizers sit in between: common words are one token, rare words are split into a few pieces, and any string can still be written, because single bytes remain in the vocabulary.

**Tokenizer of xLSTM (7B):** a subword tokenizer with about 50k entries; the diagram does not name the scheme, but nearly all current LLMs use byte-level BPE, described below.

**Training the merges (done once, before the model is trained).** Byte-level BPE learns its vocabulary from a large text sample:

1. Pre-split the text with a regular expression into chunks $c_1, c_2, \dots$ (words with their leading space, numbers, punctuation), so merges never cross a word boundary.
2. Write each chunk as UTF-8 bytes $b = (b_1, \dots, b_l)$ with $b_i \in \{0, \dots, 255\}$. The starting vocabulary is the 256 bytes, $V_0 = \{0, \dots, 255\}$.
3. For $k = 1, 2, \dots, N$: count every adjacent pair of ids in the whole sample, take the most frequent pair $(p_k, q_k) = \arg\max_{(p,q)} \mathrm{freq}(p, q)$, give it a new id $r_k = 255 + k$, add it to the vocabulary ($V_k = V_{k-1} \cup \{r_k\}$) and replace every occurrence of the pair by $r_k$.
4. Stop after $N$ merges. With this vocabulary, $N$ is about 49{,}744 minus the special tokens. The ordered merge list $\mathcal{M} = ((p_1, q_1) \to r_1, \dots)$ *is* the tokenizer.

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

In code, tokenization is one call, and the result is a $(B, T)$ tensor of integers:

```python
ids = tokenizer.encode("The cat sat on the mat")   # 6 integers, each in [0, |V|)
x = torch.tensor([ids])                          # shape (B, T) = (1, 6)
```

#### Step 2. Token embedding

Each id is replaced by a learned vector of $d_{\text{model}}$ numbers. The vectors are trained so that geometry carries meaning: tokens used in similar ways point in similar directions, so their dot product is large. Nothing is computed at this step beyond a table lookup.

**Algorithm 1 · Token embedding**
- Input: token ids $x \in \{0, \dots, \lvert V\rvert - 1\}^{B \times T}$, here shape $(1,\ 6)$.
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: 50k × $4{,}096$ = about 204.8M numbers (390.6 MiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 4{,}096)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$ and row $x_2$ (`␣sat`) is $[0.0,\ 0.5,\ 0.1,\ -0.2]$, those two rows are the vectors for *cat* and *sat*. Their dot product, $0.1 \cdot 0 + (-0.3)(0.5) + 0.8 \cdot 0.1 + 0.05(-0.2) = -0.08$, is close to zero: in this toy space the two words are unrelated.

```python
tok_emb = nn.Embedding(V, 4096)   # W_E: |V| x d_model, V ≈ 50k
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 4096)
```

#### Step 3. Position information

Attention compares every token with every other token and, on its own, has no idea of order: *The cat sat on the mat* and *The mat sat on the cat* would contain the same set of vectors. Position has to be injected somewhere.

xLSTM (7B) has no attention layers, so it needs no position signal: its recurrent layers read the tokens strictly in order and update a running state, so *cat* is processed after *The* and before *sat*. The order is built into the computation.

#### Step 4. Normalization

Sums of many vectors drift in size from layer to layer. A norm layer rescales each token vector to a standard size before a sublayer reads it, which keeps activations and gradients in a range where training is stable.

**xLSTM (7B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 65 norm layers, each with its own $4{,}096$ learned gains $\gamma$ (266.24k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=4096, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

#### Step 5. Mixing information across tokens

xLSTM (7B)'s mLSTM layers replace attention with a recurrent memory. For each head they keep a state matrix $S_t$ of fixed size $d_k \times d_v$ and, token by token:
1. compute a key $k_t$, value $v_t$, query $q_t$ and gates from the token (shapes $(1, d_k)$, $(1, d_v)$, $(1, d_k)$);
2. update the state: decay it with a gate $\alpha_t \in (0, 1)$, then write the new association, $S_t = \alpha_t S_{t-1} + \text{(write of } k_t, v_t)$;
3. read the output $o_t = S_t^{\top} q_t$, gate it and project it back to $d_{\text{model}}$.

For our sentence: *The* writes into an empty state, *cat* reads what *The* wrote and adds itself, and so on to *mat*. The state has the same size after 6 tokens as after 100,000, so these layers need no growing KV cache and cost the same per token at any context length.

#### Step 6. Feed-forward network

After attention has mixed information across tokens, every token is transformed on its own by the same MLP: tokens do not interact here. The MLP holds most of the model's parameters and is where much of its factual knowledge is stored.

**Algorithm 5 · SwiGLU feed-forward** (input $\bar h$, shape $(1,\ 6,\ 4{,}096)$)
1. Gate projection: $g = \bar h W_1$, shape $(1,\ 6,\ 10{,}944)$.
2. Up projection: $u = \bar h W_3$, same shape.
3. Gated activation: $a = \mathrm{SiLU}(g) \odot u$, element by element.
4. Down projection: $y = a W_2$, back to $(1,\ 6,\ 4{,}096)$.
5. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)$, so $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.762$ and $\mathrm{SiLU}(-2) = -0.238$. With gate input 2 and up value 0.5 a hidden unit outputs $1.762 \times 0.5 = 0.881$; with gate input $-2$ it outputs almost nothing.

Cost: three matrices of $4{,}096 \times 10{,}944$ = 134.48M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (268.96M FLOPs for each of our 6 tokens).

```python
W1 = nn.Linear(4096, 10944, bias=False)   # gate
W3 = nn.Linear(4096, 10944, bias=False)   # up
W2 = nn.Linear(10944, 4096, bias=False)   # down
y = W2(F.silu(W1(h_bar)) * W3(h_bar))       # (1, 6, 10944) inside, (1, 6, 4096) out
h = h + drop(y)                                    # dropout p = 0.0
```

#### Step 7. Dropout (training only)

**Algorithm 6 · Dropout with rate $p$.** During training, draw a random keep-mask $\mu_i \sim \mathrm{Bernoulli}(1 - p)$ for every number, zero the dropped ones and divide the rest by $1 - p$: $y_i = \mu_i x_i / (1 - p)$. The division keeps the expected value $\mathbb{E}[y_i] = x_i$, so nothing has to change at inference, where dropout is switched off ($y = x$).

The diagram shows no dropout, and large pretraining runs like xLSTM (7B)'s normally use $p = 0$: the model sees most of its training text only once, so overfitting, the problem dropout addresses, is not the bottleneck. The `drop(...)` calls in the snippets are therefore identities here; they mark where dropout would go (embedding sum, attention weights, sublayer outputs) if it were enabled, for example when fine-tuning on a small dataset.

Worked example with $p = 0.25$: $x = [0.5,\ 1,\ -0.2,\ 0.8]$ and mask $\mu = [1,\ 0,\ 1,\ 1]$ give $y = [0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75 = 1.333$).

#### Step 8. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, the mixer of Step 5 (attention or recurrent), add; normalize, feed-forward, add. xLSTM (7B) stacks 32 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 4{,}096)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 32
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. Each sublayer only nudges the stream, which keeps a direct path from the output back to the embeddings for gradients.

```python
config = dict(
    vocab_size='≈50k',
    d_model=4096,
    n_layers=32,
    d_ff=10944,
    dropout=0.0,
    tie_embeddings=False,
)

class DecoderBlock(nn.Module):
    def forward(self, h):               # h: (B, T, d_model)
        h = h + attn(norm1(h))      # pre-norm, Step 5
        h = h + ffn(norm2(h))       # Step 6
        return h

def model(x):                            # x: (B, T) token ids
    h = embed(x)                         # Steps 2-3: (B, T, d_model)
    for block in blocks:                 # 32 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 9: (B, T, |V|) logits
```

#### Step 9. Unembedding: from hidden state to the next token

**Step 9.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1, 6, \lvert V\rvert)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** xLSTM (7B) has a separate output matrix with about 204.8M more parameters, so input and output token vectors can differ.

**Step 9.2 · Softmax with temperature.** $P(v) = e^{z_v/\tau} / \sum_u e^{z_u/\tau}$. Temperature $\tau < 1$ sharpens the distribution, $\tau > 1$ flattens it, $\tau \to 0$ becomes greedy.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. At $\tau = 1$: $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$. At $\tau = 0.7$: $P = [0.785,\ 0.163,\ 0.052]$, more peaked.

**Step 9.3 · Select a token.** Greedy decoding takes $\arg\max_v P(v)$ (here `.`); sampling draws $v \sim P$, usually after keeping only the top-$k$ tokens or the smallest set whose probabilities add up to $p$ (top-$p$).

**Step 9.4 · Decode.** The chosen id is turned back into bytes by undoing the BPE merges (Step 1) and appended to the text. The new token is appended to $x$ and the model runs again for the next one; keys and values of earlier tokens are cached, so each new step only processes one token.

**Training loss.** The target for position $t$ is the real token $x_{t+1}$. If the model gave `.` probability $0.675$, that position's loss is $-\ln 0.675 = 0.393$. The loss is averaged over all positions and all training text, and backpropagation adjusts every weight above to lower it.

```python
logits = final_norm(h) @ W_U                # (1, 6, |V|)
probs = (logits[:, -1] / temperature).softmax(-1)   # next-token distribution after 'mat'
next_id = torch.multinomial(probs, 1)        # or probs.argmax(-1) for greedy
loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten())   # training
```

#### Step 10. Model card arithmetic
- **Weights:** 7B parameters; stored in bf16 (2 bytes each) that is about 13.0 GiB.
- **Training compute:** with the rule of thumb $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 7B$ parameters and $D = 2.3T$ tokens give $C \approx 9.66 \times 10^{22}$ FLOPs. This is an estimate, not a reported figure.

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
