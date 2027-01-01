# Mistral 5 Flash Preview (422B-A24B)

**Mistral AI** · Released 2026-12-17 · #143 of 152 (oldest → newest)

> Mistral 5 Flash is a vision-language model. Its text decoder combines 40 Gated DeltaProduct layers with 12 sparse multi-query attention layers.

[![Mistral 5 Flash Preview (422B-A24B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-flash-preview-422b-a24b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-flash-preview-422b-a24b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 422.1B total, 24.1B active (5.7% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Mistral 5 Ecosystem Open-Weight License |
| Model release date | 2026-12-17 |
| Decoder type | Hybrid MoE |
| Attention | Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 32 query heads. |
| Layer mix | 52 blocks (40 Gated DeltaProduct + 12 sparse MQA). 36 use shortcut latent MoE, 4 use a dense FFN, and 12 skip the FFN. |
| KV cache / token (bf16) | 15 KiB (includes indexer keys) · Very low |
| Key detail | The router selects 10 of 512 experts before the attention layer runs. These experts can run in parallel with attention. The shared expert uses the attention output. |
| Implementation note | The router reads all 5,632 input dimensions. The routed experts work in 1,536 dimensions. The model applies RMSNorm to their weighted sum before projecting it back to 5,632 dimensions. ([Mistral 5 MoE implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 30T tokens Mistral and NVIDIA pretrained Flash from scratch in two stages (21T and 9T tokens) using sequences of 8,192 tokens. Mistral supplied 91.31% of the data and NVIDIA supplied 8.69%. ([Mistral 5 Flash model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview#model-provenance)) |
| Post-training methods | Not disclosed Mistral post-trained Flash using the same alignment and safety approach as in earlier releases. The model card does not specify the methods. ([Mistral 5 release](https://mistral.ai/news/mistral-5/), [Mistral 5 Flash model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview#model-provenance)) |
| AA Intelligence Index v5.1 | Total score 36.7 Knowledge Work 60.6 Coding 32.7 Science 14.5 General 38.8 |
| AA Intelligence Index v5.0.2 | Total score 40.4 Knowledge Work 54.9 Coding 32.7 Science 35.1 General 38.8 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 5,632 |
| $L$ (decoder layers) | 52 |
| $d_{ff}$ (dense FFN width) | 22,528 |
| Experts per MoE layer | 10 of 512 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 7,168 |
| $d_{\ell}$ (latent expert width) | 1,536 |
| $\lvert V\rvert$ (vocabulary) | 262,144 |
| Context | 1M |
| KV cache per token | 7,680 values over all layers (15 KiB in bf16) |

From the architecture diagram:

- 52 blocks, 92 sublayers: 40 Gated DeltaProduct and 12 sparse MQA mixers; 36 latent MoE layers, 4 dense FFNs (blocks 1-2 and 51-52) and 12 blocks with no FFN
- Gated DeltaProduct: 40 heads, 128 dims per query/key, 64 per value, Conv1D kernel 4, 3 Householder (delta-rule) updates per token, RMSNorm and SiLU output gate
- Sparse MQA: 32 query heads, 1 KV head, 256 dims per head, NoPE, 8 indexer heads of size 128 picking up to 2,048 tokens per query
- 3 residual streams with pre-RMSNorm
- Shortcut latent MoE: sigmoid router reads the input before the mixer; routed path down-projects 5,632 to 1,536, 10 of 512 experts (width 7,168), RMSNorm and up-projects back; 1 shared expert (7,168) on the input after the mixer; clamped squared ReLU; dense FFN 5,632 to 22,528

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>262,144 × 5,632"]
  subgraph BLK["Decoder block × 52"]
    direction TB
    R1["mHC pre<br/>3 streams → 1"]
    N1["RMSNorm 1"]
    R1 --> N1
    M1a["Gated DeltaProduct"]
    N1 -- "most layers" --> M1a
    M1b["Multi-query attention<br/>NoPE, sparse (indexer top-k)"]
    N1 -- "some layers" --> M1b
    A1(["mHC post<br/>+ residual"])
    M1a --> A1
    M1b --> A1
    R2["mHC pre<br/>3 streams → 1"]
    N2["RMSNorm 2"]
    R2 --> N2
    F1["LatentMoE (ReLU² MLP experts)<br/>10 of 512 routed + 1 shared<br/>expert width 7,168<br/>latent width 1,536"]
    N2 --> F1
    A2(["mHC post<br/>+ residual"])
    F1 --> A2
    A1 --> R2
    A1 -. residual .-> A2
    SC["Shortcut MoE"]
    A1 -.-> SC
    SC -.-> A2
  end
  EMB --> R1
  EMB -. residual .-> A1
  A2 --> HD["mHC head (3 → 1)"]
  HD --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 262,144 logits"]
  OUT --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### Step-by-step walkthrough: one sentence through Mistral 5 Flash Preview (422B-A24B)

This walkthrough follows *The cat sat on the mat* through Mistral 5 Flash Preview (422B-A24B) from raw text to a next-token probability, one operation at a time. Each step gives the algorithm, the tensor shape after every operation (with this model's real sizes), a short PyTorch snippet that does the same thing, and a small worked example. The toy vectors are made up and kept to 4 numbers so you can check them by hand; every size and count is this model's own.

**Dimensions used below**
| Symbol | Meaning | Value in Mistral 5 Flash Preview (422B-A24B) |
|---|---|---|
| $B$ | batch size (sentences processed together) | 1 |
| $T$ | sequence length in tokens | 6 |
| $d_{\text{model}}$ | model width: length of every token vector in the residual stream | 5,632 |
| $L$ | number of decoder layers | 52 |
| $\lvert V\rvert$ | vocabulary size | 262,144 |
| $n_h$ | query heads per attention layer | 32 |
| $n_{kv}$ | key/value heads per attention layer | not given |
| $d_h$ | width of one attention head | not given |
| $d_{ff}$ | hidden width of the dense feed-forward network | 22,528 |
| $E$, $k$ | routed experts per MoE layer, experts chosen per token | 512, 10 |

#### Step 1. Tokenize the text (byte-pair encoding)

A network can only multiply numbers, so the text first becomes a list of integers. Two extremes don't work well: one id per *word* needs millions of ids and still fails on new words, while one id per *byte* needs only 256 ids but makes every sentence 3 to 4 times longer, and attention cost grows with the square of the length. Subword tokenizers sit in between: common words are one token, rare words are split into a few pieces, and any string can still be written, because single bytes remain in the vocabulary.

**Tokenizer of Mistral 5 Flash Preview (422B-A24B):** a subword tokenizer with $262{,}144$ entries; the diagram does not name the scheme, but nearly all current LLMs use byte-level BPE, described below.

**Training the merges (done once, before the model is trained).** Byte-level BPE learns its vocabulary from a large text sample:

1. Pre-split the text with a regular expression into chunks $c_1, c_2, \dots$ (words with their leading space, numbers, punctuation), so merges never cross a word boundary.
2. Write each chunk as UTF-8 bytes $b = (b_1, \dots, b_l)$ with $b_i \in \{0, \dots, 255\}$. The starting vocabulary is the 256 bytes, $V_0 = \{0, \dots, 255\}$.
3. For $k = 1, 2, \dots, N$: count every adjacent pair of ids in the whole sample, take the most frequent pair $(p_k, q_k) = \arg\max_{(p,q)} \mathrm{freq}(p, q)$, give it a new id $r_k = 255 + k$, add it to the vocabulary ($V_k = V_{k-1} \cup \{r_k\}$) and replace every occurrence of the pair by $r_k$.
4. Stop after $N$ merges. With $\lvert V\rvert = 262{,}144$, $N$ is about 261{,}888 minus the special tokens. The ordered merge list $\mathcal{M} = ((p_1, q_1) \to r_1, \dots)$ *is* the tokenizer.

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
- Parameter: the embedding matrix $W_E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$, one row per vocabulary entry: $262{,}144$ × $5{,}632$ = 1.48B numbers (2.8 GiB in bf16).
- Lookup: $E_{b,t,:} = W_E[x_{b,t}, :]$ for every batch index $b$ and position $t$.
- Output: $E \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, shape $(1,\ 6,\ 5{,}632)$: one vector per token.

Toy example with $d_{\text{model}} = 4$: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$ and row $x_2$ (`␣sat`) is $[0.0,\ 0.5,\ 0.1,\ -0.2]$, those two rows are the vectors for *cat* and *sat*. Their dot product, $0.1 \cdot 0 + (-0.3)(0.5) + 0.8 \cdot 0.1 + 0.05(-0.2) = -0.08$, is close to zero: in this toy space the two words are unrelated.

```python
tok_emb = nn.Embedding(262144, 5632)   # W_E: |V| x d_model
h = tok_emb(x)                          # (B, T, d_model) = (1, 6, 5632)
```

#### Step 3. Position information

Attention compares every token with every other token and, on its own, has no idea of order: *The cat sat on the mat* and *The mat sat on the cat* would contain the same set of vectors. Position has to be injected somewhere.

**No explicit positions (NoPE).** Nothing is added or rotated. The causal mask (Step 5) still breaks the symmetry: *cat* can only see *The* and itself while *mat* sees all six tokens, and the network learns to infer position from that.

The recurrent layers (Gated DeltaProduct) need no position signal at all: they process tokens strictly in order, so order is built into their state.

#### Step 4. Normalization

Sums of many vectors drift in size from layer to layer. A norm layer rescales each token vector to a standard size before a sublayer reads it, which keeps activations and gradients in a range where training is stable.

**Mistral 5 Flash Preview (422B-A24B) uses RMSNorm.** Each sublayer reads a normalized copy of the residual stream (pre-norm); the stream itself is never normalized in place. Counting the final norm before the output layer, that is 105 norm layers, each with its own $5{,}632$ learned gains $\gamma$ (591.36k parameters in total).

**Algorithm 3 · RMSNorm** (applied to each token vector $x \in \mathbb{R}^{d_{\text{model}}}$ separately)
1. Mean of squares: $\overline{x^2} = \frac{1}{d_{\text{model}}} \sum_i x_i^2$.
2. Root mean square: $\mathrm{rms}(x) = \sqrt{\overline{x^2} + \varepsilon}$, where $\varepsilon$ (about $10^{-6}$) prevents division by zero.
3. Rescale and apply the learned per-channel gain $\gamma$: $y = \gamma \odot x / \mathrm{rms}(x)$. There is no mean subtraction and no bias.

Worked example, $x = [2,\ -1,\ 0,\ 3]$: $\overline{x^2} = (4 + 1 + 0 + 9)/4 = 3.5$, $\mathrm{rms} = \sqrt{3.5} = 1.871$, so $y = [1.069,\ -0.535,\ 0,\ 1.604]$ (with $\gamma = 1$, its value at initialization). The direction is unchanged; the RMS of $y$ is now 1.

```python
class RMSNorm(nn.Module):
    def __init__(self, d=5632, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps   # gamma
    def forward(self, x):                  # x: (B, T, d_model)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

#### Step 5. Mixing information across tokens

Attention lets each token build its output as a weighted average of other tokens' value vectors, weighted by how well its query matches their keys.

**Algorithm 4 · Causal self-attention**
1. Project the normalized tokens to queries, keys and values and split them into heads.
2. Score every query against every earlier key: $S = QK^{\top}/\sqrt{d_h}$, add the causal mask, softmax each row.
3. Average the value vectors with those weights, merge the heads, project back to $d_{\text{model}}$ and add to the residual stream.

**Sparse selection.** A small, cheap indexer first scores all earlier tokens for each query and keeps only the top-scoring ones; full attention then runs on that subset. With 6 tokens everything is kept; at 100k tokens this saves most of the work.

Worked example, one head, the row for *mat*: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ give softmax weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$; *cat*'s row has only *The* and *cat* visible.

Its Gated DeltaProduct layers replace attention with a recurrent memory. For each head they keep a state matrix $S_t$ of fixed size $d_k \times d_v$ and, token by token:
1. compute a key $k_t$, value $v_t$, query $q_t$ and gates from the token (shapes $(1, d_k)$, $(1, d_v)$, $(1, d_k)$);
2. update the state: decay it with a gate $\alpha_t \in (0, 1)$, then write the new association, $S_t = \alpha_t S_{t-1} + \text{(write of } k_t, v_t)$; in the delta-rule variants the write first erases what was stored under $k_t$: $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^{\top}) + \beta_t k_t v_t^{\top}$;
3. read the output $o_t = S_t^{\top} q_t$, gate it and project it back to $d_{\text{model}}$.

For our sentence: *The* writes into an empty state, *cat* reads what *The* wrote and adds itself, and so on to *mat*. The state has the same size after 6 tokens as after 100,000, so these layers need no growing KV cache and cost the same per token at any context length.

#### Step 6. Feed-forward network

After attention has mixed information across tokens, every token is transformed on its own by the same MLP: tokens do not interact here. The MLP holds most of the model's parameters and is where much of its factual knowledge is stored.

**Algorithm 5 · ReLU² feed-forward** (input $\bar h$, shape $(1,\ 6,\ 5{,}632)$)
1. Up projection: $u = \bar h W_1 + b_1$, shape $(1,\ 6,\ 22{,}528)$ (4 × wider).
2. Activation: $a = \mathrm{ReLU}(u)^2$.
3. Down projection: $y = a W_2 + b_2$, back to $(1,\ 6,\ 5{,}632)$.
4. Residual add: $h \leftarrow h + y$.

Toy values: $\mathrm{ReLU}(2)^2 = 4$, $\mathrm{ReLU}(-2)^2 = 0$: negative inputs switch a unit off completely.

Cost: two matrices of $5{,}632 \times 22{,}528$ = 253.76M parameters per dense FFN layer, and about $2 \times$ that many multiply-adds per token (507.51M FLOPs for each of our 6 tokens).

```python
up, down = nn.Linear(5632, 22528), nn.Linear(22528, 5632)
y = down(torch.relu(up(h_bar))**2)      # (1, 6, 22528) inside, (1, 6, 5632) out
h = h + drop(y)                                    # dropout p = 0.0
```

**Algorithm 5b · Mixture of experts.** In Mistral 5 Flash Preview (422B-A24B) the FFN is a mixture of experts. Each MoE layer holds 512 experts of width 7,168.
1. **Route.** A router $W_r \in \mathbb{R}^{d_{\text{model}} \times E}$ scores every expert for every token: shape $(1,\ 6,\ 512)$.
2. **Select.** Keep the top 10 scores per token: an index tensor of shape $(1,\ 6,\ 10)$. Different tokens pick different experts.
3. **Weight.** Normalize the kept scores so they sum to 1 (softmax or division by their sum).
4. **Compute.** Send each token only to its chosen experts, each a small ReLU² MLP, and sum their outputs with the weights; add the output of the 1 shared expert, which every token uses.
5. **Residual add** as for a dense FFN.

Worked example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3 with weights $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, so the output is $0.5625\,\mathrm{FFN}_1(\bar h) + 0.4375\,\mathrm{FFN}_3(\bar h)$. *mat* might use two completely different experts.

Cost in Mistral 5 Flash Preview (422B-A24B): one expert has 80.74M parameters, so one MoE layer stores 41.34B in routed experts, but each token runs only 11 experts (888.14M). That gap is why an MoE model can be very large yet cheap per token.

```python
logits = router(h_bar)                          # (1, 6, 512)
weights, idx = logits.softmax(-1).topk(10, dim=-1)   # (1, 6, 10) each
weights = weights / weights.sum(-1, keepdim=True)
y = sum(weights[..., j:j+1] * experts_apply(idx[..., j], h_bar) for j in range(weights.shape[-1]))
y = y + shared_expert(h_bar)
h = h + y
```

#### Step 7. Dropout (training only)

**Algorithm 6 · Dropout with rate $p$.** During training, draw a random keep-mask $\mu_i \sim \mathrm{Bernoulli}(1 - p)$ for every number, zero the dropped ones and divide the rest by $1 - p$: $y_i = \mu_i x_i / (1 - p)$. The division keeps the expected value $\mathbb{E}[y_i] = x_i$, so nothing has to change at inference, where dropout is switched off ($y = x$).

The diagram shows no dropout, and large pretraining runs like Mistral 5 Flash Preview (422B-A24B)'s normally use $p = 0$: the model sees most of its training text only once, so overfitting, the problem dropout addresses, is not the bottleneck. The `drop(...)` calls in the snippets are therefore identities here; they mark where dropout would go (embedding sum, attention weights, sublayer outputs) if it were enabled, for example when fine-tuning on a small dataset.

Worked example with $p = 0.25$: $x = [0.5,\ 1,\ -0.2,\ 0.8]$ and mask $\mu = [1,\ 0,\ 1,\ 1]$ give $y = [0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75 = 1.333$).

#### Step 8. Assembling the decoder block and the full model

One block applies Steps 4 to 6 twice: normalize, the mixer of Step 5 (attention or recurrent), add; normalize, feed-forward, add. Mistral 5 Flash Preview (422B-A24B) stacks 52 blocks, each with its own weights. The hidden state keeps shape $(1,\ 6,\ 5{,}632)$ all the way through.

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{Norm}(h^{(\ell-1)})\big) \;\Rightarrow\; h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{FFN}\big(\mathrm{Norm}(h^{(\ell)})\big), \qquad \ell = 1, \dots, 52
$$

Here $h^{(\ell)}$ is the residual stream after block $\ell$ and $\mathrm{Mix}$ is the token mixer. Worked example of one residual add: $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. Each sublayer only nudges the stream, which keeps a direct path from the output back to the embeddings for gradients.

```python
config = dict(
    vocab_size=262144,
    d_model=5632,
    n_layers=52,
    n_heads=32,
    n_kv_heads=?,
    head_dim=?,
    d_ff=22528,
    n_experts=512,
    top_k=10,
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
    for block in blocks:                 # 52 blocks
        h = block(h)
    h = final_norm(h)
    return h @ W_U                       # Step 9: (B, T, |V|) logits
```

#### Step 9. Unembedding: from hidden state to the next token

**Step 9.1 · Logits.** The final normalized hidden states are multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times \lvert V\rvert}$: $z = \mathrm{Norm}(h^{(L)})\, W_U$, shape $(1,\ 6,\ 262{,}144)$. Row $t$ scores every vocabulary entry as the token at position $t + 1$. Training uses all 6 rows at once; generation only needs the last row, the one for *mat*.

**No weight tying.** Mistral 5 Flash Preview (422B-A24B) has a separate output matrix with 1.48B more parameters, so input and output token vectors can differ.

**Step 9.2 · Softmax with temperature.** $P(v) = e^{z_v/\tau} / \sum_u e^{z_u/\tau}$. Temperature $\tau < 1$ sharpens the distribution, $\tau > 1$ flattens it, $\tau \to 0$ becomes greedy.

Worked example for the row of *mat*, three candidates: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. At $\tau = 1$: $e^{3.1} = 22.2$, $e^{2.0} = 7.39$, $e^{1.2} = 3.32$, sum $32.91$, so $P = [0.675,\ 0.225,\ 0.101]$. At $\tau = 0.7$: $P = [0.785,\ 0.163,\ 0.052]$, more peaked.

**Step 9.3 · Select a token.** Greedy decoding takes $\arg\max_v P(v)$ (here `.`); sampling draws $v \sim P$, usually after keeping only the top-$k$ tokens or the smallest set whose probabilities add up to $p$ (top-$p$).

**Step 9.4 · Decode.** The chosen id is turned back into bytes by undoing the BPE merges (Step 1) and appended to the text. The new token is appended to $x$ and the model runs again for the next one; keys and values of earlier tokens are cached, so each new step only processes one token.

**Training loss.** The target for position $t$ is the real token $x_{t+1}$. If the model gave `.` probability $0.675$, that position's loss is $-\ln 0.675 = 0.393$. The loss is averaged over all positions and all training text, and backpropagation adjusts every weight above to lower it.

**Multi-token prediction.** An extra head also predicts the token after next during training (a denser signal); at inference it drafts tokens that the main model verifies in one pass.

```python
logits = final_norm(h) @ W_U                # (1, 6, 262144)
probs = (logits[:, -1] / temperature).softmax(-1)   # next-token distribution after 'mat'
next_id = torch.multinomial(probs, 1)        # or probs.argmax(-1) for greedy
loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten())   # training
```

#### Step 10. Model card arithmetic
- **Weights:** 422.1B parameters, 24.1B active per token; stored in bf16 (2 bytes each) that is about 786.2 GiB.
- **KV cache:** 7,680 numbers per token over all layers (15.0 KiB in bf16); our 6 tokens use 46,080 numbers, and a full context of 100,000 tokens would use 1.4 GiB.
- **Training compute:** with the rule of thumb $C \approx 6ND$ (about 6 floating-point operations per parameter per training token: 2 forward, 4 backward), $N = 24.1B$ active parameters and $D = 30T$ tokens give $C \approx 4.34 \times 10^{24}$ FLOPs. This is an estimate, not a reported figure.

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262,144 and $d_{\text{model}} = 5{,}632$.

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

Mistral 5 Flash Preview (422B-A24B) interleaves softmax attention with linear-time mixers: *Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 32 query heads.*.

#### Attention: MQA (multi-query attention)

All query heads share a single key/value head ($n_{kv} = 1$). Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{1} = \bar h\, W^K_{1},\quad V_{1} = \bar h\, W^V_{1},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{1}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{1},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

where

- $Q_i$: queries of head $i$ (one $d_h$-wide row per token)
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $W^Q_i, W^K, W^V$: learned query / key / value projections, $d_{\text{model}} \times d_h$ each
- $K_{g(i)}$: keys read by query head $i$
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

**Why this design:** Sharing one key/value head across all query heads makes the KV cache $n_h$ times smaller and decoding faster, at a small cost in quality.

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

**Why this design:** Without explicit positions, the causal mask alone still tells a token what came before it. Dropping positional signals can help a model generalize to contexts longer than it was trained on.

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions (typically 2,048):

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

where

- $I_{t,s}$: indexer score: how relevant key $s$ looks to query $t$
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $H_I$: number of indexer heads
- $w_{t,j}$: weight of indexer head $j$ for query $t$
- $\mathrm{ReLU}$: rectified linear unit, $\max(0,\cdot)$
- $I$: identity matrix
- $q^{I}_{t,j}, k^{I}_{s}$: small indexer query and key
- $\mathcal{S}_t$: set of key positions selected for query $t$
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $o_t$: attention (or memory read-out) output of token $t$

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

**Why this design:** Only a small fraction of past tokens matter for any one query. A cheap indexer finds them, so the expensive attention runs over $k$ tokens instead of the whole context.

#### Token mixer: Gated DeltaProduct

DeltaProduct applies $n_r$ delta-rule (Householder) updates per token instead of one, which gives a more expressive state transition:

$$
S_{t,0} = \alpha_t S_{t-1},\qquad S_{t,j} = S_{t,j-1}\big(I - \beta_{t,j} k_{t,j}k_{t,j}^{\top}\big) + \beta_{t,j} v_{t,j}k_{t,j}^{\top},\quad j = 1..n_r
$$

$$
S_t = S_{t,n_r},\qquad o_t = S_t\, q_t
$$

where

- $\alpha_t$: decay gate: how much old memory survives
- $a_t$: data-dependent decay of the state, between 0 and 1
- $S_t$: recurrent state matrix ($d_k \times d_v$) that replaces the KV cache
- $S_{t,j}$: state after the $j$-th Householder update of token $t$
- $\beta_t$: write strength of the delta-rule update
- $k_t$: key of token $t$ (where to write in the state)
- $n_r$: number of Householder (delta-rule) steps per token
- $q_t$: query of token $t$ (what to read from the state)

**Why this design:** Several Householder updates per token make the state transition more expressive than one rank-1 update, which improves state tracking at a modest extra cost.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 5{,}632$, $d_{ff} = 22{,}528$. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection.

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $10$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 7{,}168$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 1{,}536$ (from $d_{\text{model}} = 5{,}632$). The shared expert stays at full width. The MoE is a shortcut branch: it reads the stream earlier in the block and its output is added at the end of the block, so it runs in parallel with the attention sublayers (section 5).

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 10),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

where

- $s_j$: router score of expert $j$
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $W_{\downarrow}, W_{\uparrow}$: down- and up-projection around the latent experts
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token
- $d_{\ell}$: latent width the routed experts run in
- $\ell$: layer index

**Why this design:** An MoE layer stores many expert FFNs but runs only $k$ of them per token, so total capacity grows with $E$ while compute per token stays close to that of one small FFN. A shared expert learns what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Shortcut MoE

The MoE branch reads the stream part-way through the block, and its output is added only at the end, so it overlaps with the dense sublayers in between:

$$
h^{(\ell)} = \mathrm{DenseSublayers}\big(h^{(\ell-1)}\big) + \mathrm{MoE}\big(\mathrm{RMSNorm}(h^{\text{mid}})\big)
$$

where

- $\mathrm{DenseSublayers}$: the block's attention and dense-FFN sublayers
- $h^{\text{mid}}$: residual stream part-way through the block

**Why this design:** Starting the MoE early and adding its result late lets its expert communication overlap with the dense sublayers, which hides most of the MoE latency.

### Manifold-constrained hyper-connections (mHC)

The residual stream widens to $n = 3$ parallel streams $H \in \mathbb{R}^{n\times d}$. Learned maps read from the streams, write to them, and mix them. The mixing matrix is kept doubly stochastic (Sinkhorn), so the signal norm stays stable:

$$
H^{(\ell)} = \mathcal{H}^{\text{res}}_\ell\, H^{(\ell-1)} + (\mathcal{H}^{\text{post}}_\ell)^{\top}\, F\big(\mathcal{H}^{\text{pre}}_\ell H^{(\ell-1)}\big),\qquad \mathcal{H}^{\text{res}}_\ell \in \text{Birkhoff polytope}
$$

where

- $H^{(\ell)}$: the $n$ parallel residual streams after layer $\ell$
- $\mathcal{H}^{\text{res}}_\ell$: stream-mixing matrix (doubly stochastic)
- $\mathcal{H}^{\text{pre}}_\ell, \mathcal{H}^{\text{post}}_\ell$: maps that read the sublayer input from the streams and write its output back
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

Before the final norm an mHC head mixes the 3 streams back into one (3 to 1).

**Why this design:** Widening the residual stream into several streams increases its capacity. Constraining the mixing matrix to be doubly stochastic stops the signal from growing or shrinking across many layers.

### 6. Layer stack

Layer mix: **52 blocks (40 Gated DeltaProduct + 12 sparse MQA). 36 use shortcut latent MoE, 4 use a dense FFN, and 12 skip the FFN.**.

$$
h^{(52)} = \big(\mathrm{Block}_{52} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 7,680 cached values over all layers, 15 KiB in bf16.

Each of the 12 sparse MQA layers stores a 256-element key, a 256-element value, and a 128-element indexer key per token. The estimate excludes the fixed-size Gated DeltaProduct state and the multi-token predictor. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html#mistral-5-flash)
- [Model configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/params.json)
- [Model license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md)
- [Estimate memory for Mistral 5 Flash Preview 422B-A24B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-5-flash-preview-422b-a24b)

---
Source: [Mistral 5 Flash Preview (422B-A24B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-5-flash-preview-422b-a24b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
