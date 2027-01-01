# Inkling 2 Mini (26.4B)

**Thinking Machines Lab** · Released 2026-11-20 · #132 of 152 (oldest → newest)

> Inkling 2 Mini runs its middle 12 layers three times with shared weights. The first and last six layers each run once, giving 48 layer applications per token from 24 distinct layers.

[![Inkling 2 Mini (26.4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-mini.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-mini.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 26.4B total, 3.4B unique active (12.9% active), 5.4B weight activations per token |
| Context (tokens) | 1,048,576 |
| Vocabulary | 200,058 (padded to 201,024) |
| License | Apache License 2.0 |
| Model release date | 2026-11-20 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with learned relative-position bias, 24 query heads, and 8 KV heads |
| Layer mix | 5 sliding-window (1,024 tokens) + 1 global GQA per block |
| KV cache / token (bf16) | 192 KiB · High |
| Key detail | All three passes start from the output of layers 1–6. Passes two and three also receive a gated message from the previous pass. Each MoE layer selects 8 of 128 experts per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 1T tokens after expert pruning During mid-training, each layer went from 384 experts to 128. The remaining experts trained on 1T tokens distilled from a larger Inkling model. The full pretraining token count is undisclosed. ([Pruning and healing](https://thinkingmachines.ai/news/inkling-2-mini/#pruning-and-healing)) |
| Post-training methods | SFT, RL, Distillation Supervised fine-tuning was followed by 2.2T tokens of RL over 2,000 steps. The team also used on-policy distillation for alignment. ([Training overview](https://thinkingmachines.ai/news/inkling-2-mini/#training-inkling-2-mini)) |
| AA Intelligence Index v5.1 | Total score 19.0 Knowledge Work 36.9 Coding 11.3 Science 0.9 General 27.0 |
| AA Intelligence Index v5.0.2 | Total score 20.1 Knowledge Work 34.6 Coding 11.3 Science 7.7 General 27.0 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,304 |
| $L$ (decoder layers) | 24 |
| $n_h$ (query heads) | 24 |
| $n_{kv}$ (KV heads) | 8 |
| $w$ (sliding window) | 1,024 tokens |
| Experts per MoE layer | 8 of 128 routed |
| $d_{ff}^{(e)}$ (expert width) | 1,152 |
| $\lvert V\rvert$ (vocabulary) | 200,058 |
| Context | 1M |
| KV cache per token | 98,304 values over all layers (192 KiB in bf16) |

From the architecture diagram:

- Looped stack: layers 1-6 run once, the same 12 middle layers run 3 passes (gated message on passes 2-3), layers 19-24 run once; 24 distinct layers, 48 applications
- Gated GQA: 24 query heads, 8 KV heads, 5 local (window 1,024) then 1 global; learned relative-position bias, K/V short convs, Q/K L2 clip, V norm
- Short conv (kernel 4) after attention and after MoE; Embedding RMSNorm; logit softcap 30
- Block Attention Residuals: 4 AttnRes blocks of 6 layers, over token embeddings and earlier block sums; global layers mix Q, K, V inputs separately
- MoE: 8 of 128 experts (width 1,152), no shared; softcapped SiLU SwiGLU; 3.4B unique active, 5.4B weight activations per token

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 200,058 and $d_{\text{model}} = 2{,}304$. The embedding then passes through a RMSNorm before the first block:

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

$$
h^{(0)}_t \leftarrow \mathrm{RMSNorm}\big(h^{(0)}_t\big)
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Inkling 2 Mini (26.4B) interleaves softmax attention with linear-time mixers: *Gated GQA with learned relative-position bias, 24 query heads, and 8 KV heads*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $24$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: learned relative bias

Each head adds a learned bias indexed by the query–key distance:

$$
S_{i,ts} \leftarrow S_{i,ts} + b_i(t - s)
$$

#### Sliding-window attention

Local and global layers alternate 5:1: 5 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 1{,}024
$$

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $128$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. Each routed expert has width $d_{ff}^{(e)} = 1{,}152$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### Short convolution on sublayer outputs

A depthwise causal convolution with kernel 4 follows the attention output and the MoE output, before each residual add:

$$
h \leftarrow h + \mathrm{Conv}_4\big(F(\mathrm{Norm}(h))\big),\qquad \mathrm{Conv}_4(y)_t = \sum_{j=0}^{3} w_j \odot y_{t-j}
$$

### Block attention residuals

Each sublayer input is a learned softmax-weighted mix of the earlier block outputs $b_0..b_{j-1}$ (and the current partial sum), rather than their plain sum. The layers are grouped into 4 blocks; $b_0$ is the token embedding and $b_i$ the summary of block $i$. A final block AttnRes mixes all summaries before the last norm.

$$
h^{\text{in}}_{j} = \sum_{i<j} \alpha_{j,i}\, b_i,\qquad \alpha_{j,\cdot} = \mathrm{softmax}_i\big(w_j^{\top}\,\mathrm{RMSNorm}(b_i)\big)
$$

### Looped (recurrent-depth) stack

The same block weights $\theta$ are applied for $R = 3$ passes. Some models re-inject the input-stack output $e$ before each pass:

$$
h^{[r]} = f_\theta\big(h^{[r-1]} (+\, e)\big),\quad r = 1..R,\qquad \text{block applications} = L_{\text{loop}} \times R
$$

### 6. Layer stack

Layer mix: **5 sliding-window (1,024 tokens) + 1 global GQA per block**. With a 5:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 6 = 0$, and the sliding-window attention otherwise.

KV cache per token (from the gallery's memory calculator): 98,304 cached values over all layers, 192 KiB in bf16.

Each of the 48 layer applications keeps its own KV cache. The estimate assumes full retention before sliding-window eviction and excludes the optional drafter and fixed-size short-convolution state.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Logits are soft-capped at $c = 30$ before the softmax:

$$
z \leftarrow c \tanh(z / c)
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)
- [Technical report](https://thinkingmachines.ai/model-card/inkling-2-mini/)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Inkling 2 Mini](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=inkling-2-mini)

---
Source: [Inkling 2 Mini (26.4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-mini/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
