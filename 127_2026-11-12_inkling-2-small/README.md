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

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 200k and $d_{\text{model}} = 4{,}608$. The embedding then passes through a RMSNorm before the first block:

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

#### Position: learned relative bias

Each head adds a learned bias indexed by the query–key distance:

$$
S_{i,ts} \leftarrow S_{i,ts} + b_i(t - s)
$$

#### QK-Norm

Queries and keys are L2-normalized (or clipped) per head before the dot product:

$$
\hat q = \frac{q}{\lVert q\rVert_2},\quad \hat k = \frac{k}{\lVert k\rVert_2},\qquad S_{ts} = \tau\, \hat q_t^{\top}\hat k_s
$$

#### Sliding-window attention

Local and global layers alternate 5:1: 5 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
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

Each MoE layer holds $384$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. Each routed expert has width $d_{ff}^{(e)} = 2{,}304$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{384},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Each sublayer input is a learned softmax-weighted mix of the earlier block outputs $b_0..b_{j-1}$ (and the current partial sum), rather than their plain sum. The layers are grouped into 8 blocks; $b_0$ is the token embedding and $b_i$ the summary of block $i$. A final block AttnRes mixes all summaries before the last norm.

$$
h^{\text{in}}_{j} = \sum_{i<j} \alpha_{j,i}\, b_i,\qquad \alpha_{j,\cdot} = \mathrm{softmax}_i\big(w_j^{\top}\,\mathrm{RMSNorm}(b_i)\big)
$$

### 6. Layer stack

Layer mix: **40 sliding-window + 8 global GQA**. With a 5:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 6 = 0$, and the sliding-window attention otherwise.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 98,304 cached values over all layers, 192 KiB in bf16.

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

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(k)}_t = \mathrm{Block}_k\big(W_k[\mathrm{RMSNorm}(h'^{(k-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+k}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{(k)}_{\text{MTP}}
$$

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
