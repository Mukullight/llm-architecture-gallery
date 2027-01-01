# Solar Open 2 (250B)

**Upstage** · Released 2026-07-22 · #93 of 152 (oldest → newest)

> Upstage's sparse hybrid alternates one gated GQA layer with three Kimi Delta Attention layers and reaches a 1M-token context without positional embeddings.

[![Solar Open 2 (250B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/solar-open-2.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/solar-open-2.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 250B total, 15B active (6% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 196,608 (~197k) |
| License | Upstage Solar License |
| Model release date | 2026-07-22 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Kimi Delta Attention and gated GQA with NoPE |
| Layer mix | 12 gated GQA + 36 Kimi Delta Attention |
| KV cache / token (bf16) | 48 KiB · Low |
| Key detail | Uses a repeating gated-GQA/KDA hybrid stack, kernel-4 ShortConv in KDA, and top-8 routing over 320 experts plus one shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~12T additional tokens After selective weight transfer from Solar Open 1, the stages consume 10T + 1T + 0.9T tokens. ([Technical report](https://arxiv.org/html/2607.20062v1)) |
| Post-training methods | SFT, RLVR, Distillation SFT and multi-domain verifiable RL are followed by specialist training and multi-teacher on-policy distillation. ([Technical report](https://arxiv.org/html/2607.20062v1)) |
| AA Intelligence Index v4.3.2 | Total score 24.7 General N/A Scientific 17.1 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $L$ (decoder layers) | 48 |
| Experts per MoE layer | 8 of 320 routed + 1 shared |
| Context | 1M |
| KV cache per token | 24,576 values over all layers (48 KiB in bf16) |

From the architecture diagram:

- 3:1 pattern repeated 12 times: layer 1 full gated GQA, layers 2-4 Kimi Delta Attention, each followed by MoE
- No positional encoding anywhere (NoPE)
- KDA: short convs, L2-normalized Q/K, sigmoid output gate
- 1 shared + 8 of 320 routed experts, about 15B of 250B active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Solar Open 2 (250B) interleaves softmax attention with linear-time mixers: *3:1 Kimi Delta Attention and gated GQA with NoPE*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $n_h$ query heads map onto $n_{kv}$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Token mixer: Kimi Delta Attention (KDA)

KDA is Gated DeltaNet with a channel-wise decay: a diagonal gate $\mathrm{Diag}(\alpha_t)$ lets each key channel forget at its own rate:

$$
S_t = \big(I - \beta_t\, k_t k_t^{\top}\big)\,\mathrm{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^{\top},\qquad o_t = S_t^{\top} q_t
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

Each MoE layer holds $320$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{320},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **12 gated GQA + 36 Kimi Delta Attention**. With a 3:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 4 = 0$, and the cheaper mixer otherwise.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 24,576 cached values over all layers, 48 KiB in bf16.

Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/upstage/Solar-Open2-250B/blob/main/config.json)
- [Technical report](https://huggingface.co/upstage/Solar-Open2-250B/blob/main/Solar_Open_2_Tech_Report.pdf)
- [Model license](https://huggingface.co/upstage/Solar-Open2-250B/blob/main/LICENSE)
- [Estimate memory for Solar Open 2](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=solar-open-2)

---
Source: [Solar Open 2 (250B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/solar-open-2/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
