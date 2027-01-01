# AliceAI-Foundation (80B-A3B-Base)

**Yandex** · Released 2026-09-21 · #105 of 152 (oldest → newest)

> Yandex's AliceAI base model repeats a group of three Kimi Delta Attention layers and one gated grouped-query attention layer 12 times. All 48 layers use a mixture of experts.

[![AliceAI-Foundation (80B-A3B-Base) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/aliceai-foundation-80b-a3b-base.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/aliceai-foundation-80b-a3b-base.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 80B total, 3B active (3.8% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 129,024 |
| License | Apache License 2.0 |
| Model release date | 2026-09-21 |
| Decoder type | Sparse hybrid |
| Attention | Kimi Delta Attention and gated GQA with 16 query heads and 2 KV heads |
| Layer mix | 36 Kimi Delta Attention + 12 gated GQA, plus 1 MTP layer |
| KV cache / token (bf16) | 24 KiB · Very low |
| Key detail | Block Attention Residuals let each group of layers learn how much to draw from earlier blocks. Each MoE layer selects 10 of 512 routed experts and one shared expert per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 18.07T tokens across four stages General pretraining used 17.5T tokens. Two context-extension stages added 50B and 240B tokens, followed by 280B tokens of reasoning and agent data. ([Technical report, training stages](https://arxiv.org/html/2611.34529v1#S4.SS1)) |
| Post-training methods | None (base model) Yandex released the pretrained base checkpoint. Reasoning traces and tool-use examples were part of pretraining. ([Yandex release announcement](https://www.yandex.com/company/news/2026-09-21)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 48 |
| Experts per MoE layer | 10 of 512 routed + 1 shared |
| $\lvert V\rvert$ (vocabulary) | 129k |
| Context | 256k |
| KV cache per token | 12,288 values over all layers (24 KiB in bf16) |

From the architecture diagram:

- 3:1 pattern of Kimi Delta Attention and gated GQA (QK-Norm, sigmoid output gate), each followed by MoE; partial RoPE only in attention layers
- Block Attention Residuals: 12 groups of 4 blocks; each sublayer input is an alpha-weighted mix (learned query w) of the embedding, earlier block summaries and the current group sum; a final block AttnRes before the last RMSNorm
- KDA: Conv+SiLU on Q/K/V, L2-normalized Q/K, alpha/beta gates, RMSNorm and sigmoid output gate
- MoE: 10 of 512 routed experts plus 1 shared; 3B of 80B active; 1 MTP layer not shown

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 129k and $d_{\text{model}} = 2{,}048$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

AliceAI-Foundation (80B-A3B-Base) interleaves softmax attention with linear-time mixers: *Kimi Delta Attention and gated GQA with 16 query heads and 2 KV heads*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $2$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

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

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $10$. A shared expert always runs.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 10),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### Block attention residuals

Each sublayer input is a learned softmax-weighted mix of the earlier block outputs $b_0..b_{j-1}$ (and the current partial sum), rather than their plain sum. The layers are grouped into 12 blocks; $b_0$ is the token embedding and $b_i$ the summary of block $i$. A final block AttnRes mixes all summaries before the last norm.

$$
h^{\text{in}}_{j} = \sum_{i<j} \alpha_{j,i}\, b_i,\qquad \alpha_{j,\cdot} = \mathrm{softmax}_i\big(w_j^{\top}\,\mathrm{RMSNorm}(b_i)\big)
$$

### 6. Layer stack

Layer mix: **36 Kimi Delta Attention + 12 gated GQA, plus 1 MTP layer**. With a 3:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 4 = 0$, and the linear-time mixer otherwise.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 12,288 cached values over all layers, 24 KiB in bf16.

The 12 GQA layers each store two 256-element key heads and two value heads per token. The estimate excludes fixed-size Kimi Delta Attention state and the MTP layer. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(k)}_t = \mathrm{Block}_k\big(W_k[\mathrm{RMSNorm}(h'^{(k-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+k}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{(k)}_{\text{MTP}}
$$

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2611.34529)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for AliceAI-Foundation 80B-A3B-Base](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=aliceai-foundation-80b-a3b-base)

---
Source: [AliceAI-Foundation (80B-A3B-Base) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/aliceai-foundation-80b-a3b-base/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
