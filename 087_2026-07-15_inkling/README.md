# Inkling (975B)

**Thinking Machines Lab** · Released 2026-07-15 · #87 of 152 (oldest → newest)

> Thinking Machines Lab's native multimodal model combines a 66-layer sparse MoE decoder with a 5:1 mix of local and global GQA.

[![Inkling (975B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 975B total, 41B active (4.2% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 200,058 (~200k) |
| License | Apache License 2.0 |
| Model release date | 2026-07-15 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm and learned relative-position bias in a 5:1 sliding-window/global pattern |
| Layer mix | 55 sliding-window + 11 global GQA |
| KV cache / token (bf16) | 484 KiB · Very high |
| Key detail | Uses learned relative-position bias instead of RoPE and adds four short convolutions to each decoder layer. Thinking Machines also released eight MTP layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 45T tokens Multimodal pretraining on text, images, audio, and video. ([Training overview](https://thinkingmachines.ai/news/introducing-inkling/)) |
| Post-training methods | SFT, RL Synthetic-data SFT bootstrap followed by large-scale asynchronous RL across multiple domains. ([Training overview](https://thinkingmachines.ai/news/introducing-inkling/)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 3.0 Science N/A General 26.5 |
| AA Intelligence Index v5.0.2 | Total score 12.5 Knowledge Work 13.6 Coding 3.0 Science 7.2 General 26.5 |
| AA Intelligence Index v4.3.2 | Total score 25.0 General 36.4 Scientific 18.7 Coding 24.0 Agents 18.7 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 6,144 |
| $L$ (decoder layers) | 66 |
| $n_h$ (query heads) | 64 |
| $d_{ff}$ (dense FFN width) | 24,576 |
| Experts per MoE layer | 6 of 256 routed + 2 shared |
| $d_{ff}^{(e)}$ (expert width) | 3,072 |
| Dense-FFN layers before MoE | 2 |
| $\lvert V\rvert$ (vocabulary) | 200k |
| Context | 1M |
| KV cache per token | 247,808 values over all layers (484 KiB in bf16) |

From the architecture diagram:

- Embedding RMSNorm right after the token embedding
- GQA and sliding-window attention in a 5:1 ratio with learned relative-position bias, QK-Norm and K/V short convolutions
- A kernel-4 short convolution follows both the attention output and the MoE output before each residual add
- First 2 blocks dense (FFN 24,576); then 6 routed + 2 shared of 256 experts, about 41B of 975B active
- Vision hMLP, dMel audio embedding and 8 MTP layers are not shown

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 200k and $d_{\text{model}} = 6{,}144$. The embedding then passes through a RMSNorm before the first block:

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

Inkling (975B) interleaves softmax attention with linear-time mixers: *GQA with QK-Norm and learned relative-position bias in a 5:1 sliding-window/global pattern*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $64$ query heads map onto $n_{kv}$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Position: learned relative bias

Each head adds a learned bias indexed by the query–key distance:

$$
S_{i,ts} \leftarrow S_{i,ts} + b_i(t - s)
$$

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

In a 5:1 pattern, 5 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 6{,}144$, $d_{ff} = 24{,}576$. It is used in the first 2 layers, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $6$. 2 shared experts always run. The first 2 layers keep a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 3{,}072$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \sum_{m=1}^{2} \mathrm{FFN}^{\text{sh}}_m(x)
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

### 6. Layer stack

Layer mix: **55 sliding-window + 11 global GQA**. With a 5:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 6 = 0$, and the cheaper mixer otherwise.

$$
h^{(66)} = \big(\mathrm{Block}_{66} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 247,808 cached values over all layers, 484 KiB in bf16.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/thinkingmachines/Inkling/blob/main/config.json)
- [Technical report](https://thinkingmachines.ai/news/introducing-inkling/)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Inkling](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=inkling)

---
Source: [Inkling (975B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/inkling/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
