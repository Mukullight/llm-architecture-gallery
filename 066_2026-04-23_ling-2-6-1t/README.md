# Ling 2.6 (1T)

**InclusionAI** · Released 2026-04-23 · #66 of 152 (oldest → newest)

> Ling 2.5 successor that keeps the Lightning Attention and MLA hybrid stack while adding an MTP layer for multi-token prediction.

[![Ling 2.6 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-6-1t.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-6-1t.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 63B active (6.3% active) |
| Context (tokens) | 262,144 |
| License | MIT License |
| Model release date | 2026-04-23 |
| Decoder type | Sparse hybrid |
| Attention | Lightning Attention plus MLA |
| Layer mix | 10 MLA + 70 Lightning Attention + 1 MTP layer |
| KV cache / token (bf16) | 11.25 KiB · Very low |
| Key detail | Keeps the 7:1 linear-attention/MLA ratio and adds one multi-token-prediction layer for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~9.6T additional tokens Architectural migration and continued pretraining from the Ling 2.0 base; the inherited base training is separate from this budget. ([Technical report](https://arxiv.org/html/2606.15079v1)) |
| Post-training methods | SFT, RLVR, Distillation SFT and specialist RL include verifiable reasoning and tool-use rewards. Specialist capabilities are then distilled into a unified Ling 2.6 model. ([Technical report](https://arxiv.org/html/2606.15079v1)) |
| AA Intelligence Index v4.3.2 | Total score 17.0 General N/A Scientific 4.5 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 8,192 |
| $L$ (decoder layers) | 80 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| Dense-FFN layers before MoE | 4 |
| $\lvert V\rvert$ (vocabulary) | 157k |
| Context | 262,144 |
| KV cache per token | 5,760 values over all layers (11.25 KiB in bf16) |

From the architecture diagram:

- Ling 2.5 layout: 7 Lightning Attention-2 layers then 1 MLA layer; QK-Norm; partial RoPE only in MLA layers
- First 4 layers dense FFN, then MoE with 256 routed + 1 shared expert, about 63B active
- Adds 1 extra MTP layer for multi-token prediction

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 157k and $d_{\text{model}} = 8{,}192$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Ling 2.6 (1T) interleaves softmax attention with linear-time mixers: *Lightning Attention plus MLA*.

#### Attention: MLA (multi-head latent attention)

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key).

$$
c^{KV}_t = \bar h_t W^{DKV} \in \mathbb{R}^{d_c},\qquad k^{C}_{t,i} = c^{KV}_t W^{UK}_i,\qquad v_{t,i} = c^{KV}_t W^{UV}_i
$$

$$
c^{Q}_t = \bar h_t W^{DQ},\qquad q_{t,i} = \big[\,c^{Q}_t W^{UQ}_i\;;\;\mathrm{RoPE}(c^{Q}_t W^{QR}_i)\,\big],\qquad k_{t,i} = \big[\,k^{C}_{t,i}\;;\;\mathrm{RoPE}(\bar h_t W^{KR})\,\big]
$$

$$
o_{t,i} = \sum_{s \le t} \mathrm{softmax}_s\!\Big(\frac{q_{t,i}^{\top} k_{s,i}}{\sqrt{d_h + d_R}}\Big) v_{s,i},\qquad \text{KV cache per token per layer} = d_c + d_R
$$

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

#### Token mixer: Lightning Attention (linear attention)

Softmax is removed, so attention becomes a running sum of outer products with decay $\lambda$. Lightning Attention computes it block-wise (intra-block masked, inter-block recurrent):

$$
S_t = \lambda\, S_{t-1} + k_t^{\top} v_t,\qquad o_t = q_t\, S_t
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. The first 4 layers keep a dense FFN.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Layer mix: **10 MLA + 70 Lightning Attention + 1 MTP layer**. With a 7:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 8 = 0$, and the linear-time mixer otherwise.

$$
h^{(80)} = \big(\mathrm{Block}_{80} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 5,760 cached values over all layers, 11.25 KiB in bf16.

For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/inclusionAI/Ling-2.6-1T/blob/main/config.json)
- [Technical report](https://huggingface.co/inclusionAI/Ling-2.6-1T)
- [Model license](https://huggingface.co/inclusionAI/Ling-2.6-1T/blob/main/README.md)
- [Estimate memory for Ling 2.6 1T](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ling-2-6-1t)

---
Source: [Ling 2.6 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ling-2-6-1t/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
