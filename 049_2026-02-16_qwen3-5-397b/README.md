# Qwen3.5 (397B)

**Alibaba Cloud** · Released 2026-02-16 · #49 of 152 (oldest → newest)

> Mainline Qwen refresh that brings the Next-style hybrid attention into the flagship series.

[![Qwen3.5 (397B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-5-397b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-5-397b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 397B total, 17B active (4.3% active) |
| Context (tokens) | 262,144 native (1,010,000 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2026-02-16 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 15 gated attention + 45 DeltaNet |
| KV cache / token (bf16) | 30 KiB · Low |
| Key detail | Turns the former Qwen3-Next side branch into the new core design with 512 experts and 17B active parameters. The checkpoint includes one MTP layer for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card describes multimodal pretraining without a token total. ([Model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)) |
| Post-training methods | RL Large-scale RL across agent environments is confirmed; the card does not specify all post-training stages. ([Model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)) |
| AA Intelligence Index v4.3.2 | Total score 21.4 General N/A Scientific 10.3 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 60 |
| Experts per MoE layer | 10 of 512 routed + 1 shared |
| $\lvert V\rvert$ (vocabulary) | 248k |
| Context | 256k native, 1M with YaRN |
| KV cache per token | 15,360 values over all layers (30 KiB in bf16) |

From the architecture diagram:

- 3:1 pattern: 3 Gated DeltaNet layers, then 1 gated GQA layer, each followed by MoE
- Gated GQA has QK-Norm and a sigmoid output gate; Gated DeltaNet has short convs, L2-normalized Q/K and a SiLU output gate
- 512 experts, about 17B active parameters; partial RoPE only in attention layers

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 248k and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Qwen3.5 (397B) interleaves softmax attention with linear-time mixers: *3:1 Gated DeltaNet and gated attention with GQA*.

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

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Token mixer: Gated DeltaNet (linear attention with the delta rule)

A $d_k \times d_v$ state matrix replaces the KV cache. The delta rule overwrites the value stored at key $k_t$, with strength $\beta_t$, and a gate $\alpha_t$ decays old memory:

$$
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^{\top}\big) + \beta_t\, v_t k_t^{\top},\qquad o_t = S_t\, q_t
$$

$$
\alpha_t, \beta_t \in (0,1),\quad \lVert q_t\rVert = \lVert k_t\rVert = 1,\qquad \mathrm{out}_t = \big(\mathrm{RMSNorm}(o_t) \odot \mathrm{SiLU}(g_t)\big)W^O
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

### 6. Layer stack

Layer mix: **15 gated attention + 45 DeltaNet**. With a 3:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 4 = 0$, and the cheaper mixer otherwise.

$$
h^{(60)} = \big(\mathrm{Block}_{60} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 15,360 cached values over all layers, 30 KiB in bf16.

Recurrent layers keep a fixed-size state instead, whatever the context length.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A78-qwen35-and-the-continuation-of-hybrid-attention)
- [Model configuration](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/16_qwen3.5)
- [Model license](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/LICENSE)
- [Estimate memory for Qwen3.5 397B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-5-397b)

---
Source: [Qwen3.5 (397B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-5-397b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
