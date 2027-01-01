# Olala v1.0 Mini (7A1B)

**OVHai LLM (OVHcloud)** · Released 2026-11-19 · #131 of 152 (oldest → newest)

> Olala v1.0 Mini 7A1B pairs 29 Mamba-3 layers with 7 differential tensor-product attention layers. Each of its 36 layers uses a latent MoE and GeoNorm residual connections.

[![Olala v1.0 Mini (7A1B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olala-v1-0-mini-7a1b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olala-v1-0-mini-7a1b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 6.8B total, ~1B active (~14.7% active) |
| Context (tokens) | 32,768 |
| Vocabulary | 151,936 |
| License | Apache License 2.0 |
| Model release date | 2026-11-19 |
| Decoder type | Hybrid MoE |
| Attention | Differential tensor-product attention (DiffTPA) with 36 signal heads, 12 noise heads, and a gated output |
| Layer mix | 29 Mamba-3 + 7 DiffTPA |
| KV cache / token (bf16) | 15.3125 KiB (rank-4 factorized cache) · Very low |
| Key detail | The router selects 6 of 256 experts from the full 1,536-dimensional input. Those experts operate on 384 dimensions, while one shared expert processes the full input. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 12.8T tokens Main pretraining used 10.4T tokens of multilingual text, code, mathematics, and translations. Annealing added 2.38T tokens with more mathematics, code, and instruction data. ([Model card and training recipe](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B#training)) |
| Post-training methods | SFT, RL Supervised fine-tuning used 36.9M samples (about 162B tokens). Four RL stages covered instruction following and math, code, assistant behavior, and tool use. ([Model card and training recipe](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B#training)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 1,536 |
| $L$ (decoder layers) | 36 |
| Experts per MoE layer | 6 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 768 |
| $d_{\ell}$ (latent expert width) | 384 |
| $\lvert V\rvert$ (vocabulary) | 151,936 |
| Context | 32k |
| Embedding / output | untied |
| KV cache per token | 7,840 values over all layers (15.3125 KiB in bf16) |

From the architecture diagram:

- Normalized token embeddings; untied input/output weights; no final norm shown
- Post-norm style: each sublayer output is added to the residual, then GeoNorm is applied
- 36 mixers: 29 Mamba-3 layers (MIMO rank 4, state size 128, 64 dims per head, SiLU gate) and 7 DiffTPA layers
- DiffTPA: differential tensor-product attention with 48 query heads (36 signal, 12 noise), rank-4 KV cache, no positional encoding, zero-centered SiLU output gate
- Latent MoE: sigmoid router on full input picks 6 of 256 experts (width 768) in a 384-dim latent (down 1,536 to 384, up back), plus 1 shared expert (1,536); squared ReLU in both paths

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 151,936 and $d_{\text{model}} = 1{,}536$. The embedding then passes through a RMSNorm before the first block:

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

The blocks use GeoNorm, applied after each residual add (see section 5).

### 3. Token mixers

Olala v1.0 Mini (7A1B) interleaves softmax attention with linear-time mixers: *Differential tensor-product attention (DiffTPA) with 36 signal heads, 12 noise heads, and a gated output*.

#### Attention: DiffTPA (differential tensor-product attention)

Queries, keys and values are built as sums of rank-1 tensor products, which keeps the KV cache small. The differential form subtracts a second "noise" attention map from the "signal" map, and a gate scales the output:

$$
Q_t = \tfrac{1}{R}\sum_{r=1}^{R} a^{Q}_r(\bar h_t) \otimes b^{Q}_r(\bar h_t)\quad(\text{same for } K, V)
$$

$$
O = \Big(\mathrm{softmax}\big(\tfrac{Q_1K_1^\top}{\sqrt{d_h}}+M\big) - \lambda\,\mathrm{softmax}\big(\tfrac{Q_2K_2^\top}{\sqrt{d_h}}+M\big)\Big)V,\qquad \mathrm{out} = (O \odot \sigma(\bar h W_g))\,W^O
$$

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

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

#### Token mixer: Mamba-3 (selective SSM)

Mamba-2 is a selective state-space layer. A data-dependent scalar decay $a_t$ updates a matrix state. It runs as a scan in $O(T)$ time with a constant-size cache:

$$
a_t = \exp(-\Delta_t\, e^{A}),\qquad H_t = a_t\, H_{t-1} + \Delta_t\, x_t B_t^{\top},\qquad y_t = H_t\, C_t + D \odot x_t
$$

$$
\mathrm{out}_t = \big(y_t \odot \mathrm{SiLU}(z_t)\big)\, W^{\text{out}},\qquad (x_t, z_t, B_t, C_t, \Delta_t) = \text{projections of } \mathrm{Conv1D}(\bar h)_t
$$

Mamba-3 replaces the Euler step with a trapezoidal discretization and uses complex-valued (rotary) state transitions.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $6$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 768$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 384$ (from $d_{\text{model}} = 1{,}536$). The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Post-norm: each sublayer output is added to the residual stream, and the sum is then normalized with GeoNorm. The sublayers read the stream without a pre-norm:

$$
u^{(\ell)} = \mathrm{GeoNorm}\big(h^{(\ell-1)} + \mathrm{Mix}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = \mathrm{GeoNorm}\big(u^{(\ell)} + \mathrm{MoE}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **29 Mamba-3 + 7 DiffTPA**.

$$
h^{(36)} = \big(\mathrm{Block}_{36} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 7,840 cached values over all layers, 15.3125 KiB in bf16.

The seven attention layers need 15,680 bytes per token if the rank-4 K/V factors are cached. The released Transformers code stores expanded keys and values, which use 42 KiB per token. Both figures exclude fixed-size Mamba-3 state. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The output matrix $W_U$ is a separate (untied) parameter. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/config.json)
- [Technical report](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/Olala-v1.0-mini.pdf)
- [Model license](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/main/LICENSE)
- [Estimate memory for Olala v1.0 Mini 7A1B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olala-v1-0-mini-7a1b)

---
Source: [Olala v1.0 Mini (7A1B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olala-v1-0-mini-7a1b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
