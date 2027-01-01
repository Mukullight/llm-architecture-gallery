# Soofi S (30B-A3B)

**SOOFI Consortium** · Released 2026-07-10 · #86 of 152 (oldest → newest)

> German-English base model that retrains the Nemotron 3 Nano architecture on 26.68T tokens with a fully documented data mixture.

[![Soofi S (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/soofi.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/soofi.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 31.6B total, 3.2B active (10.1% active) |
| Context (tokens) | 1,048,576 |
| License | Custom license (preview) |
| Model release date | 2026-07-10 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with 6 GQA layers and no positional embeddings (NoPE) |
| Layer mix | 6 GQA + 23 Mamba-2 + 23 MoE |
| KV cache / token (bf16) | 6 KiB · Very low |
| Key detail | Reuses the Nemotron 3 Nano architecture without modification, isolating the effect of a German-English data and training recipe. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~26.68T tokens Consumed tokens across pretraining, annealing, and context extension; the report rounds this to ~27T. ([Technical report](https://arxiv.org/html/2607.09424v1)) |
| Post-training methods | None (base model) This entry is Soofi-S-Base. Instruction and reasoning post-training are described as future work. ([Technical report](https://arxiv.org/html/2607.09424v1)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $L$ (decoder layers) | 52 |
| $n_{kv}$ (KV heads) | 2 |
| Experts per MoE layer | 6 of 128 routed + 1 shared |
| Context | 1M |
| KV cache per token | 3,072 values over all layers (6 KiB in bf16) |

From the architecture diagram:

- Nemotron 3 Nano layout: 52 layers in 5 macro blocks of (Mamba-2, MoE, Mamba-2, MoE, Mamba-2, Attention, MoE), then 3 x (Mamba-2, MoE), 1 x (Mamba-2, Attention, MoE), 4 x (Mamba-2, MoE)
- GQA with 2 KV heads and NoPE
- 1 shared + 6 of 128 routed experts active per token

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

Soofi S (30B-A3B) interleaves softmax attention with linear-time mixers: *Mostly Mamba-2 with 6 GQA layers and no positional embeddings (NoPE)*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $n_h$ query heads map onto $2$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Token mixer: Mamba-2 (selective SSM)

Mamba-2 is a selective state-space layer. A data-dependent scalar decay $a_t$ updates a matrix state. It runs as a scan in $O(T)$ time with a constant-size cache:

$$
a_t = \exp(-\Delta_t\, e^{A}),\qquad H_t = a_t\, H_{t-1} + \Delta_t\, x_t B_t^{\top},\qquad y_t = H_t\, C_t + D \odot x_t
$$

$$
\mathrm{out}_t = \big(y_t \odot \mathrm{SiLU}(z_t)\big)\, W^{\text{out}},\qquad (x_t, z_t, B_t, C_t, \Delta_t) = \text{projections of } \mathrm{Conv1D}(\bar h)_t
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $128$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $6$. A shared expert always runs.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

In this stack the token mixers and the FFN/MoE layers are separate layers, not paired inside one block. Each layer $F$ (attention, Mamba or FFN/MoE) has its own pre-norm residual update:

$$
h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{Attn},\, \mathrm{Mamba},\, \mathrm{FFN/MoE}\}
$$

### 6. Layer stack

Layer mix: **6 GQA + 23 Mamba-2 + 23 MoE**.

$$
h^{(52)} = \big(\mathrm{Block}_{52} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 3,072 cached values over all layers, 6 KiB in bf16.

Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Soofi-Project/Soofi-S-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2607.09424)
- [Model license](https://huggingface.co/Soofi-Project/Soofi-S-Base#license-terms-of-use)
- [Estimate memory for Soofi S 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=soofi-s-30b-a3b)

---
Source: [Soofi S (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/soofi-s-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
