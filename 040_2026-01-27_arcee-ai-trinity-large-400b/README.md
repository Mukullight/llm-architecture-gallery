# Arcee AI Trinity Large (400B)

**Arcee AI** · Released 2026-01-27 · #40 of 152 (oldest → newest)

> Arcee's flagship blends several efficiency tricks into a DeepSeek-like coarse MoE design; the AA score shown here refers to the Trinity Large Thinking checkpoint.

[![Arcee AI Trinity Large (400B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/arcee-ai-trinity-large-400b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/arcee-ai-trinity-large-400b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 400B total, 13B active (3.3% active) |
| Context (tokens) | 512,000 |
| License | Apache License 2.0 |
| Model release date | 2026-01-27 |
| Decoder type | Sparse MoE |
| Attention | GQA with gated attention and 3:1 sliding-window/global attention |
| Layer mix | 45 sliding-window + 15 global |
| KV cache / token (bf16) | 240 KiB · High |
| Key detail | Combines QK-Norm, RoPE+NoPE, sandwich norm, and a coarse-grained MoE. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 17T tokens Full Base checkpoint, including its mid-training anneals; the earlier TrueBase checkpoint used 10T. ([Trinity Large report](https://arxiv.org/html/2602.17004v1), [Trinity Large Thinking model card](https://huggingface.co/arcee-ai/Trinity-Large-Thinking)) |
| Post-training methods | SFT, RL Preview uses SFT; the later Thinking checkpoint adds instruction tuning and agentic RL. ([Trinity Large report](https://arxiv.org/html/2602.17004v1), [Trinity Large Thinking model card](https://huggingface.co/arcee-ai/Trinity-Large-Thinking)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.5 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 10.8 General 16.6 Scientific 8.4 Coding 20.6 Agents 0.2 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 60 |
| $n_h$ (query heads) | 48 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| Experts per MoE layer | 4 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 3,072 |
| Dense-FFN layers before MoE | 6 |
| $\lvert V\rvert$ (vocabulary) | 200k |
| Context | 8k pretraining, 512k reported |
| KV cache per token | 122,880 values over all layers (240 KiB in bf16) |

From the architecture diagram:

- Sandwich norm: Pre- and Post-RMSNorm around attention and MoE
- GQA plus sliding-window attention in a 3:1 ratio; RoPE in local layers, NoPE in global layers; QK-Norm and gated attention
- First 6 blocks use a dense FFN with hidden size 12,288
- 1 shared + 4 of 256 routed experts active per token, about 13B of 400B parameters

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 200k and $d_{\text{model}} = 3{,}072$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $48$ query heads map onto $n_{kv}$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

In a 3:1 pattern, 3 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 12{,}288$. It is used in the first 6 layers, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $4$. A shared expert always runs. The first 6 layers keep a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 3{,}072$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 4),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{MoE}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### 6. Layer stack

Layer mix: **45 sliding-window + 15 global**. With a 3:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 4 = 0$, and the cheaper mixer otherwise.

$$
h^{(60)} = \big(\mathrm{Block}_{60} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 122,880 cached values over all layers, 240 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A720-arcee-ai-trinity-large)
- [Model configuration](https://huggingface.co/arcee-ai/Trinity-Large-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.17004)
- [Model license](https://huggingface.co/arcee-ai/Trinity-Large-Base/blob/main/README.md)
- [Estimate memory for Arcee AI Trinity Large 400B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=arcee-ai-trinity-large-400b)

---
Source: [Arcee AI Trinity Large (400B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/arcee-ai-trinity-large-400b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
