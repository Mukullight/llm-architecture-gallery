# GPT-OSS (20B)

**OpenAI** · Released 2025-08-04 · #25 of 152 (oldest → newest)

> OpenAI's smaller open-weight MoE model favors width and alternating local/global attention.

[![GPT-OSS (20B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-oss-20b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-oss-20b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 21B total, 3.6B active (17.1% active) |
| Context (tokens) | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2025-08-04 |
| Decoder type | Sparse MoE |
| Attention | GQA with alternating sliding-window and global layers |
| Layer mix | 12 sliding-window + 12 global |
| KV cache / token (bf16) | 48 KiB · Low |
| Key detail | Wider and shallower than Qwen3, with attention bias and sink mechanisms. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Trillions of tokens; exact count undisclosed Text-only pretraining; no per-model token total is published. ([gpt-oss model card](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)) |
| Post-training methods | SFT, RL SFT followed by high-compute reasoning and tool-use RL, with deliberative alignment and instruction-hierarchy training. ([gpt-oss release](https://openai.com/index/introducing-gpt-oss/)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.4 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 9.0 General 12.8 Scientific 6.2 Coding 19.4 Agents 0.0 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,880 |
| $L$ (decoder layers) | 24 |
| $n_h$ (query heads) | 64 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 64 |
| $w$ (sliding window) | 128 tokens |
| Experts per MoE layer | 4 of 32 routed |
| $d_{ff}^{(e)}$ (expert width) | 2,880 |
| $\lvert V\rvert$ (vocabulary) | 200k |
| Context | 128k (YaRN), 4k RoPE base |
| KV cache per token | 24,576 values over all layers (48 KiB in bf16) |

From the architecture diagram:

- Alternating sliding-window (128 tokens) and global GQA layers
- Attention biases and learned attention sinks
- 4 of 32 experts active per token, about 3.6B of 20B parameters

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 200k and $d_{\text{model}} = 2{,}880$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $64$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 64$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 128
$$

#### Attention sinks

A learned per-head logit $s_i$ joins the softmax denominator, so a head can put weight on "nothing":

$$
A_{i,ts} = \frac{e^{S_{i,ts}}}{e^{s_i} + \sum_{s'} e^{S_{i,ts'}}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $32$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $4$. Each routed expert has width $d_{ff}^{(e)} = 2{,}880$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{32},\, 4),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **12 sliding-window + 12 global**.

$$
h^{(24)} = \big(\mathrm{Block}_{24} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 24,576 cached values over all layers, 48 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A79-gpt-oss)
- [Model configuration](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json)
- [Technical report](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)
- [Model license](https://huggingface.co/openai/gpt-oss-20b/blob/main/LICENSE)
- [Estimate memory for GPT-OSS 20B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gpt-oss-20b)

---
Source: [GPT-OSS (20B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-oss-20b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
