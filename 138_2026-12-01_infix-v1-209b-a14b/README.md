# InfiX-V1 (209B-A14B)

**InfiX** · Released 2026-12-01 · #138 of 152 (oldest → newest)

> InfiX-V1 has 42 decoder blocks. The first uses a dense feed-forward network. In each of the remaining 41, a token passes through one shared expert and 13 of 288 routed experts.

[![InfiX-V1 (209B-A14B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/infix-v1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/infix-v1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 209B total, 14B active (6.7% active) |
| Context (tokens) | 262,144 in the released config (up to 1M reported) |
| Vocabulary | 129,280 |
| License | MIT |
| Model release date | 2026-12-01 |
| Decoder type | Sparse MoE |
| Attention | Grouped-query attention with Q/K RMSNorm, partial RoPE, and a learned attention sink per query head |
| Layer mix | 30 sliding-window GQA + 12 full GQA |
| KV cache / token (bf16) | 174 KiB · High |
| Key detail | The sliding-window layers use eight KV heads with 192-dimensional keys. The full-attention layers use four KV heads with 128-dimensional keys. Both use 128-dimensional values. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 13.36T tokens The team expanded the model four times during pretraining on 8K-token sequences, then extended the context length in three stages. ([InfiX-V1 technical report, section 5](https://arxiv.org/html/2611.41324#S5)) |
| Post-training methods | None (base model) The released checkpoint is the pretrained base model. The report also evaluates a separately post-trained model called InfiX-V1-preview. ([InfiX-V1 base model card](https://huggingface.co/InfiX-ai/InfiX-V1-base)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 42 |
| $w$ (sliding window) | 512 tokens |
| $d_{ff}$ (dense FFN width) | 15,488 |
| Experts per MoE layer | 13 of 288 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 1,408 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 129,280 |
| Context | 8k pretraining, 256k trained, 1M supported |
| Embedding / output | untied |
| KV cache per token | 89,088 values over all layers (174 KiB in bf16) |

From the architecture diagram:

- Attention order: full, 10 x (3 local + 1 full), full; 30 sliding-window layers (window 512, 80 query heads, 8 KV heads, 192-dim Q/K, 128-dim V) and 12 full layers (64 query heads, 4 KV heads, 128-dim Q/K/V)
- Q/K RMSNorm, partial RoPE on 64 dims, a learned sink per query head
- Block 1 dense SwiGLU (15,488); blocks 2-42 MoE: sigmoid routing picks 13 of 288 experts (width 1,408) plus 1 always-on shared expert
- Untied output layer; DFlash2 drafter (5 layers, 7 tokens per pass)

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 129,280 and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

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

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 512
$$

#### Attention sinks

A learned per-head logit $s_i$ joins the softmax denominator, so a head can put weight on "nothing":

$$
A_{i,ts} = \frac{e^{S_{i,ts}}}{e^{s_i} + \sum_{s'} e^{S_{i,ts'}}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 4{,}096$, $d_{ff} = 15{,}488$. It is used in the first 1 layer, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $288$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $13$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 1{,}408$.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{288},\, 13),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Layer mix: **30 sliding-window GQA + 12 full GQA**.

$$
h^{(42)} = \big(\mathrm{Block}_{42} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 89,088 cached values over all layers, 174 KiB in bf16.

Each token adds 150 KiB across the 30 local layers and 24 KiB across the 12 full-attention layers in BF16. Once the 512-token windows fill, only the full-attention cache grows.

### 7. Unembedding and next-token probability

The output matrix $W_U$ is a separate (untied) parameter. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2611.41324)
- [Model license](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/main/LICENSE)
- [Estimate memory for InfiX-V1 209B-A14B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=infix-v1-209b-a14b)

---
Source: [InfiX-V1 (209B-A14B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/infix-v1-209b-a14b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
