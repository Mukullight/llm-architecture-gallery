# Amazon Ergo (1.1T-A55B)

**Amazon** · Released 2026-12-01 · #136 of 152 (oldest → newest)

> Amazon Ergo pairs three 512-token sliding-window attention layers with one global layer. The first of its 64 decoder blocks uses a dense feed-forward network. Each of the other 63 activates eight routed experts and one shared expert per token.

[![Amazon Ergo (1.1T-A55B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/amazon-ergo-1-1t-a55b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/amazon-ergo-1-1t-a55b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.1T total, 55B active (5.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Amazon Ergo Open-Weights License |
| Model release date | 2026-12-01 |
| Decoder type | Sparse MoE |
| Attention | GQA with 64 query heads, 8 KV heads, and Q/K RMSNorm. Local layers use RoPE and global layers use NoPE. |
| Layer mix | 48 sliding-window GQA + 16 global GQA |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | The sigmoid router reads all 8,192 input dimensions and selects 8 of 256 routed experts. Each expert applies ReLU² and RMSNorm. The model adds the shared expert’s output to the weighted sum of routed outputs. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Amazon reports more than 10T tokens of text training data, including source code, technical documentation, web text, and synthetic text. The pretraining-only token count is undisclosed. ([Amazon public summary of training content, sections 1.3 and 2.5](https://huggingface.co/Amazon-FMR/Ergo/blob/main/Amazon_Ergo_Public_Summary_of_Training_Content.pdf)) |
| Post-training methods | Not disclosed Amazon confirms safety post-training for the released checkpoint. It has not disclosed the training algorithms. ([Amazon Ergo model card, safety and privacy](https://huggingface.co/Amazon-FMR/Ergo#safety-and-privacy), [Amazon Ergo release announcement](https://www.aboutamazon.com/amazon-ergo)) |
| AA Intelligence Index v5.1 | Total score 34.8 Knowledge Work 52.8 Coding 36.8 Science 12.3 General 37.3 |
| AA Intelligence Index v5.0.2 | Total score 38.0 Knowledge Work 51.0 Coding 36.8 Science 26.9 General 37.3 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 8,192 |
| $L$ (decoder layers) | 64 |
| $n_h$ (query heads) | 64 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $w$ (sliding window) | 512 tokens |
| $d_{ff}$ (dense FFN width) | 32,768 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 4,096 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 262,144 |
| Context | 1M |
| KV cache per token | 131,072 values over all layers (256 KiB in bf16) |

From the architecture diagram:

- 3 local layers then 1 global (48 local + 16 global); 512-token sliding window; local RoPE, global NoPE; 64 query heads, 8 KV heads, 128 dims per head; learned Q/K RMSNorm
- Pre- and post-RMSNorm around each sublayer, then a learned gated blend into the residual
- Block 1 dense ReLU² FFN (width 32,768); blocks 2-64 MoE with 8 of 256 routed experts (width 4,096) plus 1 shared (width 8,192); each ReLU² FFN ends with an output RMSNorm; 55B of 1.1T active (5.0%)

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262,144 and $d_{\text{model}} = 8{,}192$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $64$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

Local and global layers alternate 3:1: 3 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 512
$$

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 8{,}192$, $d_{ff} = 32{,}768$. It is used in the first 1 layer, before the MoE layers begin. An output RMSNorm follows $W_2$ in every ReLU² FFN. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $8$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 4{,}096$.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{MoE}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### Gated residual blend

The residual add is a learned gated blend rather than a plain sum. Each sublayer has its own gate vector $g$:

$$
h \leftarrow h + g \odot \mathrm{Norm}\big(F(\mathrm{Norm}(h))\big),\qquad g \text{ learned}
$$

### 6. Layer stack

Layer mix: **48 sliding-window GQA + 16 global GQA**. With a 3:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 4 = 0$, and the sliding-window attention otherwise.

$$
h^{(64)} = \big(\mathrm{Block}_{64} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 131,072 cached values over all layers, 256 KiB in bf16.

Keeping every token in all 64 layers uses 256 KiB per token. Once the 48 local layers fill their 512-token windows, only the 16 global layers grow, by 64 KiB per additional token.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json)
- [Technical report](https://www.aboutamazon.com/amazon-ergo)
- [Model license](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)
- [Estimate memory for Amazon Ergo 1.1T-A55B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=amazon-ergo-1-1t-a55b)

---
Source: [Amazon Ergo (1.1T-A55B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/amazon-ergo-1-1t-a55b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
