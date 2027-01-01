# OLMo 3 (7B)

**Ai2** · Released 2025-11-20 · #33 of 152 (oldest → newest)

> New transparent Allen AI model that keeps OLMo's post-norm flavor while modernizing context handling.

[![OLMo 3 (7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-3-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-3-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 7B parameters |
| Context (tokens) | 65,536 |
| License | Apache License 2.0 |
| Model release date | 2025-11-20 |
| Decoder type | Dense |
| Attention | MHA with QK-Norm and 3:1 sliding-window/global attention |
| Layer mix | 24 sliding-window + 8 global |
| KV cache / token (bf16) | 512 KiB · Very high |
| Key detail | Retains post-norm, keeps MHA, and applies YaRN only on global layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6.08T tokens 5.93T initial pretraining, 100B mid-training, and 50B context-extension tokens. The 7B model uses no branch merging. ([OLMo 3 7B base model card](https://huggingface.co/allenai/Olmo-3-1025-7B)) |
| Post-training methods | SFT, DPO, RLVR The released Think and Instruct counterparts use SFT, DPO, and RLVR. The Base checkpoint itself has no post-training. ([OLMo 3 7B base model card](https://huggingface.co/allenai/Olmo-3-1025-7B)) |
| AA Intelligence Index v4.3.2 | Total score 5.2 General N/A Scientific 2.9 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 32 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 32 |
| $w$ (sliding window) | 4,096 tokens |
| $d_{ff}$ (dense FFN width) | 11,008 |
| $\lvert V\rvert$ (vocabulary) | 100k |
| Context | 64k (YaRN), 8k RoPE base |
| KV cache per token | 262,144 values over all layers (512 KiB in bf16) |

From the architecture diagram:

- Post-norm placement as in OLMo 2
- 3:1 local:global pattern with a 4,096-token sliding window, regular multi-head attention
- QK-Norm, RoPE with YaRN

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 100k and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: MHA (multi-head attention)

Every query head $i$ has its own key and value head ($n_{kv} = n_h$). Here $n_h = n_{kv} = 32$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{i} = \bar h\, W^K_{i},\quad V_{i} = \bar h\, W^V_{i},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{i}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{i},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

In a 3:1 pattern, 3 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 4{,}096
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 4{,}096$, $d_{ff} = 11{,}008$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. OLMo places RMSNorm on the sublayer output, inside the residual branch (post-norm). It does not normalize the input:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{RMSNorm}\big(\mathrm{Mix}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{RMSNorm}\big(\mathrm{FFN}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **24 sliding-window + 8 global**. With a 3:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 4 = 0$, and the cheaper mixer otherwise.

$$
h^{(32)} = \big(\mathrm{Block}_{32} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 262,144 cached values over all layers, 512 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [MHA](https://sebastianraschka.com/llm-architecture-gallery/mha/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A715-olmo-3-thinking)
- [Model configuration](https://huggingface.co/allenai/Olmo-3-1025-7B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2512.13961)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/13_olmo3)
- [Model license](https://huggingface.co/allenai/Olmo-3-1025-7B/blob/main/README.md)
- [Estimate memory for OLMo 3 7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olmo-3-7b)

---
Source: [OLMo 3 (7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmo-3-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
