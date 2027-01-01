# Nanbeige 4.1 (3B)

**BOSS Zhipin** · Released 2026-02-10 · #44 of 152 (oldest → newest)

> Small on-device oriented model that stays close to Llama 3.2 while nudging the scaling choices.

[![Nanbeige 4.1 (3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-1-3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-1-3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3B parameters |
| Context (tokens) | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-02-10 |
| Decoder type | Dense |
| Attention | GQA |
| Layer mix | 32 GQA |
| KV cache / token (bf16) | 64 KiB · Low |
| Key detail | Llama-like stack without tying input embeddings to the output layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 23T tokens (inherited base) Uses Nanbeige4-3B-Base, whose four pretraining phases total 23T tokens. The 4.1 release adds post-training. ([Nanbeige 4 base model card](https://huggingface.co/Nanbeige/Nanbeige4-3B-Base), [Nanbeige 4.1 technical report](https://arxiv.org/html/2602.13367v1)) |
| Post-training methods | SFT, RLHF, RLVR SFT, human-preference reward-model RL, pairwise RL, and reasoning/code RL with executable correctness checks. ([Nanbeige 4.1 technical report](https://arxiv.org/html/2602.13367v1)) |
| AA Intelligence Index v4.3.2 | Total score 8.4 General N/A Scientific 5.4 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,560 |
| $L$ (decoder layers) | 32 |
| $n_h$ (query heads) | 20 |
| $n_{kv}$ (KV heads) | 4 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 10,496 |
| $\lvert V\rvert$ (vocabulary) | 166k |
| Context | 262,144 |
| KV cache per token | 32,768 values over all layers (64 KiB in bf16) |

From the architecture diagram:

- 20 query heads share 4 KV heads (group size 5), head dim 128

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 166k and $d_{\text{model}} = 2{,}560$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $20$ query heads map onto $4$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}560$, $d_{ff} = 10{,}496$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **32 GQA**.

$$
h^{(32)} = \big(\mathrm{Block}_{32} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 32,768 cached values over all layers, 64 KiB in bf16.

Every layer caches one key and one value vector per KV head:

$$
2 \cdot L \cdot n_{kv} \cdot d_h = 2 \cdot 32 \cdot 4 \cdot 128 = 32{,}768
$$

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A77-nanbeige-41-3b-a-strong-llama-3-successor)
- [Model configuration](https://huggingface.co/Nanbeige/Nanbeige4.1-3B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.13367)
- [Model license](https://huggingface.co/Nanbeige/Nanbeige4.1-3B/blob/main/README.md)
- [Estimate memory for Nanbeige 4.1 3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nanbeige-4-1-3b)

---
Source: [Nanbeige 4.1 (3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-1-3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
