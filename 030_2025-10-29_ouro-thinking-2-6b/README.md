# Ouro-Thinking (2.6B)

**ByteDance** · Released 2025-10-29 · #30 of 152 (oldest → newest)

> ByteDance's dense LoopLM reuses one 48-layer MHA stack across four recurrent passes and trains an exit gate over the intermediate representations.

[![Ouro-Thinking (2.6B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ouro-2-6b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ouro-2-6b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.6B parameters |
| Context (tokens) | 65,536 |
| Vocabulary | 49,152 (~49k) |
| License | Apache License 2.0 |
| Model release date | 2025-10-29 |
| Decoder type | Dense |
| Attention | MHA with RoPE |
| Layer mix | 48 shared MHA layers × 4 passes |
| KV cache / token (bf16) | 1.5 MiB · Very high |
| Key detail | Reuses the same 48-layer MHA stack across four passes, yielding 192 block applications, with sandwich RMSNorm and a learned exit gate. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ≈7.7T tokens The report's rounded total covers initial pretraining, continued training, context extension, and mid-training before reasoning SFT. ([Ouro technical report](https://arxiv.org/html/2510.25741v1)) |
| Post-training methods | SFT Reasoning SFT on approximately 8.3M examples produces the Thinking release. Separate exploratory RLVR runs did not outperform the final SFT checkpoint. ([Ouro technical report](https://arxiv.org/html/2510.25741v1)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 48 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 16 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 5,632 |
| $\lvert V\rvert$ (vocabulary) | 49k |
| Context | 32k SFT, 64k in config |
| KV cache per token | 786,432 values over all layers (1.50 MiB in bf16) |

From the architecture diagram:

- 48 distinct layers run 4 times with the same weights (1 regular + 3 recurrent passes), 192 layer applications
- A learned exit gate picks which pass produces the output; training used 1-4 passes
- Sandwich norm: Pre- and Post-RMSNorm around attention and FFN

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 49k and $d_{\text{model}} = 2{,}048$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: MHA (multi-head attention)

Every query head $i$ has its own key and value head ($n_{kv} = n_h$). Here $n_h = n_{kv} = 16$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}048$, $d_{ff} = 5{,}632$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{FFN}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### Looped (recurrent-depth) stack

The same block weights $\theta$ are applied for $R = 4$ passes. Some models re-inject the input-stack output $e$ before each pass:

$$
h^{[r]} = f_\theta\big(h^{[r-1]} (+\, e)\big),\quad r = 1..R,\qquad \text{block applications} = L_{\text{loop}} \times R
$$

### 6. Layer stack

Layer mix: **48 shared MHA layers × 4 passes**.

KV cache per token (from the gallery's memory calculator): 786,432 cached values over all layers, 1.50 MiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [MHA](https://sebastianraschka.com/llm-architecture-gallery/mha/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2510.25741)
- [Model license](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking/blob/main/README.md#license)
- [Estimate memory for Ouro-Thinking 2.6B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ouro-thinking-2-6b)

---
Source: [Ouro-Thinking (2.6B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ouro-thinking-2-6b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
