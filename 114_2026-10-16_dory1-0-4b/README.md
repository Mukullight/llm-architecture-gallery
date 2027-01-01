# Dory1.0 (4B)

**NVIDIA** · Released 2026-10-16 · #114 of 152 (oldest → newest)

> NVIDIA's dense looped transformer applies a shared 20-block core twice between 8-block input and output stacks, using normalized GPT (nGPT) residual updates.

[![Dory1.0 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-1-0-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-1-0-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 131,072 (~131k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-10-16 |
| Decoder type | Dense |
| Attention | Gated GQA; 3:1 sliding-window/full, RoPE |
| Layer mix | 8 input + 20 shared × 2 passes + 8 output (56 applications) |
| KV cache / token (bf16) | 224 KiB · High |
| Key detail | Reinjects the input-stack output before each recurrent pass. The 36 distinct blocks give 56 block applications by default, with L2-normalized residual updates and a 1,024-token attention window. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6T tokens + 300B context-extension tokens The model card reports pretraining and context extension separately. ([Dory 1.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)) |
| Post-training methods | SFT, RL, Distillation SFT uses teacher-generated data, followed by multi-environment GRPO for reasoning, coding, tool use, and instruction following. ([Dory 1.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,560 |
| $L$ (decoder layers) | 36 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 4 |
| $d_h$ (head width) | 256 |
| $w$ (sliding window) | 1,024 tokens |
| $d_{ff}$ (dense FFN width) | 7,168 |
| $\lvert V\rvert$ (vocabulary) | 131k |
| Context | 262,144 |
| KV cache per token | 114,688 values over all layers (224 KiB in bf16) |

From the architecture diagram:

- Looped stack: 8 input blocks, then the same 20 middle blocks applied twice, then 8 output blocks; 36 distinct blocks, 56 block applications
- Input reinjection: before each pass the state is reset to L2norm(state + input-stack output)
- nGPT-style normalized residuals replace the usual add-and-norm: the hidden state stays on the unit sphere; FFN uses scaled linears and an L2 norm
- Gated GQA: 16 Q heads, 4 KV heads, head dim 256, QK-Norm, RoPE; 3:1 sliding-window:full attention with window 1,024

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 131k and $d_{\text{model}} = 2{,}560$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $4$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 256$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

Local and global layers alternate 3:1: 3 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 1{,}024
$$

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}560$, $d_{ff} = 7{,}168$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. nGPT-style normalized residuals: the hidden state stays on the unit sphere. Each sublayer moves the state toward its normalized output by a learned per-channel step $\alpha$, then renormalizes with the L2 norm:

$$
u^{(\ell)} = \mathrm{L2}\Big(h^{(\ell-1)} + \alpha_A \odot \big(\mathrm{L2}(\mathrm{Mix}(h^{(\ell-1)})) - h^{(\ell-1)}\big)\Big),\qquad h^{(\ell)} = \mathrm{L2}\Big(u^{(\ell)} + \alpha_F \odot \big(\mathrm{L2}(\mathrm{FFN}(u^{(\ell)})) - u^{(\ell)}\big)\Big)
$$

### Looped (recurrent-depth) stack

The same block weights $\theta$ are applied for $R = 2$ passes. Some models re-inject the input-stack output $e$ before each pass:

$$
h^{[r]} = f_\theta\big(h^{[r-1]} (+\, e)\big),\quad r = 1..R,\qquad \text{block applications} = L_{\text{loop}} \times R
$$

### 6. Layer stack

Layer mix: **8 input + 20 shared × 2 passes + 8 output (56 applications)**. With a 3:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 4 = 0$, and the sliding-window attention otherwise.

KV cache per token (from the gallery's memory calculator): 114,688 cached values over all layers, 224 KiB in bf16.

Uses the default two recurrent passes with separate caches per pass. Optional last-loop cache sharing reduces the full-retention estimate to 144 KiB per token.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/blob/main/config.json)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Dory1.0 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=dory1-0-4b)

---
Source: [Dory1.0 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dory1-0-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
