# Olmicro (2.7B)

**Ai2** · Released 2026-11-30 · #135 of 152 (oldest → newest)

> Ai2's Olmicro base model repeats a block of four Gated DeltaNet layers followed by one full-attention layer. Each of its 30 layers has a dense SwiGLU feed-forward network.

[![Olmicro (2.7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmicro-2-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmicro-2-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.69B parameters (2.53B non-embedding) |
| Context (tokens) | 65,536 |
| Vocabulary | 100,352 |
| License | Apache License 2.0 |
| Model release date | 2026-11-30 |
| Decoder type | Dense hybrid |
| Attention | Gated DeltaNet and gated GQA with 16 query heads and 8 KV heads |
| Layer mix | 24 Gated DeltaNet + 6 full GQA |
| KV cache / token (bf16) | 24 KiB · Very low |
| Key detail | Olmicro uses no positional encoding, even during pretraining. In every layer, RMSNorm appears before and after both the token mixer and the feed-forward network. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 5.07T Dolma 3 tokens Ai2 pretrained Olmicro at an 8,192-token context length. Mid-training added 100B tokens, and a final 100B tokens extended the context to 65,536, for 5.27T tokens in total. ([Ai2 model card, training stages](https://huggingface.co/allenai/olmicro-2.7b-base#training)) |
| Post-training methods | None (base model) Ai2 released the base checkpoint from the end of long-context training. ([Ai2 model card, checkpoints](https://huggingface.co/allenai/olmicro-2.7b-base#checkpoints)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 1,536 |
| $L$ (decoder layers) | 30 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| $\lvert V\rvert$ (vocabulary) | 100,352 |
| Context | 65,536 |
| KV cache per token | 12,288 values over all layers (24 KiB in bf16) |

From the architecture diagram:

- 4:1 pattern: layers 1-4 Gated DeltaNet + SwiGLU, layer 5 gated GQA + SwiGLU, 6 repeats (24 recurrent, 6 full attention); no positional encoding anywhere
- Gated GQA: 16 query heads, 8 KV heads, head dim 128, per-head Q/K RMSNorm, sigmoid output gate
- Gated DeltaNet: 16 heads, Q/K dim 128, V dim 256, conv kernel 4 with SiLU, per-head Q/K L2 norm, SiLU output gate
- Embedding RMSNorm; sandwich norm (pre and post RMSNorm) around each sublayer; dense SwiGLU width 12,288

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 100,352 and $d_{\text{model}} = 1{,}536$. The embedding then passes through a RMSNorm before the first block:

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

### 3. Token mixers

Olmicro (2.7B) interleaves softmax attention with linear-time mixers: *Gated DeltaNet and gated GQA with 16 query heads and 8 KV heads*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Token mixer: Gated DeltaNet (linear attention with the delta rule)

A $d_k \times d_v$ state matrix replaces the KV cache. The delta rule overwrites the value stored at key $k_t$, with strength $\beta_t$, and a gate $\alpha_t$ decays old memory:

$$
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^{\top}\big) + \beta_t\, v_t k_t^{\top},\qquad o_t = S_t\, q_t
$$

$$
\alpha_t, \beta_t \in (0,1),\quad \lVert q_t\rVert = \lVert k_t\rVert = 1,\qquad \mathrm{out}_t = \big(\mathrm{RMSNorm}(o_t) \odot \mathrm{SiLU}(g_t)\big)W^O
$$

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 1{,}536$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{FFN}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### 6. Layer stack

Layer mix: **24 Gated DeltaNet + 6 full GQA**. With a 4:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 5 = 0$, and the linear-time mixer otherwise.

$$
h^{(30)} = \big(\mathrm{Block}_{30} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 12,288 cached values over all layers, 24 KiB in bf16.

Only the six full-attention layers grow the KV cache. Each stores a key and a value with 128 elements for each of its eight KV heads. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/allenai/olmicro-2.7b-base/blob/main/config.json)
- [Technical report](https://allenai.org/papers/olmicro)
- [Model license](https://huggingface.co/allenai/olmicro-2.7b-base#license)
- [Estimate memory for Olmicro 2.7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olmicro-2-7b)

---
Source: [Olmicro (2.7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmicro-2-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
