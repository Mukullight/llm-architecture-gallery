# Dory2.0 (4B)

**NVIDIA** · Released 2026-12-22 · #148 of 152 (oldest → newest)

> Dory2.0 has 52 layers, and you can run the middle 24 layers one to four times per request. With two passes, for example, a token goes through 14 + 24 + 24 + 14 = 76 layers.

[![Dory2.0 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 131,072 (~131k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-12-22 |
| Decoder type | Dense hybrid |
| Attention | Gated DeltaProduct (3 Householder updates per token) and full GQA (24 query heads, 8 KV heads) |
| Layer mix | 23 Gated DeltaProduct layers + 6 GQA layers + 23 ReLU² feed-forward layers |
| KV cache / token (bf16) | 36 KiB (two passes, separate caches) · Low |
| Key detail | Each pass adds back the output of the 14 input layers. Rank-256 adapters tell the model which pass it’s on and how many passes you requested. |
| Implementation note | With a separate KV cache for each pass, the six attention layers use 24, 36, 48, or 60 KiB per token in bf16 for one, two, three, or four passes. Keeping only the last pass’s keys and values reduces this to 24 KiB in all four cases. ([Dory 2.0 KV cache options](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#reducing-the-kv-cache-memory-overhead)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 7T tokens + 50B context-extension tokens NVIDIA trained Dory2.0 with one pass for the first 3.5T tokens and varied the number of passes for the next 3.5T. NVIDIA then used another 50B tokens to extend the context length from 8K to 256K. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/), [Dory 2.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)) |
| Post-training methods | SFT, RLVR, Distillation After supervised finetuning and 200 steps of GRPO with verifiable rewards, NVIDIA used Dory2.0 as its own teacher. For example, the model running four passes taught the model running three. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 52 |
| $n_h$ (query heads) | 24 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| $\lvert V\rvert$ (vocabulary) | 131k |
| Context | 262,144 |
| KV cache per token | 18,432 values over all layers (36 KiB in bf16) |

From the architecture diagram:

- Looped stack: a 14-layer input block (6 GDP + 2 GQA + 6 FFN), then the same 24 middle layers for 1 to 4 passes, then a 14-layer output block (6 GDP + 1 GQA + 7 FFN); 52 distinct layers, 76 applications at 2 passes
- Each layer is a single sublayer (FFN, Gated DeltaProduct or GQA) with a residual add; middle layers: 10 FFN, 11 GDP, 3 GQA; totals 23 GDP, 6 GQA, 23 FFN
- Before each middle layer, RMSNorm + loop conditioning reads the loop index and pass count through a rank-256 adapter; input reinjection (state + input) before each pass and an adaptive delta update after
- GQA: 24 Q heads, 8 KV heads (group size 3), head dim 128; GDP: 3 Householder updates, 8 key heads of width 64, 96 value heads of width 32; FFN: ReLU² with width 12,288

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 131k and $d_{\text{model}} = 3{,}072$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Dory2.0 (4B) interleaves softmax attention with linear-time mixers: *Gated DeltaProduct (3 Householder updates per token) and full GQA (24 query heads, 8 KV heads)*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $24$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Token mixer: Gated DeltaProduct

DeltaProduct applies $3$ delta-rule (Householder) updates per token instead of one, which gives a more expressive state transition:

$$
S_{t,0} = \alpha_t S_{t-1},\qquad S_{t,j} = S_{t,j-1}\big(I - \beta_{t,j} k_{t,j}k_{t,j}^{\top}\big) + \beta_{t,j} v_{t,j}k_{t,j}^{\top},\quad j = 1..3
$$

$$
S_t = S_{t,3},\qquad o_t = S_t\, q_t
$$

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

### 5. Decoder block and residual stream

Each layer is a single sublayer $F_\ell$ (FFN, Gated DeltaProduct or GQA) with its own normalized residual update:

$$
h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{FFN},\, \mathrm{GDP},\, \mathrm{GQA}\}
$$

### Looped (recurrent-depth) stack

The same middle layers run for $R \in \{1,..,4\}$ passes. Before each pass the state is reset to state + input-stack output $e$. Each middle layer's RMSNorm is conditioned on the loop index $r$ and pass count $R$ through a rank-256 adapter:

$$
h^{[r]} = f_\theta\big(h^{[r-1]} (+\, e)\big),\quad r = 1..R,\qquad \text{block applications} = L_{\text{loop}} \times R
$$

### 6. Layer stack

Layer mix: **23 Gated DeltaProduct layers + 6 GQA layers + 23 ReLU² feed-forward layers**.

KV cache per token (from the gallery's memory calculator): 18,432 cached values over all layers, 36 KiB in bf16.

The estimate uses the two passes shown in the figure. Three of the six attention layers repeat. With last-loop caching, the KV cache stays at 24 KiB per token in bf16 for any number of passes. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2610.12582)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Dory2.0 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=dory2-0-4b)

---
Source: [Dory2.0 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dory2-0-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
