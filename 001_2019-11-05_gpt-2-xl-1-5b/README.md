# GPT-2 XL (1.5B)

**OpenAI** · Released 2019-11-05 · #1 of 152 (oldest → newest)

> Late-2019 dense baseline included here as a reference point for how much decoder stacks have changed since GPT-2.

[![GPT-2 XL (1.5B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-2-xl.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-2-xl.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.5B parameters |
| Context (tokens) | 1,024 |
| License | OpenAI "Modified MIT" license |
| Model release date | 2019-11-05 |
| Decoder type | Dense |
| Attention | MHA with learned absolute positional embeddings |
| Layer mix | 48 MHA |
| KV cache / token (bf16) | 300 KiB · High |
| Key detail | Classic GPT-2 recipe with dropout, GELU, LayerNorm, and full multi-head attention. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 40 GB of text; over 8M documents WebText corpus size after filtering and deduplication. The report does not provide a total training-token count. ([GPT-2 report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)) |
| Post-training methods | None (base model) Original pretrained language model; no instruction or preference post-training in this release. ([GPT-2 report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 1,600 |
| $L$ (decoder layers) | 48 |
| $n_h$ (query heads) | 25 |
| $d_{ff}$ (dense FFN width) | 6,400 |
| $\lvert V\rvert$ (vocabulary) | 50k |
| Context | 1,024 |
| Embedding / output | tied |
| KV cache per token | 153,600 values over all layers (300 KiB in bf16) |

From the architecture diagram:

- Dropout after the embeddings and after each sublayer
- Pre-LN: LayerNorm 1 before attention, LayerNorm 2 before the FFN, final LayerNorm before the tied output layer

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. A second learned table adds absolute position, followed by dropout: Here $|V| \approx$ 50k and $d_{\text{model}} = 1{,}600$.

$$
h^{(0)}_t = \mathrm{Dropout}\big(W_E[x_t] + W_P[t]\big), \qquad W_P \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}
$$

### 2. Normalization: LayerNorm

LayerNorm centres and rescales each token vector, with a learned gain $\gamma$ and bias $\beta$:

$$
\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \quad \mu = \tfrac{1}{d}\textstyle\sum_i x_i,\; \sigma^2 = \tfrac{1}{d}\textstyle\sum_i (x_i-\mu)^2
$$

### 3. Attention: MHA (multi-head attention)

Every query head $i$ has its own key and value head ($n_{kv} = n_h$). Here $n_h = n_{kv} = 25$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask. GPT-2 uses one fused $W_{c\_attn} \in \mathbb{R}^{d\times 3d}$ with biases for Q, K and V.

$$
Q_i = \bar h\, W^Q_i,\quad K_{i} = \bar h\, W^K_{i},\quad V_{i} = \bar h\, W^V_{i},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{i}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{i},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

### 4. Feed-forward: GELU MLP

A position-wise two-layer MLP with $d_{ff} = 4\,d_{\text{model}}$:

$$
\mathrm{FFN}(x) = \mathrm{GELU}(x W_1 + b_1)\, W_2 + b_2,\qquad \mathrm{GELU}(z) = z\,\Phi(z) \approx \tfrac{z}{2}\Big(1+\tanh\big[\sqrt{2/\pi}\,(z + 0.044715 z^3)\big]\Big)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{LN}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{LN}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **48 MHA**.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 153,600 cached values over all layers, 300 KiB in bf16.

Every layer caches one key and one value vector per KV head:

$$
2 \cdot L \cdot n_{kv} \cdot d_h = 2 \cdot 48 \cdot 25 \cdot 64 = 153{,}600
$$

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{LN}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[MHA](https://sebastianraschka.com/llm-architecture-gallery/mha/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the#%C2%A72-coming-from-gpt-2)
- [Model configuration](https://huggingface.co/openai-community/gpt2-xl/blob/main/config.json)
- [Technical report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Model license](https://github.com/openai/gpt-2)
- [Estimate memory for GPT-2 XL 1.5B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gpt-2-xl-1-5b)

---
Source: [GPT-2 XL (1.5B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-2-xl-1-5b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
