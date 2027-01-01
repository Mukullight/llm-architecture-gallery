# Sage-NCP-Preview (9B)

**Shanghai AI Laboratory** · Released 2026-12-22 · #149 of 152 (oldest → newest)

> InternLM's Sage-NCP-Preview-9B is a text-only LLM. In addition to the next token, it predicts a vector representing the next four tokens. The authors call this second task Next Concept Prediction (NCP).

[![Sage-NCP-Preview (9B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sage-ncp-preview-9b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sage-ncp-preview-9b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8.9B total |
| Context (tokens) | 262,144 (Instruct, Agent, and Blender), 8,192 (Base) |
| Vocabulary | 248,320 |
| License | Apache License 2.0 |
| Model release date | 2026-12-22 |
| Decoder type | Dense hybrid |
| Attention | Three Gated DeltaNet layers followed by one multi-head latent attention (MLA) layer |
| Layer mix | 24 Gated DeltaNet + 8 MLA across an 8-layer token encoder, a 16-layer concept predictor, and an 8-layer token decoder |
| KV cache / token (bf16) | 5.625 KiB (compact MLA cache, averaged over four tokens) · Very low |
| Key detail | The encoder averages the hidden states of tokens 1–4 into one vector. The predictor uses it to estimate the vector for tokens 5–8. This prediction guides the decoder as it generates tokens 5–8 one at a time. |
| Implementation note | The predictor processes only 1,024 positions for a 4,096-token input. The encoder and decoder still process all 4,096 positions. The diagram omits the learned residual connections within and across the three stages. ([Sage-NCP model implementation](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base/blob/main/modeling_sage_ncp.py#L1696)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 20T tokens InternLM pretrained Sage on English and Chinese text, code, scientific documents, and patents. After pretraining, the team increased the share of code, math, and science questions and averaged three mid-training checkpoints to obtain Base. ([Sage Base model overview](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base#model-overview), [Training and checkpoints](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base#training-and-checkpoints)) |
| Post-training methods | SFT For Instruct, the team merged four supervised fine-tuning checkpoints trained from Base-Agentic. Two runs focused on math and instruction following, and two covered general tasks. ([Sage Instruct model card](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct#model-overview)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 32 |
| $n_h$ (query heads) | 24 |
| MLA query rank $d_c'$ | 1,536 |
| MLA KV rank $d_c$ | 512 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| $\lvert V\rvert$ (vocabulary) | 248,320 |
| Context | 8,192 (Base), 262,144 (Instruct) |
| KV cache per token | 2,880 values over all layers (5.625 KiB in bf16) |

From the architecture diagram:

- Three stages, all in a 3:1 pattern of Gated DeltaNet + SwiGLU and MLA + SwiGLU: token encoder (8 layers: 6 GDN + 2 MLA), concept predictor (16 layers: 12 GDN + 4 MLA), token decoder (8 layers: 6 GDN + 2 MLA)
- Next Concept Prediction: encoder states are mean-pooled over groups of 4 tokens (1,024 concepts for 4,096 tokens); the predictor output is quantized with 32 codebooks into one concept vector, shifted and repeated 4 times, and added back to the token states; the decoder then generates the next 4 tokens one at a time
- Gated DeltaNet: 16 Q/K heads and 32 V heads of size 128; MLA: 24 heads, query rank 1,536, KV rank 512; dense SwiGLU width 12,288

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 248,320 and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Sage-NCP-Preview (9B) interleaves softmax attention with linear-time mixers: *Three Gated DeltaNet layers followed by one multi-head latent attention (MLA) layer*.

#### Attention: MLA (multi-head latent attention)

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key). In this model: $n_h = 24$ heads, KV latent $d_c = 512$, query latent $d_c' = 1{,}536$.

$$
c^{KV}_t = \bar h_t W^{DKV} \in \mathbb{R}^{d_c},\qquad k^{C}_{t,i} = c^{KV}_t W^{UK}_i,\qquad v_{t,i} = c^{KV}_t W^{UV}_i
$$

$$
c^{Q}_t = \bar h_t W^{DQ},\qquad q_{t,i} = \big[\,c^{Q}_t W^{UQ}_i\;;\;\mathrm{RoPE}(c^{Q}_t W^{QR}_i)\,\big],\qquad k_{t,i} = \big[\,k^{C}_{t,i}\;;\;\mathrm{RoPE}(\bar h_t W^{KR})\,\big]
$$

$$
o_{t,i} = \sum_{s \le t} \mathrm{softmax}_s\!\Big(\frac{q_{t,i}^{\top} k_{s,i}}{\sqrt{d_h + d_R}}\Big) v_{s,i},\qquad \text{KV cache per token per layer} = d_c + d_R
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

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 4{,}096$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### Next concept prediction

An encoder produces token states $h^{\text{enc}}_t$. Groups of 4 are mean-pooled into concepts; a predictor stack forecasts the next concept, which is quantized with 32 codebooks, repeated over the 4 positions it covers and added back before the token decoder:

$$
c_j = \tfrac14 \sum_{t=4j}^{4j+3} h^{\text{enc}}_t,\qquad \hat c_{j+1} = \mathrm{Quant}_{32}\big(\mathrm{Pred}(c_{\le j})\big),\qquad h^{\text{dec}}_t = h^{\text{enc}}_t + \hat c_{\lfloor t/4 \rfloor}
$$

### 6. Layer stack

Layer mix: **24 Gated DeltaNet + 8 MLA across an 8-layer token encoder, a 16-layer concept predictor, and an 8-layer token decoder**. With a 3:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 4 = 0$, and the linear-time mixer otherwise.

KV cache per token (from the gallery's memory calculator): 2,880 cached values over all layers, 5.625 KiB in bf16.

Four MLA layers cache one 512-element latent vector and one 64-element rotary key per token. The other four do this once per four tokens. The estimate excludes normalization scales and fixed recurrent state. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base/blob/main/config.json)
- [Model license](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base/blob/main/LICENSE)
- [Estimate memory for Sage-NCP-Preview 9B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=sage-ncp-preview-9b)

---
Source: [Sage-NCP-Preview (9B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/sage-ncp-preview-9b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
