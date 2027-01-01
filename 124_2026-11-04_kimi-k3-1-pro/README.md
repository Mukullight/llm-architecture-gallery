# Kimi K3.1 Pro (2.8T)

**Moonshot AI** · Released 2026-11-04 · #124 of 152 (oldest → newest)

> Post-trained from Kimi K3, with its 24 Gated MLA layers converted to Gated DeepSeek Sparse Attention. The figure shows the text backbone of this native multimodal model.

[![Kimi K3.1 Pro (2.8T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k3-1-pro.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k3-1-pro.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.8T total, 104B active (3.7% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 163,840 (~160k) |
| License | Kimi K3.1 Pro License |
| Model release date | 2026-11-04 |
| Decoder type | Sparse hybrid |
| Attention | Kimi Delta Attention and Gated MLA with DeepSeek Sparse Attention and NoPE |
| Layer mix | 69 KDA + 24 Gated DSA |
| KV cache / token (bf16) | 33 KiB · Low |
| Key detail | Keeps eight Block Attention Residual groups and Stable LatentMoE with 16 of 896 routed experts plus two shared experts per token. The DSA indexer selects up to 2,048 tokens using 32 heads of 128 dimensions. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Derived from Kimi K3; the release card does not disclose a pretraining-token total for K3.1 Pro. ([Model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)) |
| Post-training methods | RL The K3.1 Pro update is post-trained from K3 using large-scale joint RL across hundreds of domains. The card does not specify the reward types. ([Model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)) |
| AA Intelligence Index v5.1 | Total score 43.1 Knowledge Work 59.6 Coding 42.5 Science 22.6 General 47.0 |
| AA Intelligence Index v5.0.2 | Total score 46.6 Knowledge Work 56.1 Coding 42.5 Science 40.4 General 47.0 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $L$ (decoder layers) | 93 |
| Dense-FFN layers before MoE | 1 |
| Context | 1M |
| KV cache per token | 16,896 values over all layers (33 KiB in bf16) |

From the architecture diagram:

- 69 KDA + 24 gated DSA layers: layers 1-3 KDA, then gated DSA every 4th layer, with layers 92-93 both DSA; NoPE throughout
- Gated DSA: sparse MLA over top-2,048 tokens picked by an indexer with 32 heads of dim 128; QK-Norm and sigmoid output gate
- Block Attention Residuals: 8 AttnRes blocks (7 x 12 layers + one 9-layer block); sublayer inputs are alpha-weighted mixes of the embedding, earlier block summaries and the current group sum
- Layer 1 dense FFN, layers 2-93 LatentMoE; vision component omitted

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Kimi K3.1 Pro (2.8T) interleaves softmax attention with linear-time mixers: *Kimi Delta Attention and Gated MLA with DeepSeek Sparse Attention and NoPE*.

#### Attention: MLA (multi-head latent attention)

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key).

$$
c^{KV}_t = \bar h_t W^{DKV} \in \mathbb{R}^{d_c},\qquad k^{C}_{t,i} = c^{KV}_t W^{UK}_i,\qquad v_{t,i} = c^{KV}_t W^{UV}_i
$$

$$
c^{Q}_t = \bar h_t W^{DQ},\qquad q_{t,i} = \big[\,c^{Q}_t W^{UQ}_i\;;\;\mathrm{RoPE}(c^{Q}_t W^{QR}_i)\,\big],\qquad k_{t,i} = \big[\,k^{C}_{t,i}\;;\;\mathrm{RoPE}(\bar h_t W^{KR})\,\big]
$$

$$
o_{t,i} = \sum_{s \le t} \mathrm{softmax}_s\!\Big(\frac{q_{t,i}^{\top} k_{s,i}}{\sqrt{d_h + d_R}}\Big) v_{s,i},\qquad \text{KV cache per token per layer} = d_c + d_R
$$

Where the model uses NoPE in MLA layers, the RoPE key part is dropped, so $k_{t,i} = k^{C}_{t,i}$.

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

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k = 2{,}048$ best-scoring positions, with $H_I = 32$ indexer heads:

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

#### Token mixer: Kimi Delta Attention (KDA)

KDA is Gated DeltaNet with a channel-wise decay: a diagonal gate $\mathrm{Diag}(\alpha_t)$ lets each key channel forget at its own rate:

$$
S_t = \big(I - \beta_t\, k_t k_t^{\top}\big)\,\mathrm{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^{\top},\qquad o_t = S_t^{\top} q_t
$$

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $896$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $16$. A shared expert always runs. The first layer keeps a dense FFN. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{896},\, 16),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### Block attention residuals

Each sublayer input is a learned softmax-weighted mix of the earlier block outputs $b_0..b_{j-1}$ (and the current partial sum), rather than their plain sum. The layers are grouped into 8 blocks; $b_0$ is the token embedding and $b_i$ the summary of block $i$. A final block AttnRes mixes all summaries before the last norm.

$$
h^{\text{in}}_{j} = \sum_{i<j} \alpha_{j,i}\, b_i,\qquad \alpha_{j,\cdot} = \mathrm{softmax}_i\big(w_j^{\top}\,\mathrm{RMSNorm}(b_i)\big)
$$

### 6. Layer stack

Layer mix: **69 KDA + 24 Gated DSA**.

$$
h^{(93)} = \big(\mathrm{Block}_{93} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 16,896 cached values over all layers, 33 KiB in bf16.

Includes 24 layers of 576-dimensional MLA cache plus one 128-dimensional indexer key per DSA layer, estimated in bf16. Top-2,048 selection limits attention work, not stored history. Fixed KDA state is excluded. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Architecture source](https://www.kimi.ai/blog/kimi-k3-1-pro)
- [Model configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)
- [Model license](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE)
- [Estimate memory for Kimi K3.1 Pro](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-k3-1-pro)

---
Source: [Kimi K3.1 Pro (2.8T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k3-1-pro/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
