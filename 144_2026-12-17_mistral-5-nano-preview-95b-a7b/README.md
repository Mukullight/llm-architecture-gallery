# Mistral 5 Nano Preview (95B-A7B)

**Mistral AI** · Released 2026-12-17 · #144 of 152 (oldest → newest)

> Mistral 5 Nano is a vision-language model. Its text decoder combines 32 Gated DeltaProduct layers with 8 sparse multi-query attention layers.

[![Mistral 5 Nano Preview (95B-A7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-nano-preview-95b-a7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-nano-preview-95b-a7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 95.2B total, 6.7B active (7.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Mistral 5 Ecosystem Open-Weight License |
| Model release date | 2026-12-17 |
| Decoder type | Hybrid MoE |
| Attention | Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 16 query heads. |
| Layer mix | 40 blocks (32 Gated DeltaProduct + 8 sparse MQA). 28 use shortcut latent MoE, 4 use a dense FFN, and 8 skip the FFN. |
| KV cache / token (bf16) | 10 KiB (includes indexer keys) · Very low |
| Key detail | The router selects 10 of 512 experts before the attention layer runs. These experts can run in parallel with attention. The shared expert uses the attention output. |
| Implementation note | The router reads all 3,072 input dimensions. The routed experts work in 768 dimensions. The model applies RMSNorm to their weighted sum before projecting it back to 3,072 dimensions. ([Mistral 5 MoE implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 21T tokens Mistral and NVIDIA pretrained Nano from scratch in two stages (14.7T and 6.3T tokens) using sequences of 8,192 tokens. ([Mistral 5 Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#model-provenance)) |
| Post-training methods | Not disclosed Mistral post-trained Nano using the same alignment and safety approach as in earlier releases. The model card does not specify the methods. ([Mistral 5 release](https://mistral.ai/news/mistral-5/), [Mistral 5 Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#model-provenance)) |
| AA Intelligence Index v5.1 | Total score 33.3 Knowledge Work 56.9 Coding 30.0 Science 12.0 General 34.2 |
| AA Intelligence Index v5.0.2 | Total score 35.6 Knowledge Work 51.5 Coding 30.0 Science 26.9 General 34.2 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 40 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| Experts per MoE layer | 10 of 512 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 4,096 |
| $d_{\ell}$ (latent expert width) | 768 |
| $\lvert V\rvert$ (vocabulary) | 262,144 |
| Context | 1M |
| KV cache per token | 5,120 values over all layers (10 KiB in bf16) |

From the architecture diagram:

- 40 blocks, 72 sublayers: 32 Gated DeltaProduct and 8 sparse MQA mixers; 28 latent MoE layers, 4 dense FFNs (blocks 1-2 and 39-40) and 8 blocks with no FFN
- Gated DeltaProduct: 24 heads, 128 dims per query/key, 64 per value, Conv1D kernel 4, 3 Householder updates per token
- Sparse MQA: 16 query heads, 1 KV head, 256 dims per head, NoPE, 4 indexer heads of size 128, up to 2,048 tokens per query
- 3 residual streams with pre-RMSNorm
- Shortcut latent MoE: routed path 3,072 to 768, 10 of 512 experts (width 4,096), RMSNorm, up-projected back; 1 shared expert (4,096) on the post-mixer input; clamped squared ReLU; dense FFN 3,072 to 12,288; 6.7B of 95.2B active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262,144 and $d_{\text{model}} = 3{,}072$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Mistral 5 Nano Preview (95B-A7B) interleaves softmax attention with linear-time mixers: *Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 16 query heads.*.

#### Attention: MQA (multi-query attention)

All query heads share a single key/value head ($n_{kv} = 1$). Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{1} = \bar h\, W^K_{1},\quad V_{1} = \bar h\, W^V_{1},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{1}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{1},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions (typically 2,048):

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

#### Token mixer: Gated DeltaProduct

DeltaProduct applies $n_r$ delta-rule (Householder) updates per token instead of one, which gives a more expressive state transition:

$$
S_{t,0} = \alpha_t S_{t-1},\qquad S_{t,j} = S_{t,j-1}\big(I - \beta_{t,j} k_{t,j}k_{t,j}^{\top}\big) + \beta_{t,j} v_{t,j}k_{t,j}^{\top},\quad j = 1..n_r
$$

$$
S_t = S_{t,n_r},\qquad o_t = S_t\, q_t
$$

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $10$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 4{,}096$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 768$ (from $d_{\text{model}} = 3{,}072$). The shared expert stays at full width. The MoE is a shortcut branch: it reads the stream earlier in the block and its output is added at the end of the block, so it runs in parallel with the attention sublayers (section 5).

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 10),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### Shortcut MoE

The MoE branch reads the stream part-way through the block, and its output is added only at the end, so it overlaps with the dense sublayers in between:

$$
h^{(\ell)} = \mathrm{DenseSublayers}\big(h^{(\ell-1)}\big) + \mathrm{MoE}\big(\mathrm{RMSNorm}(h^{\text{mid}})\big)
$$

### Manifold-constrained hyper-connections (mHC)

The residual stream widens to $n = 3$ parallel streams $H \in \mathbb{R}^{n\times d}$. Learned maps read from the streams, write to them, and mix them. The mixing matrix is kept doubly stochastic (Sinkhorn), so the signal norm stays stable:

$$
H^{(\ell)} = \mathcal{H}^{\text{res}}_\ell\, H^{(\ell-1)} + (\mathcal{H}^{\text{post}}_\ell)^{\top}\, F\big(\mathcal{H}^{\text{pre}}_\ell H^{(\ell-1)}\big),\qquad \mathcal{H}^{\text{res}}_\ell \in \text{Birkhoff polytope}
$$

Before the final norm an mHC head mixes the 3 streams back into one (3 to 1).

### 6. Layer stack

Layer mix: **40 blocks (32 Gated DeltaProduct + 8 sparse MQA). 28 use shortcut latent MoE, 4 use a dense FFN, and 8 skip the FFN.**.

$$
h^{(40)} = \big(\mathrm{Block}_{40} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 5,120 cached values over all layers, 10 KiB in bf16.

Each of the 8 sparse MQA layers stores a 256-element key, a 256-element value, and a 128-element indexer key per token. The estimate excludes the fixed-size Gated DeltaProduct state and the multi-token predictor. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(k)}_t = \mathrm{Block}_k\big(W_k[\mathrm{RMSNorm}(h'^{(k-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+k}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{(k)}_{\text{MTP}}
$$

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html#mistral-5-nano)
- [Model configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json)
- [Model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
- [Estimate memory for Mistral 5 Nano Preview 95B-A7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-5-nano-preview-95b-a7b)
- [Measured RAM and Speed](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html#measured-ram-and-speed)

---
Source: [Mistral 5 Nano Preview (95B-A7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-5-nano-preview-95b-a7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
