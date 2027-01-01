# MiniMax M4 (2.74T-A66B)

**MiniMax** · Released 2026-12-03 · #140 of 152 (oldest → newest)

> MiniMax M4 uses MiniMax Sparse Attention 2 in all 68 layers and activates 66B of its 2.74T parameters per token. The diagram shows the text decoder.

[![MiniMax M4 (2.74T-A66B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.74T total, 66B active (2.4% active) |
| Context (tokens) | 24K native (1M with YaRN) |
| License | Not disclosed |
| Model release date | 2026-12-03 |
| Decoder type | Sparse MoE |
| Attention | MiniMax Sparse Attention 2 (MSA2) with shared-KV MQA and a pooled index |
| Layer mix | 68 MSA2; 4 dense FFN + 64 MoE |
| KV cache / token (bf16) | 38.25 KiB · Low |
| Key detail | The MSA2 indexer pools four keys into one and selects 128 blocks of 16 tokens per query. In the 64 MoE layers, each text token uses four of 384 routed experts and one shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed MiniMax describes joint pretraining on text, code, and interleaved visual-text data with a 24K-token context. The report gives no pretraining token total. ([MiniMax M4 technical report, section 4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)) |
| Post-training methods | SFT, RL, Distillation After supervised fine-tuning, MiniMax trains 28 specialists with reinforcement learning and combines them with multi-teacher on-policy distillation. ([MiniMax M4 technical report, sections 5 and 6](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)) |
| AA Intelligence Index v5.1 | Total score 42.7 Knowledge Work 55.2 Coding 42.2 Science 27.9 General 45.5 |
| AA Intelligence Index v5.0.2 | Total score 46.7 Knowledge Work 53.5 Coding 42.2 Science 45.6 General 45.5 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 7,168 |
| $L$ (decoder layers) | 68 |
| Experts per MoE layer | 4 of 384 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 5,120 |
| Dense-FFN layers before MoE | 4 |
| Context | 24k native, 1M with YaRN |
| KV cache per token | 19,584 values over all layers (38.25 KiB in bf16) |

From the architecture diagram:

- All 68 blocks use MiniMax Sparse Attention 2 (MSA2) with QK-Norm and partial RoPE
- Blocks 1-4 dense FFN; blocks 5-68 MoE with 4 of 384 routed experts (width 5,120) plus 1 shared; 66B of 2.74T active (2.4%)
- Vision encoder and projector omitted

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

### 3. Attention: MQA (multi-query attention)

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

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions (typically 2,048):

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $384$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $4$. A shared expert always runs. The first 4 layers keep a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 5{,}120$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{384},\, 4),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **68 MSA2; 4 dense FFN + 64 MoE**.

$$
h^{(68)} = \big(\mathrm{Block}_{68} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 19,584 cached values over all layers, 38.25 KiB in bf16.

Each layer stores one shared 256-element key/value vector per token and one 128-element pooled index key per four tokens. The estimate excludes the draft model and temporary buffers.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Technical report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)
- [Estimate memory for MiniMax M4 2.74T-A66B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=minimax-m4-2-74t-a66b)

---
Source: [MiniMax M4 (2.74T-A66B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m4-2-74t-a66b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
