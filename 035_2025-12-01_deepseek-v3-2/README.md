# DeepSeek V3.2 (671B)

**DeepSeek** · Released 2025-12-01 · #35 of 152 (oldest → newest)

> DeepSeek's successor keeps the V3 template but adds sparse attention to cut long-context costs.

[![DeepSeek V3.2 (671B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v3-2-671b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v3-2-671b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 671B total, 37B active (5.5% active) |
| Context (tokens) | 128,000 |
| License | MIT License |
| Model release date | 2025-12-01 |
| Decoder type | Sparse MoE |
| Attention | MLA with DeepSeek Sparse Attention |
| Layer mix | 61 MLA/DSA |
| KV cache / token (bf16) | 83.875 KiB · Moderate |
| Key detail | Adds sparse attention while retaining the DeepSeek V3-style MTP path. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 943.7B continued-training tokens + 2.1B indexer warm-up Additional DSA training from V3.1-Terminus. The report does not give a cumulative pretraining total. ([DeepSeek V3.2 report](https://arxiv.org/html/2512.02556v1)) |
| Post-training methods | SFT, RLVR, RL, Distillation Specialist distillation and mixed GRPO; rule-based reasoning/agent rewards and rubric-based generative rewards. Tool-use cold start uses SFT. ([DeepSeek V3.2 report](https://arxiv.org/html/2512.02556v1)) |
| AA Intelligence Index v4.3.2 | Total score 16.0 General N/A Scientific 6.0 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 7,168 |
| $L$ (decoder layers) | 61 |
| $n_h$ (query heads) | 128 |
| $d_{ff}$ (dense FFN width) | 18,432 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 2,048 |
| Dense-FFN layers before MoE | 3 |
| $\lvert V\rvert$ (vocabulary) | 129k |
| Context | 128k (YaRN), 4k RoPE base |
| KV cache per token | 42,944 values over all layers (83.875 KiB in bf16) |

From the architecture diagram:

- DeepSeek V3 layout with DeepSeek Sparse Attention added on top of MLA
- First 3 blocks dense (FFN 18,432), then MoE with 1 shared + 8 of 256 routed experts, about 37B active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 129k and $d_{\text{model}} = 7{,}168$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: MLA (multi-head latent attention)

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key). In this model: $n_h = 128$ heads.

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

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions (typically 2,048):

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 7{,}168$, $d_{ff} = 18{,}432$. It is used in the first 3 layers, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. The first 3 layers keep a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 2{,}048$.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Layer mix: **61 MLA/DSA**.

$$
h^{(61)} = \big(\mathrm{Block}_{61} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 42,944 cached values over all layers, 83.875 KiB in bf16.

Each sparse attention layer stores a 128-dimensional indexer key alongside its 512-dimensional KV latent and 64-dimensional rotary key. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A716-deepseek-v32)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2512.02556)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/LICENSE)
- [Estimate memory for DeepSeek V3.2](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v3-2)

---
Source: [DeepSeek V3.2 (671B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v3-2/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
