"""Explanations added around the math overview: symbol glossaries, design notes
and a Mermaid flowchart of the decoder, used by math_overview.py.

* ``annotate(lines, f)`` walks the generated section. After each group of
  display equations it adds a "where" list that names every symbol appearing
  for the first time in that README, and after each subsection it adds a short
  "Why this design" note.
* ``flowchart(f, m)`` draws the model's layer flow (embedding, decoder block
  with its real mixer, norms, residual scheme and FFN/MoE, output head) from
  the diagram specs, as a Mermaid block that GitHub renders natively.
"""
import re

# --------------------------------------------------------------------- symbols
# (regex, how the symbol is shown, what it means). Regexes run on the raw LaTeX
# ("raw") or on a copy with \text{..}, \mathrm{..}, \mathcal{..} and
# \mathbb{..} bodies removed ("sym"), so single letters inside words or
# operator names never match.
def _L(x, after=r"(?![A-Za-z_])"):
    return r"(?<![A-Za-z\\_^])" + x + after


SYMBOLS = [
    # residual stream and indices
    ("raw", r"h\^\{\((?:\\ell|\\ell-1|0|L|\d+)\)\}", r"h^{(\ell)}", "residual stream (hidden state) after layer $\\ell$; $h^{(0)}$ is the embedding output"),
    ("raw", r"\\ell(?![a-z'])", r"\ell", "layer index"),
    ("raw", r"\\ell'", r"\ell'", "an earlier layer whose cache is reused"),
    ("raw", r"\\bar h", r"\bar h", "normalized copy of the residual stream, the input a sublayer actually reads"),
    ("raw", r"u\^\{\(\\ell\)\}", r"u^{(\ell)}", "residual stream after the token mixer and before the feed-forward sublayer"),
    ("sym", _L("T"), "T", "sequence length (number of tokens)"),
    ("sym", _L("t", r"(?![A-Za-z])"), "t", "position of the current token (the query position)"),
    ("sym", _L("s", r"(?![A-Za-z_'])"), "s", "position of an earlier token (a key position), $s \\le t$"),
    ("raw", r"s'", "s'", "summation index running over all key positions"),
    ("sym", _L("i", r"(?![A-Za-z])"), "i", "index: attention head, vector component or residual branch, depending on the equation"),
    ("sym", _L("j", r"(?![A-Za-z])"), "j", "index: channel pair, expert, block, hash table or update step, depending on the equation"),
    ("raw", r"(?<!\\tilde )x_t(?![A-Za-z])|x_\{t[-+]|x_\{\\le t\}", "x_t", "id of the token at position $t$"),
    ("sym", _L("x", r"(?![A-Za-z_]|\^\{\s*\})"), "x", "input vector of the function (a token's hidden state)"),
    ("raw", r"x_i|x_\{2j", "x_i", "the $i$-th component of $x$"),
    ("raw", r"x\^\{\\text\{in\}\}", r"x^{\text{in}}", "sublayer input collapsed from the parallel residual branches"),
    ("raw", r"\\mathbb\{R\}", r"\mathbb{R}", "real numbers; $\\mathbb{R}^{a\\times b}$ is a real $a\\times b$ matrix"),
    ("raw", r"\\leftarrow", r"\leftarrow", "is replaced by (an in-place update)"),
    ("raw", r"\\odot", r"\odot", "element-wise (Hadamard) product"),
    ("raw", r"\\top", r"{}^{\top}", "transpose"),
    ("raw", r"\\sigma(?!\^)", r"\sigma(\cdot)", "logistic sigmoid, $\\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$"),
    ("raw", r"(?<![A-Za-z\\_^])e\^\{", "e", "Euler's number (base of the natural exponential)"),
    ("sym", r"(?<!\\bar )(?<![A-Za-z\\_^])h(?![A-Za-z_^'])", "h", "the token's residual-stream vector being updated in place"),
    ("sym", _L("y", r"(?![A-Za-z_])"), "y", "input sequence of the convolution"),
    ("raw", r"\{m=1\}", "m", "index over the shared experts"),
    ("raw", r"n_r", "n_r", "number of Householder (delta-rule) steps per token"),
    ("sym", _L("O", r"(?![A-Za-z_^])"), "O", "attention output for all heads"),
    # embedding
    ("raw", r"W_E", "W_E", "token embedding matrix, one learned row per vocabulary entry"),
    ("raw", r"\|V\||\\lvert V\\rvert", "|V|", "vocabulary size"),
    ("raw", r"d_\{\\text\{model\}\}", r"d_{\text{model}}", "model width: the length of every residual-stream vector"),
    ("raw", r"W_P", "W_P", "learned absolute-position embedding table"),
    ("raw", r"T_\{\\max\}", r"T_{\max}", "maximum context length"),
    ("raw", r"\\mathrm\{Dropout\}", r"\mathrm{Dropout}", "randomly zeroes activations during training (identity at inference)"),
    ("raw", r"E_j", "E_j", "the $j$-th hashed n-gram embedding table"),
    ("raw", r"\\mathrm\{hash\}_j", r"\mathrm{hash}_j", "the $j$-th hash function, mapping the last $N$ token ids to a table row"),
    ("raw", r"N_\{\\text\{hash\}\}", r"N_{\text{hash}}", "number of hash tables"),
    ("sym", _L("N"), "N", "n-gram order (how many recent tokens are hashed together)"),
    ("raw", r"(?<!\\bar )(?<!')h_t(?![A-Za-z])", "h_t", "hidden state of token $t$"),
    # normalization
    ("raw", r"\\mathrm\{RMSNorm\}", r"\mathrm{RMSNorm}", "root-mean-square normalization (section 2)"),
    ("raw", r"\\mathrm\{LN\}", r"\mathrm{LN}", "LayerNorm (section 2)"),
    ("raw", r"\\mathrm\{Norm\}", r"\mathrm{Norm}", "the model's normalization layer (RMSNorm unless stated otherwise)"),
    ("raw", r"\\mathrm\{GatedNorm\}", r"\mathrm{GatedNorm}", "RMSNorm whose output is scaled by a learned sigmoid gate"),
    ("raw", r"\\mathrm\{GeoNorm\}", r"\mathrm{GeoNorm}", "the model's post-residual normalization layer"),
    ("raw", r"\\gamma", r"\gamma", "learned per-channel gain (scale) of the norm"),
    ("raw", r"\\beta(?![_A-Za-z])", r"\beta", "learned per-channel bias (shift) of LayerNorm"),
    ("raw", r"\\mu", r"\mu", "mean of the components of $x$"),
    ("raw", r"\\sigma\^2", r"\sigma^2", "variance of the components of $x$"),
    ("raw", r"\\varepsilon", r"\varepsilon", "small constant that avoids division by zero"),
    ("sym", _L("d"), "d", "width of the vector being normalized or mixed (here $d_{\\text{model}}$)"),
    ("raw", r"w_p", "w_p", "learned weight of the $p$-th power in PolyNorm"),
    ("raw", r"b_\{\\text\{poly\}\}", r"b_{\text{poly}}", "learned PolyNorm bias"),
    ("sym", _L("p", r"(?![A-Za-z_])"), "p", "power in PolyNorm, or loop pass index in a looped stack"),
    ("raw", r"W_g", "W_g", "gate projection matrix"),
    # attention
    ("raw", r"Q_i|Q_t(?![A-Za-z])", "Q_i", "queries of head $i$ (one $d_h$-wide row per token)"),
    ("raw", r"K_\{(?:g\(i\)|i|1)\}|K_i", "K_{g(i)}", "keys read by query head $i$"),
    ("raw", r"V_\{(?:g\(i\)|i|1)\}|V_i", "V_{g(i)}", "values read by query head $i$"),
    ("raw", r"W\^\{Q,K,V\}|W\^Q_|W\^K_|W\^V_", "W^Q_i, W^K, W^V", "learned query / key / value projections, $d_{\\text{model}} \\times d_h$ each"),
    ("raw", r"W\^O", "W^O", "output projection that maps the concatenated heads back to $d_{\\text{model}}$"),
    ("raw", r"d_h", "d_h", "width of one attention head"),
    ("raw", r"S_i(?![A-Za-z])|S_\{i,ts|S_\{ts\}", "S_i", "attention scores (logits) of head $i$, one per query-key pair"),
    ("sym", _L("M"), "M", "causal mask: $0$ where the key is not in the future ($s \\le t$), $-\\infty$ otherwise"),
    ("raw", r"M\^\{\\text\{local\}\}", r"M^{\text{local}}", "sliding-window mask: keeps only the last $w$ keys"),
    ("raw", r"(?<!\\tilde )O_i|O_\{n_h\}|O_1", "O_i", "output of head $i$: attention-weighted sum of values"),
    ("raw", r"\\tilde O_i|\\tilde O_1", r"\tilde O_i", "head output after the sigmoid gate"),
    ("raw", r"g\(i\)", "g(i)", "index of the KV head that query head $i$ shares"),
    ("raw", r"n_h|n_\{h\}", "n_h", "number of query heads"),
    ("raw", r"n_\{kv\}", "n_{kv}", "number of key/value heads"),
    ("raw", r"\\mathrm\{softmax\}", r"\mathrm{softmax}", "exponentiates scores and normalizes them to weights that sum to 1"),
    ("raw", r"\[O_1;|\[\\tilde O_1;", r"[\,\cdot\,;\cdot\,]", "concatenation of the head outputs"),
    ("raw", r"\\mathrm\{Attn\}", r"\mathrm{Attn}", "the attention sublayer"),
    # MLA
    ("raw", r"c\^\{KV\}_t", r"c^{KV}_t", "compressed key/value latent of token $t$: the only per-token entry cached"),
    ("raw", r"W\^\{DKV\}", r"W^{DKV}", "down-projection from the hidden state to the KV latent"),
    ("raw", r"d_c(?!')", "d_c", "width of the compressed latent"),
    ("raw", r"k\^\{C\}_\{t,i\}", r"k^{C}_{t,i}", "content (position-free) part of head $i$'s key"),
    ("raw", r"W\^\{UK\}_i|W\^\{UV\}_i", r"W^{UK}_i, W^{UV}_i", "up-projections from the latent to head $i$'s key and value"),
    ("raw", r"c\^\{Q\}_t", r"c^{Q}_t", "compressed query latent"),
    ("raw", r"W\^\{DQ\}", r"W^{DQ}", "down-projection to the query latent"),
    ("raw", r"W\^\{UQ\}_i", r"W^{UQ}_i", "up-projection from the query latent to head $i$'s query"),
    ("raw", r"W\^\{QR\}_i|W\^\{KR\}", r"W^{QR}_i, W^{KR}", "projections producing the narrow query/key parts that carry RoPE"),
    ("raw", r"d_R", "d_R", "width of the decoupled RoPE key"),
    ("raw", r"q_\{t,i\}|k_\{t,i\}|v_\{t,i\}|o_\{t,i\}|k_\{s,i\}|v_\{s,i\}", "q_{t,i}, k_{t,i}, v_{t,i}, o_{t,i}", "query, key, value and output of head $i$ at position $t$"),
    ("raw", r"\\mathrm\{RoPE\}", r"\mathrm{RoPE}", "rotary position embedding (rotates channel pairs by a position-dependent angle)"),
    # DiffTPA
    ("sym", _L("R"), "R", "rank of the tensor-product factorization"),
    ("sym", _L("r", r"(?![A-Za-z_])"), "r", "rank index"),
    ("raw", r"a\^\{Q\}_r|b\^\{Q\}_r", r"a^{Q}_r, b^{Q}_r", "rank-1 factor vectors computed from the token"),
    ("raw", r"\\otimes", r"\otimes", "tensor (outer) product"),
    ("raw", r"Q_1K_1|Q_2K_2", "Q_1, K_1, Q_2, K_2", "signal and noise query/key pairs of the differential attention"),
    ("raw", r"\\lambda(?![_A-Za-z])", r"\lambda", "learned weight of the subtracted noise attention map"),
    ("raw", r"\\mathrm\{out\}", r"\mathrm{out}", "the sublayer's output"),
    # positions
    ("raw", r"\\theta_j", r"\theta_j", "rotation frequency of channel pair $j$"),
    ("sym", _L("b", r"(?![A-Za-z_])"), "b", "RoPE base (sets the range of rotation frequencies)"),
    ("raw", r"b_1|b_2", "b_1, b_2", "bias vectors of the MLP"),
    ("raw", r"b_i\(", "b_i(t-s)", "learned bias of head $i$ for query-key distance $t-s$"),
    ("raw", r"\\hat q|\\hat k", r"\hat q, \hat k", "query and key scaled to unit length"),
    ("raw", r"\\kappa", r"\kappa", "learned logit scale (inverse temperature)"),
    ("sym", _L("q", r"(?![A-Za-z_^])"), "q", "query vector of one head"),
    ("sym", _L("k", r"(?![A-Za-z_^])"), "k", "key vector of one head"),
    ("sym", _L("w"), "w", "sliding-window size in tokens"),
    ("raw", r"\\zeta_i", r"\zeta_i", "learned sink logit of head $i$ (attention mass that goes nowhere)"),
    ("raw", r"A_\{i,ts\}", r"A_{i,ts}", "attention weight of head $i$ from query $t$ to key $s$"),
    ("raw", r"W\^\{G\}_i", r"W^{G}_i", "gate projection of head $i$"),
    ("raw", r"o_t", "o_t", "attention (or memory read-out) output of token $t$"),
    ("raw", r"v_t", "v_t", "value vector of token $t$"),
    ("raw", r"\\lVert", r"\lVert\cdot\rVert", "Euclidean length of a vector"),
    ("raw", r"\\tilde Q|\\tilde K|\\tilde V", r"\tilde Q, \tilde K, \tilde V", "queries, keys and values in the compressed space"),
    ("raw", r"W\^\{[QKV]\}_\{c\}", r"W^{Q}_{c}, W^{K}_{c}, W^{V}_{c}", "projections into the compressed space"),
    ("raw", r"\\tilde k_j|\\tilde v_j", r"\tilde k_j, \tilde v_j", "compressed key and value of block $j$"),
    ("raw", r"\\alpha_s", r"\alpha_s", "learned pooling weights inside a block"),
    ("raw", r"I_\{t,s\}", r"I_{t,s}", "indexer score: how relevant key $s$ looks to query $t$"),
    ("raw", r"H_I", "H_I", "number of indexer heads"),
    ("raw", r"w_\{t,j\}", r"w_{t,j}", "weight of indexer head $j$ for query $t$"),
    ("raw", r"q\^\{I\}_\{t,j\}|k\^\{I\}_\{s\}", r"q^{I}_{t,j}, k^{I}_{s}", "small indexer query and key"),
    ("raw", r"\\mathcal\{S\}_t", r"\mathcal{S}_t", "set of key positions selected for query $t$"),
    ("raw", r"\\mathrm\{TopK\}", r"\mathrm{TopK}", "keeps the highest-scoring entries"),
    ("raw", r"\\mathrm\{ReLU\}", r"\mathrm{ReLU}", "rectified linear unit, $\\max(0,\\cdot)$"),
    ("raw", r"K\^\{\(\\ell\)\}", r"K^{(\ell)}, V^{(\ell)}", "keys and values used by layer $\\ell$"),
    # recurrent mixers
    ("raw", r"a_t", "a_t", "data-dependent decay of the state, between 0 and 1"),
    ("raw", r"\\Delta_t", r"\Delta_t", "data-dependent step size (how strongly token $t$ writes)"),
    ("sym", _L("A"), "A", "learned state-decay parameter"),
    ("raw", r"H_t|H_\{t-1\}", "H_t", "the layer's recurrent state matrix after token $t$"),
    ("raw", r"B_t", "B_t", "write (input) vector: where token $t$ is stored in the state"),
    ("raw", r"C_t(?![A-Za-z])", "C_t", "read (output) vector: what is read out of the state"),
    ("sym", _L("D"), "D", "learned skip connection from input to output"),
    ("raw", r"\\xi_t", r"\xi_t", "the layer's input channels for token $t$"),
    ("raw", r"g_t", "g_t", "output gate computed from the token"),
    ("raw", r"(?<!\\tilde )y_t", "y_t", "the mixer's output before the final projection"),
    ("raw", r"W\^\{\\text\{out\}\}|W\^\{\\text\{in\}\}", r"W^{\text{in}}, W^{\text{out}}", "input and output projections of the mixer"),
    ("raw", r"\\mathrm\{Conv1D\}", r"\mathrm{Conv1D}", "short causal depthwise convolution over recent tokens"),
    ("raw", r"\\mathcal\{C\}_t", r"\mathcal{C}_t", "matrix memory of the mLSTM"),
    ("raw", r"\\nu_t", r"\nu_t", "normalizer state (running sum of keys)"),
    ("raw", r"i_t|f_t", "i_t, f_t", "input and forget gates"),
    ("raw", r"\\omega_t", r"\omega_t", "output gate"),
    ("raw", r"\\tilde y_t", r"\tilde y_t", "normalized memory read-out"),
    ("raw", r"\\tilde\\imath_t|\\tilde f_t", r"\tilde\imath_t, \tilde f_t", "gate pre-activations"),
    ("raw", r"S_t|S_\{t-1\}", "S_t", "recurrent state matrix ($d_k \\times d_v$) that replaces the KV cache"),
    ("raw", r"\\alpha_t", r"\alpha_t", "decay gate: how much old memory survives"),
    ("raw", r"\\beta_t|\\beta_\{t,j\}", r"\beta_t", "write strength of the delta-rule update"),
    ("raw", r"k_t|k_\{t,j\}", "k_t", "key of token $t$ (where to write in the state)"),
    ("raw", r"q_t", "q_t", "query of token $t$ (what to read from the state)"),
    ("sym", _L("I"), "I", "identity matrix"),
    ("raw", r"\\mathrm\{Diag\}", r"\mathrm{Diag}", "diagonal matrix with the given vector on its diagonal"),
    ("raw", r"S_\{t,j", "S_{t,j}", "state after the $j$-th Householder update of token $t$"),
    ("raw", r"\\rho", r"\rho", "decay of the running linear-attention sum"),
    ("raw", r"g\^\{\\text\{in\}\}_t|g\^\{\\text\{out\}\}_t", r"g^{\text{in}}_t, g^{\text{out}}_t", "input and output gates of the short convolution"),
    ("raw", r"\\tilde x_t", r"\tilde x_t", "the convolution's input channels"),
    ("raw", r"w_j", "w_j", "convolution kernel weights (one per lag $j$)"),
    ("raw", r"k_c", "k_c", "convolution kernel length"),
    ("raw", r"\\mathrm\{Conv\}_4", r"\mathrm{Conv}_4", "causal depthwise convolution with kernel size 4"),
    # feed-forward and MoE
    ("raw", r"W_1|W_3", "W_1, W_3", "up (and gate) projections, $d_{\\text{model}} \\to d_{ff}$"),
    ("raw", r"W_2", "W_2", "down projection, $d_{ff} \\to d_{\\text{model}}$"),
    ("raw", r"d_\{ff\}(?!\^)", "d_{ff}", "hidden width of the feed-forward network"),
    ("raw", r"\\mathrm\{FFN\}(?!_)", r"\mathrm{FFN}", "feed-forward network (section 4)"),
    ("raw", r"\\mathrm\{SiLU\}", r"\mathrm{SiLU}", "sigmoid-weighted linear unit, $\\chi\\,\\sigma(\\chi)$"),
    ("raw", r"\\mathrm\{GELU\}", r"\mathrm{GELU}", "Gaussian error linear unit"),
    ("raw", r"\\chi", r"\chi", "argument of the activation function"),
    ("raw", r"\\Phi", r"\Phi", "cumulative distribution function of the standard normal"),
    ("raw", r"s_j", "s_j", "router score of expert $j$"),
    ("raw", r"e_j", "e_j", "learned router vector of expert $j$"),
    ("raw", r"W_r", "W_r", "router weight matrix"),
    ("raw", r"\\mathcal\{T\}", r"\mathcal{T}", "set of experts chosen for the token"),
    ("raw", r"g_j", "g_j", "gate weight of chosen expert $j$ (normalized router score)"),
    ("raw", r"\\mathrm\{FFN\}_j", r"\mathrm{FFN}_j", "routed expert $j$ (a small FFN)"),
    ("raw", r"\\mathrm\{FFN\}_\{\\text\{shared\}\}|\\mathrm\{FFN\}\^\{\\text\{sh\}\}", r"\mathrm{FFN}_{\text{shared}}", "shared expert(s) that process every token"),
    ("raw", r"W_\{\\downarrow\}|W_\{\\uparrow\}", r"W_{\downarrow}, W_{\uparrow}", "down- and up-projection around the latent experts"),
    ("raw", r"d_\{\\ell\}", r"d_{\ell}", "latent width the routed experts run in"),
    ("sym", _L("E"), "E", "number of routed experts"),
    ("raw", r"k_\{\\text\{top\}\}", r"k_{\text{top}}", "number of experts chosen per token"),
    ("raw", r"\\mathrm\{MoE\}", r"\mathrm{MoE}", "mixture-of-experts layer (section 4b)"),
    # residual schemes
    ("raw", r"\\mathrm\{Mix\}", r"\mathrm{Mix}", "the layer's token mixer (attention or a recurrent mixer, section 3)"),
    ("raw", r"F_\\ell|(?<![A-Za-z\\])F\\big\(|(?<![A-Za-z\\])F\(", r"F, F_\ell", "a sublayer function (attention, mixer or FFN/MoE)"),
    ("raw", r"\\mathrm\{L2\}", r"\mathrm{L2}", "divide a vector by its Euclidean length (project onto the unit sphere)"),
    ("raw", r"\\alpha_A|\\alpha_F", r"\alpha_A, \alpha_F", "learned per-channel step sizes for the attention and FFN updates"),
    ("sym", _L("g", r"(?![A-Za-z_(])"), "g", "learned residual gate vector"),
    ("raw", r"h\^\{\\text\{mid\}\}", r"h^{\text{mid}}", "residual stream part-way through the block"),
    ("raw", r"\\mathrm\{DenseSublayers\}", r"\mathrm{DenseSublayers}", "the block's attention and dense-FFN sublayers"),
    ("raw", r"H\^\{\(\\ell", r"H^{(\ell)}", "the $n$ parallel residual streams after layer $\\ell$"),
    ("raw", r"\\mathcal\{H\}\^\{\\text\{res\}\}", r"\mathcal{H}^{\text{res}}_\ell", "stream-mixing matrix (doubly stochastic)"),
    ("raw", r"\\mathcal\{H\}\^\{\\text\{pre\}\}|\\mathcal\{H\}\^\{\\text\{post\}\}", r"\mathcal{H}^{\text{pre}}_\ell, \mathcal{H}^{\text{post}}_\ell", "maps that read the sublayer input from the streams and write its output back"),
    ("sym", _L("n"), "n", "number of parallel residual streams or branches"),
    ("raw", r"r_i|\(r\)_i", "r_i", "the $i$-th residual branch"),
    ("raw", r"a_i", "a_i", "learned read-gate logit of branch $i$"),
    ("raw", r"s_i", "s_i", "learned write gate of branch $i$"),
    ("raw", r"r_b", "r_b", "the $b$-th residual branch"),
    ("raw", r"g_b", "g_b", "learned read gate of branch $b$"),
    ("raw", r"s_b", "s_b", "learned write gate of branch $b$"),
    ("raw", r"h\^\{\\text\{in\}\}_\{j\}", r"h^{\text{in}}_j", "input of sublayer $j$ after the depth-wise attention"),
    ("raw", r"\\alpha_\{j,", r"\alpha_{j,i}", "weight sublayer $j$ gives to earlier block output $i$"),
    ("raw", r"m_i", "m_i", "output summary of block $i$ ($m_0$ is the embedding)"),
    ("raw", r"q\^\{\\text\{res\}\}_j", r"q^{\text{res}}_j", "learned query of sublayer $j$ over depth"),
    ("raw", r"h\^\{\[p", "h^{[p]}", "state after loop pass $p$"),
    ("sym", _L("P", r"(?![A-Za-z_(])"), "P", "number of passes through the looped layers"),
    ("raw", r"f_\\theta", r"f_\theta", "the shared (looped) block stack"),
    ("raw", r"\\theta(?!_)", r"\theta", "weights shared by every pass"),
    ("raw", r"\\eta", r"\eta", "output of the input stack, re-injected before each pass"),
    ("raw", r"L_\{\\text\{loop\}\}", r"L_{\text{loop}}", "number of layers inside the loop"),
    ("raw", r"c_j|c_\{\\le j\}", "c_j", "concept vector: mean of 4 consecutive token states"),
    ("raw", r"h\^\{\\text\{enc\}\}_t|h\^\{\\text\{dec\}\}_t", r"h^{\text{enc}}_t, h^{\text{dec}}_t", "token states from the encoder and into the decoder"),
    ("raw", r"\\hat c_", r"\hat c_{j+1}", "predicted (quantized) next concept"),
    ("raw", r"\\mathrm\{Quant\}_\{32\}", r"\mathrm{Quant}_{32}", "quantization with 32 codebooks"),
    ("raw", r"\\mathrm\{Pred\}", r"\mathrm{Pred}", "the concept-predictor stack"),
    # stack and output
    ("raw", r"\\mathrm\{Block\}_(?!\\delta)", r"\mathrm{Block}_\ell", "decoder block $\\ell$"),
    ("raw", r"\\circ", r"\circ", "function composition (apply right to left)"),
    ("sym", _L("L"), "L", "number of decoder layers"),
    ("sym", _L("z"), "z", "vector of vocabulary logits"),
    ("raw", r"W_U", "W_U", "unembedding (output) matrix, $d_{\\text{model}} \\times |V|$"),
    ("sym", _L("P", r"(?=\(x)"), "P(x_{t+1} = v)", "probability of the next token"),
    ("raw", r"\\tau", r"\tau", "sampling temperature (lower is more deterministic)"),
    ("sym", _L("v", r"(?![A-Za-z_])"), "v", "a vocabulary entry"),
    ("sym", _L("u", r"(?![A-Za-z_^])"), "u", "summation index over the vocabulary"),
    ("raw", r"\\mathcal\{L\}(?!_|\^)", r"\mathcal{L}", "training loss"),
    ("raw", r"\\mathrm\{cap\}", r"\mathrm{cap}", "logit soft-cap value"),
    ("raw", r"h'\^\{\(\\delta", r"h'^{(\delta)}_t", "hidden state of MTP depth $\\delta$"),
    ("raw", r"W_\\delta", r"W_\delta", "projection merging the previous state with the next token's embedding"),
    ("raw", r"\\mathrm\{Block\}_\\delta", r"\mathrm{Block}_\delta", "the MTP module's transformer block"),
    ("raw", r"\\delta(?![a-z])", r"\delta", "MTP depth: how many tokens ahead this module predicts"),
    ("raw", r"D_\{\\text\{MTP\}\}", r"D_{\text{MTP}}", "number of extra tokens predicted (MTP depth)"),
    ("raw", r"\\lambda_\{\\text\{MTP\}\}", r"\lambda_{\text{MTP}}", "weight of the MTP loss"),
    ("raw", r"\\mathcal\{L\}_\{\\text\{main\}\}|\\mathcal\{L\}\^\{\(\\delta\)\}", r"\mathcal{L}_{\text{main}}, \mathcal{L}^{(\delta)}_{\text{MTP}}", "next-token loss and the depth-$\\delta$ MTP loss"),
]
_COMPILED = [(kind, re.compile(rx), shown, desc) for kind, rx, shown, desc in SYMBOLS]
_STRIP = re.compile(r"\\(?:text|mathrm|mathcal|mathbb|operatorname)\{[^{}]*\}")


def symbols_in(eq):
    """Symbols of SYMBOLS found in a LaTeX string, in order of first appearance."""
    stripped = _STRIP.sub(" ", eq)
    found = []
    for kind, rx, shown, desc in _COMPILED:
        m = rx.search(eq if kind == "raw" else stripped)
        if m:
            found.append((m.start(), shown, desc))
    found.sort(key=lambda x: x[0])
    return [(s, d) for _, s, d in found]


# ----------------------------------------------------------------- design notes
# Matched against the subsection title (first match wins).
DESIGN = [
    ("Token embedding", "A lookup table is the cheapest way to turn a discrete id into a vector the network can add and multiply. Everything downstream only ever sees these vectors, so the embedding width sets the size of every later layer."),
    ("Normalization: LayerNorm", "Normalizing each token vector keeps activations at a steady scale as depth grows, so gradients neither explode nor vanish. The learned $\\gamma$ and $\\beta$ let each channel recover any scale and offset it needs."),
    ("Normalization: RMSNorm", "RMSNorm only rescales: there is no mean subtraction and no bias, so it is cheap per token while still resetting the size of every vector before each sublayer reads it."),
    ("DiffTPA", "Factorizing Q, K and V into a few rank-1 terms shrinks the KV cache. Subtracting a second attention map cancels attention that both maps put on irrelevant tokens, which sharpens what is left."),
    ("MLA", "Caching one small latent per token instead of full keys and values cuts memory by an order of magnitude. The up-projections recreate per-head keys and values on the fly, and the separate RoPE key keeps position information out of the compressed part."),
    ("MHA", lambda c: (f"{c['nh']} heads" if c.get('nh') else "Several heads") + " let each layer track several relations at once (syntax, coreference, copying), each in its own $d_h$-wide subspace, and every head keeps its own keys and values."),
    ("MQA", lambda c: "All " + (f"{c['nh']} " if c.get('nh') else "") + "query heads share one key/value head, so the KV cache holds a single head per layer" + (f", {c['nh']} times less than one per query head." if c.get('nh') else ".")),
    ("GQA", lambda c: (f"The {c['nh']} query heads share {c['nkv']} key/value heads, {c['nh'] // c['nkv']} query heads per group, so the KV cache stores {c['nkv']} heads per layer instead of {c['nh']} (a {c['nh'] // c['nkv']}× saving) while every query head keeps its own attention pattern." if c.get('nh') and c.get('nkv') and c['nh'] > c['nkv'] else "Groups of query heads share one key/value head, so the KV cache stores only $n_{kv}$ heads per layer while every query head keeps its own attention pattern.")),
    ("Position: RoPE", "Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets."),
    ("Position: NoPE", "Without explicit positions, the causal mask alone still tells a token what came before it. Dropping positional signals can help a model generalize to contexts longer than it was trained on."),
    ("Position: learned relative bias", "A bias per distance lets each head learn how quickly its attention should fall off with distance."),
    ("QK-Norm", "Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable."),
    ("Sliding-window attention", lambda c: "Local layers attend only to the last " + (f"{c['w']:,}" if isinstance(c.get('w'), int) else "$w$") + " tokens, so their cost and KV cache stay constant however long the context gets"
     + (f"; with the {c['ratio']} local:global pattern, the global layers carry information across longer distances." if c.get('ratio') else "; the global layers carry information across longer distances.")),
    ("Attention sinks", "A head that has nothing useful to attend to can park its weight on the sink instead of on an arbitrary real token, which keeps the outputs of other tokens clean."),
    ("Output gate", "The gate lets each head switch its output off for tokens where it is not useful. This adds a cheap non-linearity and removes the need for heads to dump attention on a dummy token."),
    ("Exclusive self-attention", "Attention often copies a token's own value back to it, which the residual connection already provides. Removing that component forces attention to carry information from other tokens only."),
    ("CCA", "Running attention in a compressed space cuts both compute and cache, while the convolution keeps some local mixing that the compression would otherwise lose."),
    ("Compressed attention", "Pooling blocks of tokens into single entries makes the distant past cheap to attend to, while the uncompressed window keeps full detail for nearby tokens."),
    ("Sparse attention", "Only a small fraction of past tokens matter for any one query. A cheap indexer finds them, so the expensive attention runs over $k$ tokens instead of the whole context."),
    ("Cross-layer KV sharing", "Keys and values change slowly from one layer to the next, so reusing an earlier layer's cache saves memory with little loss."),
    ("Mamba", "A state-space layer compresses the whole past into a fixed-size state. The data-dependent decay and step size let it decide per token what to keep, giving linear time and constant memory in the sequence length."),
    ("mLSTM", "The matrix memory stores key-value associations like linear attention, and the exponential gates let the model overwrite old associations sharply when needed."),
    ("Gated DeltaNet", "Plain linear attention only adds to its memory, so it fills up with noise. The delta rule first removes what is stored at key $k_t$, then writes the new value, and the decay gate forgets old content, so the fixed-size state behaves like an editable memory."),
    ("Kimi Delta Attention", "A separate decay per key channel lets some channels keep long-term facts while others track recent context."),
    ("Gated DeltaProduct", "Several Householder updates per token make the state transition more expressive than one rank-1 update, which improves state tracking at a modest extra cost."),
    ("Lightning Attention", "Dropping the softmax lets attention be computed as a running sum, so cost grows linearly with context. Block-wise computation keeps it fast on GPUs."),
    ("short convolution", "A convolution over the last few tokens gives cheap local context (like n-gram features), which frees attention layers to focus on long-range structure."),
    ("Feed-forward: GELU", "The MLP processes each token independently. It holds most of the parameters and is where much of the model's factual knowledge is stored."),
    ("Feed-forward: SwiGLU", "The SiLU gate branch decides, per hidden unit, how much of the up-projection passes through, giving the MLP a learned, input-dependent filter."),
    ("Feed-forward: GeGLU", "The GELU gate branch decides, per hidden unit, how much of the up-projection passes through, giving the MLP a learned, input-dependent filter."),
    ("Feed-forward: ReLU", "Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection."),
    ("Mixture of experts", lambda c: ((f"Each token runs {c['k']} of {c['E']:,} routed experts" if c.get('k') and c.get('E') else "Each token runs only a few of the routed experts")
     + (f" plus {c['shared']} shared expert{'s' if c['shared'] > 1 else ''}" if c.get('shared') else "")
     + ", so total capacity grows with the number of experts while compute per token stays close to that of a few small FFNs."
     + (" The shared expert handles what every token needs, leaving the routed experts free to specialise." if c.get('shared') else ""))),
    ("Decoder block", "The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable."),
    ("Gated residual blend", "A learned gate controls how much each sublayer changes the stream, which helps very deep or very wide models keep a stable signal scale."),
    ("Short convolution on sublayer outputs", "The short convolution mixes each sublayer's output with the previous few tokens' outputs, adding cheap local context at every layer."),
    ("Shortcut MoE", "Starting the MoE early and adding its result late lets its expert communication overlap with the dense sublayers, which hides most of the MoE latency."),
    ("Identity hyper-connections", "Several residual branches give the network more room to route information across depth. Keeping every branch's update a plain gated addition makes this cheaper than a full mixing matrix."),
    ("Manifold-constrained hyper-connections", "Widening the residual stream into several streams increases its capacity. Constraining the mixing matrix to be doubly stochastic stops the signal from growing or shrinking across many layers."),
    ("Block attention residuals", "Instead of summing every earlier output equally, each layer learns which earlier depths to listen to, so useful early features are not drowned out in very deep stacks."),
    ("Gated residuals", "Reading a gated mix of several branches and writing back with per-branch gates gives the model learned control over how information flows across depth."),
    ("Looped", "Reusing the same layers for several passes adds depth (more computation per token) without adding parameters. Extra passes act like extra thinking steps."),
    ("Next concept prediction", "Predicting a concept for a group of tokens lets the expensive predictor run once per 4 tokens, while the light token decoder fills in the details."),
    ("Unembedding", "Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next."),
    ("Multi-token prediction", "Predicting several tokens ahead gives a denser training signal, and the extra heads can propose draft tokens that the main model verifies in one pass, which speeds up generation."),
]


def design_note(title, ctx=None):
    if title.startswith(("Step-by-step", "Step ")):
        return None
    for key, text in DESIGN:
        if key.lower() in title.lower():
            return text(ctx or {}) if callable(text) else text
    return None


# --------------------------------------------------------------------- annotate
def annotate(lines, ctx=None):
    """Add "where" symbol lists after equation groups and design notes after subsections."""
    out, defined, i, note = [], set(), 0, None
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("### Step-by-step"):
            if note:
                out += [f"**Why this design:** {note}", ""]
            note = None
            while i < n and not (i > 0 and lines[i].startswith("### ") and not lines[i].startswith("### Step-by-step")):
                out.append(lines[i])
                i += 1
            continue
        if ln.startswith("### ") or ln.startswith("#### ") or ln.startswith("<!-- math-overview:end"):
            if note:
                out += [f"**Why this design:** {note}", ""]
            title = ln.lstrip("#").strip()
            note = design_note(title, ctx) if not ln.startswith("<!--") else None
            out.append(ln)
            i += 1
            continue
        if ln == "$$":
            # collect a group of consecutive display equations
            eqs = []
            while i < n and lines[i] == "$$":
                j = lines.index("$$", i + 1)
                eqs.append("\n".join(lines[i + 1:j]))
                out += lines[i:j + 1]
                i = j + 1
                if i < n and lines[i] == "" and i + 1 < n and lines[i + 1] == "$$":
                    out.append("")
                    i += 1
            new = []
            for e in eqs:
                for shown, desc in symbols_in(e):
                    if shown not in defined:
                        defined.add(shown)
                        new.append((shown, desc))
            if new:
                out += ["", "where"] + [""] + [f"- ${s}$: {d}" for s, d in new]
            continue
        out.append(ln)
        i += 1
    return out


# -------------------------------------------------------------------- flowchart
def _q(s):
    return '"' + str(s).replace('"', "'") + '"'


def _addnode(lab):
    """A small circle for a plain add, a rounded box for anything longer."""
    return f"(({_q(lab)}))" if lab == "⊕" else f"([{_q(lab)}])"


def _num(v):
    return f"{v:,}" if isinstance(v, int) else str(v)


def mixer_label(f, sv):
    """Describe the token mixer(s) of one block in a few lines."""
    att = []
    nh, nkv = sv(f, "h"), sv(f, "kv")
    if f["mla"]:
        kind = "MLA (latent attention)"
    elif f["mha"]:
        kind = "Multi-head attention"
    elif f["mqa"]:
        kind = "Multi-query attention"
    elif f["difftpa"]:
        kind = "DiffTPA"
    else:
        kind = "Grouped-query attention"
    if f["gated_attn"]:
        kind = "Gated " + kind[0].lower() + kind[1:] if not kind.startswith(("MLA", "DiffTPA")) else "Gated " + kind
    heads = ""
    if nh and nkv and not f["mla"]:
        heads = f"{nh} query heads / {nkv} KV heads"
    elif nh:
        heads = f"{nh} heads"
    extras = []
    if f["qknorm"]:
        extras.append("QK-Norm")
    if f["nope"] and not f["rope"]:
        extras.append("NoPE")
    elif f["partial_rope"]:
        extras.append("partial RoPE" + (" / NoPE" if f["nope"] else ""))
    elif f["rope"]:
        extras.append("RoPE" + (" / NoPE" if f["nope"] else ""))
    if f["sink"]:
        extras.append("sinks")
    if f["sparse"]:
        topk = sv(f, "dsa_topk", True)
        extras.append(f"sparse top-{topk:,}" if topk else "sparse (indexer top-k)")
    if f["csa"]:
        extras.append("compressed KV")
    linear = []
    if f["gdn"]:
        linear.append("Gated DeltaNet")
    if f["kda"]:
        linear.append("Kimi Delta Attention")
    if f["deltaproduct"]:
        linear.append("Gated DeltaProduct")
    if f["mamba3"]:
        linear.append("Mamba-3")
    elif f["mamba2"]:
        linear.append("Mamba-2")
    if f["mlstm"]:
        linear.append("mLSTM")
    if f["lightning"]:
        linear.append("Lightning attention")
    if f["shortconv"] and not linear:
        linear.append("Gated short conv")
    ab = f.get("ratio_ab")
    if not ab and f.get("ratio"):
        ab = f["ratio"].split(" ")[0]
    w = sv(f, "window")
    if not f["softmax_attn"]:
        return [(" / ".join(linear) or "Token mixer", None)]
    att_line = kind + (f"<br/>{heads}" if heads else "") + (f"<br/>{', '.join(extras)}" if extras else "")
    if linear:
        lin = " / ".join(linear)
        if ab:
            a, b = (int(x) for x in ab.split(":"))
            return [(lin, f"{a} of every {a + b} layers"), (att_line, f"{b} of every {a + b}" if b > 1 else f"every {a + b}th layer")]
        return [(lin, "most layers"), (att_line, "some layers")]
    if f["swa"]:
        win = f"window {w:,}" if w else "sliding window"
        if ab:
            a, b = (int(x) for x in ab.split(":"))
            return [(att_line + f"<br/>local ({win})", f"{a} of every {a + b} layers"),
                    (att_line + "<br/>global (full context)", f"{b} of every {a + b}" if b > 1 else f"every {a + b}th layer")]
        return [(att_line + f"<br/>local ({win}) and global layers", None)]
    return [(att_line, None)]


def ffn_label(f, sv):
    if f["relu2"]:
        act = "ReLU² MLP"
    elif f["geglu"]:
        act = "GeGLU"
    elif f["gelu"]:
        act = "GELU MLP"
    else:
        act = "SwiGLU"
    if not f["moe"]:
        ff = sv(f, "ff")
        return f"Feed-forward ({act})" + (f"<br/>d_ff = {ff:,}" if ff else "")
    E, k, sh = sv(f, "E") or f["E"], sv(f, "k") or f["k"], sv(f, "shared")
    lab = "LatentMoE" if f["latentmoe"] else "MoE"
    line = f"{lab} ({act} experts)"
    if E:
        line += f"<br/>{k} of {E:,} routed" if k else f"<br/>{E:,} routed"
        if sh:
            line += f" + {sh} shared"
    if sv(f, "dexp"):
        line += f"<br/>expert width {sv(f, 'dexp'):,}"
    if sv(f, "dlat"):
        line += f"<br/>latent width {sv(f, 'dlat'):,}"
    nd = sv(f, "dense_first")
    if nd:
        ff = sv(f, "ff")
        line += f"<br/>layers 1–{nd}: dense FFN" + (f" ({ff:,})" if ff else "") if nd > 1 else "<br/>layer 1: dense FFN" + (f" ({ff:,})" if ff else "")
    return line


def flowchart(f, m, sv):
    """Mermaid flowchart of the model's layer flow, built from the diagram specs."""
    d, V, L = sv(f, "d"), sv(f, "vocab"), sv(f, "L")
    norm = "LayerNorm" if f["layernorm"] else (f["norm_name"] if f["norm_name"] == "GatedNorm" else "RMSNorm")
    g = ["flowchart TB"]
    emb = "Token embedding" + (f"<br/>{V} × {d:,}" if V and d else "")
    g.append(f'  IN({_q("Tokenized text")}) --> EMB[{_q(emb)}]')
    prev = "EMB"
    if f["learned_abs"]:
        g.append(f'  POS[{_q("Learned position embedding")}] --> EMB')
    if sv(f, "embed_norm", True):
        g.append(f'  EMB --> EN[{_q(("Scaleless " if f["scaleless"] else "") + "RMSNorm")}]')
        prev = "EN"
    if f["ngram"]:
        g.append(f'  NG[{_q("N-gram / Engram lookup<br/>hashed recent tokens")}] -.-> BLK')

    if f["encdec"]:
        g += [f'  {prev} --> ENC[{_q("Causal encoder<br/>SWA + compressed sparse attention, MoE")}]',
              f'  ENC --> KV[{_q("Shared global KV<br/>from final encoder states")}]',
              f'  ENC --> DEC[{_q("Decoder<br/>CSA2 layers reading the shared KV, MoE")}]',
              '  KV -.-> DEC']
        prev = "DEC"
        g.append(f'  BLK[{_q("mHC: 4 residual streams around every sublayer")}] -.-> ENC')
    elif sv(f, "ncp", True):
        g += [f'  {prev} --> ENC[{_q("Token encoder (8 layers)<br/>6 Gated DeltaNet + 2 MLA")}]',
              f'  ENC --> POOL[{_q("Mean pool every 4 tokens → concepts")}]',
              f'  POOL --> PRED[{_q("Concept predictor (16 layers)<br/>12 Gated DeltaNet + 4 MLA")}]',
              f'  PRED --> CB[{_q("32 codebooks → 1 concept vector<br/>shift and repeat 4×")}]',
              f'  CB --> ADD(("⊕"))', '  ENC -. token states .-> ADD',
              f'  ADD --> DEC[{_q("Token decoder (8 layers)<br/>6 Gated DeltaNet + 2 MLA")}]']
        prev = "DEC"
    else:
        reps = f"× {L}" if L else "× L"
        if f["looped"]:
            R = f["loop_R"]
            reps += f", {str(R).replace('-', '–')} passes" if R else ", looped"
        g.append(f'  subgraph BLK[{_q(("Block " if f["looped"] else "Decoder block ") + reps)}]')
        g.append("    direction TB")
        mixes, ffl = mixer_label(f, sv), ffn_label(f, sv)
        if len(mixes) == 1:
            mix = mixes[0][0]
        elif "<br/>local (" in mixes[0][0]:
            base, win = mixes[0][0].rsplit("<br/>local (", 1)
            mix = f"{base}<br/>local ({win.rstrip(')')}) + global layers"
        else:
            mix = " or ".join(lab.split("<br/>")[0] for lab, _ in mixes)
        res = None
        if f["mhc"] and f["ihc"]:
            res = ("iHC read<br/>" + f"{f['mhc_n']} branches → 1", "iHC write<br/>to all branches")
        elif f["mhc"]:
            res = (f"mHC pre<br/>{f['mhc_n'] or 'n'} streams → 1", "mHC post<br/>+ residual")
        elif f["gatedres"]:
            res = (f"GR read<br/>{f['gr_n'] or 4} branches → 1", "GR write")
        elif f["attnres"]:
            res = ("AttnRes: weighted mix<br/>of earlier block outputs", "⊕ add to<br/>block sum")
        add = res[1] if res else "⊕"
        outer = []                      # edges that touch nodes outside the subgraph
        single = ((f["mamba2"] or f["mamba3"]) and ("+" in f["mix"] or sv(f, "nope_attn", True))) or sv(f, "loopcond", True)
        if single:
            kinds = "FFN / Gated DeltaProduct / GQA" if sv(f, "loopcond", True) else (
                "Mamba-2 / attention / " + ("LatentMoE" if f["latentmoe"] else "MoE"))
            g += [f'    N1[{_q(norm + (" + loop conditioning" if sv(f, "loopcond", True) else ""))}] --> S1[{_q("One sublayer per layer:<br/>" + kinds)}]',
                  f'    S1 --> A1{_addnode(add)}',
                  f'    X1[{_q(mix)}] -.- S1', f'    X2[{_q(ffl)}] -.- S1']
            outer += [f"  {prev} --> N1", f"  {prev} -. residual .-> A1"]
            last = "A1"
        elif f["parallel"]:
            g += [f'    N1[{_q(norm)}] --> M1[{_q(mix)}]', f'    N1 --> F1[{_q(ffl)}]',
                  f'    M1 --> A1{_addnode("⊕")}', '    F1 --> A1']
            outer += [f"  {prev} --> N1", f"  {prev} -. residual .-> A1"]
            last = "A1"
        else:
            post = f["norm_name"] == "GeoNorm"
            ngpt = sv(f, "ngpt", True)
            n1 = "" if post or ngpt else norm
            steps1, steps2 = [], []
            if res:
                steps1.append(("R1", res[0]))
                steps2.append(("R2", res[0]))
            if n1:
                steps1.append(("N1", ("Pre-" if f["sandwich"] else "") + n1 + " 1"))
                steps2.append(("N2", ("Pre-" if f["sandwich"] else "") + n1 + " 2"))
            steps1.append(("M1", mixes))
            steps2.append(("F1", ffl))
            if sv(f, "shortconv_out", True):
                steps1.append(("C1", "Short conv (kernel 4)"))
                steps2.append(("C2", "Short conv (kernel 4)"))
            if f["sandwich"]:
                steps1.append(("P1", "Post-" + norm + " 1"))
                steps2.append(("P2", "Post-" + norm + " 2"))
            a1 = "nGPT update<br/>(L2-normalized)" if ngpt else ("gated blend" if sv(f, "gated_blend", True) else add)
            steps1.append(("A1", a1))
            steps2.append(("A2", a1.replace("block sum", "updated sum")))
            if post:
                steps1.append(("G1", "GeoNorm"))
                steps2.append(("G2", "GeoNorm"))

            def chain(steps):
                out, prev_ids = [], []
                for nid, lab in steps:
                    if isinstance(lab, list):       # one or more alternative mixers
                        ids = [nid] if len(lab) == 1 else [f"{nid}{c}" for c in "ab"[:len(lab)]]
                        for k, (txt, note) in enumerate(lab):
                            out.append(f"    {ids[k]}[{_q(txt)}]")
                            for p_ in prev_ids:
                                out.append(f"    {p_} -- {_q(note)} --> {ids[k]}" if note else f"    {p_} --> {ids[k]}")
                        prev_ids = ids
                        continue
                    shape = _addnode(lab) if nid.startswith("A") else f"[{_q(lab)}]"
                    out.append(f"    {nid}{shape}")
                    for p_ in prev_ids:
                        out.append(f"    {p_} --> {nid}")
                    prev_ids = [nid]
                return out
            g += chain(steps1) + chain(steps2)
            g.append(f"    {steps1[-1][0]} --> {steps2[0][0]}")
            g.append(f"    {'G1' if post else 'A1'} -. residual .-> A2")
            first = steps1[0][0] if not isinstance(steps1[0][1], list) else steps1[0][0] + ("a" if len(mixes) > 1 else "")
            outer += [f"  {prev} --> {first}", f"  {prev} -. residual .-> A1"]
            if len(mixes) > 1 and steps1[0][0] == "M1":
                outer.append(f"  {prev} --> M1b")
            if sv(f, "scmoe", True):
                g += [f'    SC[{_q("Shortcut MoE")}]', "    A1 -.-> SC", "    SC -.-> A2"]
            last = "G2" if post else "A2"
        g.append("  end")
        g += outer
        prev = last
    if sv(f, "mhc_streams", True) or sv(f, "ihc_streams", True):
        head = "iHC head" if f["ihc"] else "mHC head"
        g.append(f'  {prev} --> HD[{_q(head + f" ({f[chr(109)+"hc_n"]} → 1)")}]')
        prev = "HD"
    if f["attnres"]:
        g.append(f'  {prev} --> FA[{_q("Final block AttnRes")}]')
        prev = "FA"
    if f["gatedres"]:
        g.append(f'  {prev} --> GRF[{_q("Final GR read")}]')
        prev = "GRF"
    if f["norm_name"] != "GeoNorm":
        g.append(f'  {prev} --> FN[{_q("Final " + norm)}]')
        prev = "FN"
    out_lab = "Linear output layer" + (" (tied to embedding)" if f["tied"] or f["gpt2"] else "")
    if V:
        out_lab += f"<br/>→ {V} logits"
    g.append(f'  {prev} --> OUT[{_q(out_lab)}]')
    prev = "OUT"
    cap = sv(f, "softcap", True)
    if cap:
        g.append(f'  OUT --> CAP[{_q(f"Logit soft-cap ({cap})")}]')
        prev = "CAP"
    g.append(f'  {prev} --> P({_q("softmax → next-token probabilities")})')
    if f["mtp"]:
        g.append(f'  FN -.-> MTP[{_q("MTP / draft head<br/>predicts tokens further ahead")}]' if "FN" in " ".join(g) else
                 f'  OUT -.-> MTP[{_q("MTP / draft head")}]')
    return g
