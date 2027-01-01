# Scripts

`build.py` turns the downloaded gallery page (`dl/models.json`) and fact-sheet pages (`pages/<slug>.html`) in its own folder into the numbered folders.

`math_overview.py` adds a "Math overview" section to each README: the equations for the embedding, normalization, attention or other token mixer, FFN/MoE, residual stream, layer stack and unembedding. It chooses the components from each folder's `metadata.json`, and its notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). The section sits between `<!-- math-overview -->` markers, so rerunning `python3 scripts/math_overview.py` replaces it in place. `build.py` runs it at the end.
