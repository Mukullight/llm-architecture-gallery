# Scripts

`build.py` turns the downloaded gallery page (`dl/models.json`) and fact-sheet pages (`pages/<slug>.html`) in its own folder into the numbered folders.

`math_overview.py` adds a "Math overview" section to each README: the equations for the embedding, normalization, attention or other token mixer, FFN/MoE, residual stream, layer stack and unembedding. It chooses the components from each folder's `metadata.json`, and fills in each model's own numbers and quirks from `diagram_specs.jsonl`: values read off the architecture diagrams (widths, head counts, experts, sliding window, parallel blocks, shortcut MoE, hyper-connection streams, loops) plus the KV-cache figures from the gallery's memory calculator. Its notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). The section sits between `<!-- math-overview -->` markers, so rerunning `python3 scripts/math_overview.py` replaces it in place. `build.py` runs it at the end.

`build_site.py` builds the GitHub Pages site into `_site/`: `index.html` is a release calendar (2019 block, then 2024, 2025 and 2026 month grids) where each release day links to that architecture's page, and `a/<folder>.html` renders each README (Markdown plus KaTeX for the math overview). The `.github/workflows/pages.yml` workflow runs it on every push to `main` and deploys the result.
