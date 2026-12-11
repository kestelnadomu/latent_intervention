# Debiasing Text Representations with Modular Latent-Space Operations

Code and data to reproduce the paper (FAccT 2026). **[REPRODUCE.md](REPRODUCE.md)** says how,
in three levels: regenerate every table and figure from the committed results, rerun the
experiment from the committed data, or regenerate the data and the CV decoders themselves.

A modular latent-space operation edits the latent `z = φ(x)` of a frozen text encoder in three
exchangeable steps: a reader ψ reads the structured state `s = ψ(z)`, an operator maps it to a
target state `s'` (for example a causal intervention on the region of origin), and a renderer
writes the target into the latent, `z' = ρ(z; s, s')`. The experiments use simulated CVs: a
structural causal model draws each unit's state, an LLM writes the CV, and EmbeddingGemma encodes
it.

## Layout

| Path | Contents |
| --- | --- |
| `experiment.ipynb` | The whole experiment: readers, renderers, operator, downstream predictor, evaluation |
| `latent_lab/` | The package the notebook drives ([README](latent_lab/README.md)) |
| `scripts/` | Generators of the paper's figures and tables (`*.py`), launchers of the encoding and decoder runs (`*.sh`) |
| `exp/sim/`, `exp/sim_talent/`, `exp/sim_talent_motivation/` | Simulation of the states and LLM generation of the CVs; the paper's configuration is `exp/sim_talent_motivation/config.yaml` |
| `exp/encoding/`, `src/encoder/` | Encoding of the CVs with EmbeddingGemma, Nomic Embed, Qwen3-Embedding and LangVAE |
| `exp/text_realizer*/`, `src/text_realizer/` | The CV decoders of the appendix and their evaluation |
| `exp/paper_tables/` | Generators of the decoder tables of the appendix |
| `configs/` | Configurations of the encoding and decoder runs |
| `data/` | Simulated states (`sim_talent_motivation/`), CVs (`text_talent_motivation/`), the text pools the CVs are built from (`text/`), encodings (`latents/talent_motivation/`) |
| `models/latent_lab/` | The fitted models of the paper's run, which the notebook loads instead of refitting |
| `reports/` | Run reports and records the paper's numbers come from |
| `docs/experiments/results/` | Aggregate decoder results that the decoder tables read |
| `tests/` | Tests |

## Setup

Requires [uv](https://docs.astral.sh/uv/); Python 3.12 and every dependency are pinned in `uv.lock`.

```bash
uv sync --extra dev --frozen
```

## Licence

MIT, see [LICENSE](LICENSE).
<!-- OPEN: licences and terms of the data (CVs, LIBERTy-derived seed statements and templates, LLM outputs, Gemma) -->
