# Debiasing Text Representations with Modular Latent-Space Operations

This repository contains the code and data of the paper (FAccT 2026).
[REPRODUCE.md](REPRODUCE.md) leads through the reproduction step by step, from simulating the data to drawing every table and figure.

A modular latent-space operation edits the latent `z = φ(x)` of a frozen text encoder in three exchangeable steps.
A reader ψ reads the structured state `s = ψ(z)` from the latent.
An operator maps that state to a target state `s'`, for example by a causal intervention on the region of origin.
A renderer then writes the target into the latent, `z' = ρ(z; s, s')`.

The experiments use simulated CVs.
A structural causal model draws the state of each simulated person, an LLM writes a CV from it, and EmbeddingGemma encodes the CV.

## Where things are

`code.zip` holds the code, in the order the experiment uses it:

- Data generation
  - `exp/sim/`, `exp/sim_talent/`, `exp/sim_talent_motivation/`: simulation of the people and generation of their CVs
  - `exp/sim_talent_motivation/config.yaml`: the paper's configuration
- Encoding
  - `exp/encoding/`, `src/encoder/`: encoding of the CVs
  - `configs/`: configurations of the encoding and decoder runs
- Experiment
  - `experiment.ipynb`: the whole experiment
  - `latent_lab/`: the package the notebook drives, with its own [README](latent_lab/README.md)
- Decoders of the appendix
  - `exp/text_realizer*/`, `src/text_realizer/`: training and evaluation of the CV decoders
- Tables and figures
  - `scripts/`: the scripts that draw the paper's tables and figures, and the shell scripts that launch the encoding and decoder runs
  - `exp/paper_tables/`: the decoder tables of the appendix
- `tests/`: the tests

`data.zip` holds the outputs of the paper's run:

- `data/`
  - `sim_talent_motivation/`: the simulated states
  - `text_talent_motivation/`: the CVs
  - `text/`: the text pools the CVs are built from
  - `latents/talent_motivation/`: the encodings
- `models/latent_lab/`: the fitted models, which the notebook loads instead of fitting them again
- `reports/`: the run reports the paper's numbers come from
- `docs/experiments/results/`: the aggregated decoder results

## Setup

The environment needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the pinned dependencies of `uv.lock`.

```bash
# Create the environment
uv sync --extra dev --frozen
```

## Licence

The code is under the MIT licence, see [LICENSE](LICENSE).
The data are under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).
They include the simulated states, the CVs and the text pools they are built from, the encodings, the fitted models and the run reports.

Two parts are excluded from these licences:

- The 8 seed statements in `exp/sim/seed_statements.yaml` are personal statements published on universitycompare.com, each quoted with its source link. The text pools were generated from them.
- The trained CV decoders in `decoder_weights.zip` are derivatives of Gemma and are subject to the Gemma Terms of Use. See `models/talent_motivation/NOTICE.md` in that zip.
