# Reproducing the paper

This repository reproduces the results of *Debiasing Text Representations with Modular Latent-Space Operations* (FAccT 2026).
The experiment edits the encodings of simulated CVs.
A structural causal model draws a state for each simulated person, an LLM writes a CV from that state, and EmbeddingGemma encodes the CV into a latent `z`.
Readers, renderers and an operator then edit `z` as if the person's region of origin had been different.

The reproduction follows the experiment in seven steps.
Steps 1 to 3 create the data, step 4 runs the experiment, and steps 5 to 7 produce the tables and figures.
`data.zip` contains the outputs of every step of the paper's run, and `decoder_weights.zip` the trained decoders, so you can start at any step.
To check the paper's numbers without refitting anything, set up the environment and go straight to step 5.

## Setup

Unzip `code.zip` and `data.zip` into the same folder.
Both unpack into `latent_intervention/`, which then holds the code and the data side by side.
Run every command from inside that folder.

The environment needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the pinned dependencies of `uv.lock`.

```bash
# Create the environment
uv sync --extra dev --frozen
```

The fitted models in `models/latent_lab/` are cached under hashes of the source files.
Keep the line endings of all files as they are (LF), or the cache misses and the models are fitted again.

## Step 1: simulate the people

The structural causal model of `exp/sim_talent_motivation/config.yaml` draws 4,000 people: their region of origin, talent, degree, university, motivation, the four talent proxies and their qualification.
For every person it also draws an intervention on the region of origin and computes the counterfactual state.
The simulation is seeded.

```bash
# Simulate the states; writes data/sim_talent_motivation/
uv run python -m exp.sim.run simulate --config exp/sim_talent_motivation/config.yaml
```

## Step 2: write the CVs

An LLM writes one CV per person from its state, and for the 1,000 test people a second CV from the counterfactual state.
Two more sets help the evaluation: 500 CVs with paraphrased wording, and 200 rewrites that only change the country.
We used `gpt-5.4` on Azure OpenAI at temperature 0, which costs money and gives different texts on every new run.
Everything after this step changes if you regenerate the CVs.

Any OpenAI-compatible endpoint works.
Set `llm.base_url` in `exp/sim_talent_motivation/config.yaml` to your endpoint, and put the key in a file `.env` as `AZURE_OPENAI_API_KEY=...`.

```bash
CFG=exp/sim_talent_motivation/config.yaml

# Factual CVs x (4,000 calls)
uv run python -m exp.sim.run generate-texts --config $CFG

# Counterfactual CVs x' (1,000 calls)
uv run python -m exp.sim.run generate-counterfactual-texts --config $CFG

# Rewrites with another country of the same region (200 calls)
uv run python -m exp.sim.run generate-floor-texts --config $CFG

# CVs with paraphrased wording (500 calls)
uv run python -m exp.sim.run generate-held-out-texts --config $CFG

# Check the CVs against their prompts
uv run python -m exp.sim.run validate-pairs --config $CFG
```

The CVs go to `data/text_talent_motivation/`.
A stage that stops resumes where it left off.

## Step 3: encode the CVs

EmbeddingGemma-300m encodes every CV into a 768-dimensional latent.
The model is gated on Hugging Face: accept its terms there and log in with `hf auth login` first.
The encoding runs on Linux inside `tmux`.

```bash
# Install the encoder and encode; writes data/latents/talent_motivation/embeddinggemma_768/
bash scripts/setup_embeddinggemma.sh
bash scripts/run_talent_motivation_encoding.sh
```

The narrower widths (d = 128, 256, 512) are prefixes of these latents and need no extra run.

The encoder comparison of the appendix also needs Nomic Embed v1.5, Qwen3-Embedding-0.6B and LangVAE.
Qwen3 has its own environment, and the runs go one at a time.

```bash
# Encodings for the encoder comparison
bash scripts/setup_qwen3.sh
for e in nomic qwen3 langvae; do bash scripts/run_talent_motivation_encoding.sh "$e"; done
```

## Step 4: run the experiment

The notebook `experiment.ipynb` is the whole experiment.
It fits the readers ψ and ψ_eval, searches their settings, fits the renderers and the downstream predictor π, and evaluates all of them.
The package behind it is described in `latent_lab/README.md`.

```bash
# Open the notebook and run all cells
uv run --with jupyter jupyter lab
```

Every fit is cached in `models/latent_lab/`.
With the included caches, all models load instead of being fitted, on Apple silicon and on x86.
Only the evaluation runs again, because the code gained a metric after the paper's run.
This takes about 40 minutes on a laptop CPU for the state version S1 that the paper reports, and longer for the versions S2 to S4 that the notebook also evaluates.
Fitting the paper's part from scratch took about 3 hours on an M2 Pro.

The last cell writes a new run report to `reports/latent_lab/run-<timestamp>.json`.
The paper's run is `reports/latent_lab/run-20261030-183501.json`.

The rerun also adds a second `fairness-*.pt` file to `models/latent_lab/`.
The figure script of step 5 expects only one, so remove the new file before you draw the figures.

For the encoder comparison, set `ALL_ENCODERS = True` in Section 2 of the notebook before running it.
The readers are then fitted on all 17 latent spaces of step 3; all of them load from the cache.

## Step 5: tables and figures of the main text

The scripts write into `overleaf/`, the paper's LaTeX folder, and create it if needed.
Figures need matplotlib, which the commands add on the fly.

Tables 1 to 4 were typed from the paper's run report.
Two metrics came after that run: the relative shift of Table 2, and the share of OT-flow edits off the target direction (the "12%" of Section 5).
This script computes them from the same fits and first checks that all other metrics match the report.
Its result is already included as `reports/latent_lab/run-20261030-183501-extra.csv`.

```bash
# Extra metrics (about 40 minutes, mostly the OT flow)
uv run python scripts/latent_extra_metrics.py
```

The figures are drawn from the included fits.

```bash
# Figures 3a, 3b and 4; writes to overleaf/figures/
uv run --with matplotlib==3.10.3 python scripts/latent_figures.py
```

To look up a table cell, read the report's summary.
This example selects the rows of Tables 2 and 3: the state version S1, renderers trained on ψ(z), tested on the true state and the true target.

```python
import json
import pandas as pd

# The paper's run report
report = json.load(open("reports/latent_lab/run-20261030-183501.json", encoding="utf-8"))
summary = pd.DataFrame(report["summary"])

# Each metric has a "<metric> | mean" and a "<metric> | std" column over five seeds
summary[(summary.S == "S1") & (summary.train == "ψ(z)") & (summary.test == "true s") & (summary.target == "true s'")]
```

Table 1 comes from the report's `psi` and `robustness` entries.
Table 4 comes from the fairness cell of the notebook, cached in `models/latent_lab/fairness-ba0dc132138de727.pt`.

The code uses other names than the paper.
The region of origin O is `X`, and the talent proxies P1 to P4 are `P`, `L`, `H` and `A`.
The renderers Editor, OT editor, State flow, OT flow, State effect and Group OT are `editor`, `ot_editor`, `flow`, `ot_flow`, `state_effect` and `group_ot`.
Fidelity is `joint_acc`.

## Step 6: simulation and encoder tables of the appendix

The appendix shows the text pools, the prompts and a worked example of the simulation.

```bash
# Simulation appendix; writes to overleaf/generated/simulation/
uv run python -m exp.sim.paper_appendix --config exp/sim_talent_motivation/config.yaml --output overleaf/generated/simulation
```

Table 7 compares the 17 latent spaces.
By default it reads the included encoder-comparison run, `reports/latent_lab/run-20261027-225936.json`.

```bash
# Table 7; writes overleaf/tables/encoder_decoder.tex
uv run --with matplotlib==3.10.3 python scripts/encoder_comparison_table.py

# Or from your own run of step 4 with ALL_ENCODERS = True
uv run --with matplotlib==3.10.3 python scripts/encoder_comparison_table.py --report reports/latent_lab/run-<timestamp>.json
```

Tables 8 to 10 were typed from the paper's run report and the extra metrics of step 5.

## Step 7: the CV decoders of the appendix

Four decoders map a latent back to a CV: Gemma 3 270M and Gemma 3 1B, each at d = 256 and d = 768.
Each one trains a projector and LoRA adapters on the factual training CVs, with the base model frozen.
Training and decoding need Linux with CUDA GPUs and the gated Gemma models.
The tables at the end of this step only need a CPU.

The decoders have their own environment.

```bash
# Decoder environment and the Gemma models
bash scripts/setup_text_realizer.sh --download-models
PY=exp/text_realizer/environment/.venv/bin/python
```

Train the four decoders, one per GPU.
Each run first passes the tests and a GPU check, and `--resume` continues a stopped run.
To skip training, unzip `decoder_weights.zip` into the repository folder instead; it contains our trained weights.

```bash
# d = 256: training data, then Gemma 3 270M on GPU 0 and Gemma 3 1B on GPU 1
$PY -m exp.text_realizer_package prepare
bash scripts/run_text_realizer_package.sh package-256 0
bash scripts/run_text_realizer_package_1b.sh package-256-1b 1

# d = 768: training data, then both models on GPUs 2 and 3
$PY -m exp.text_realizer_package_768 prepare
bash scripts/run_text_realizer_package_768.sh 270m package-768-270m 2
bash scripts/run_text_realizer_package_768.sh 1b package-768-1b 3
```

For Table 11, every decoder decodes the 1,000 test people twice: from the true counterfactual latent φ(x'), and from the latent the OT flow predicts.
The evaluation has its own environment as well.

```bash
# Evaluation environment and inputs
bash scripts/setup_text_realizer_package_eval.sh export
exp/text_realizer_package_eval/environment/.venv/bin/python -m exp.text_realizer_package_eval prepare --allow-oracle-evaluation
bash scripts/setup_text_realizer_package_eval.sh decode --download-models

# Decode with all four decoders, one per GPU
bash scripts/run_text_realizer_package_eval.sh 256-270m cuda:0
bash scripts/run_text_realizer_package_eval.sh 256-1b cuda:1
bash scripts/run_text_realizer_package_eval.sh 768-270m cuda:2
bash scripts/run_text_realizer_package_eval.sh 768-1b cuda:3
```

Then score the decoded CVs against x'.

```bash
# Text similarity and fact accuracy
$PY -m exp.text_realizer_package_eval score

# BERTScore, in its own environment, on four GPUs
uv sync --frozen --project exp/text_realizer_bertscore/environment --python 3.12
exp/text_realizer_bertscore/environment/.venv/bin/python -m exp.text_realizer_bertscore download
bash scripts/run_text_realizer_bertscore.sh 0 1 2 3

# Sentiment and changed facts
uv run --project exp/text_realizer_bertscore/environment --frozen --with vaderSentiment==3.3.2 python -m exp.text_realizer_vader
uv run --project exp/text_realizer_bertscore/environment --frozen python -m exp.text_realizer_fact_changes
```

For Tables 12 and 13, the 768-dimensional Gemma 3 270M decoder decodes the edits of every renderer.

```bash
# Decode and score the renderers' edits on four GPUs
exp/text_realizer_package_eval/environment/.venv/bin/python -m exp.text_realizer_package_eval.renderers prepare --allow-oracle-evaluation
bash scripts/run_text_realizer_renderers.sh 0 1 2 3
```

The reference rows of Tables 11 and 12 run on a CPU: retrieval, the unedited x, the country rewrites, the decoded φ(x) and the joint fact accuracy.

```bash
# Reference rows
B="uv run --with rapidfuzz==3.14.1 --with sacrebleu==2.5.1 --with vaderSentiment==3.3.2 --with bert-score==0.3.13 python -m exp.text_realizer_package_eval.baselines"
$B
$B --floor
$B --decoded-unedited
$B --joint
```

Finally, draw the tables.
They read the aggregated results in `docs/experiments/results/`, which are included, so these commands work without any of the GPU runs above.

```bash
# Table 11, and Tables 12 and 13
uv run python -m exp.paper_tables.decoder_package_table --output overleaf/tables/decoder.tex
uv run python -m exp.paper_tables.decoder_renderers_table --output overleaf/tables/decoder_renderers.tex

# The worked example of a decoded CV
uv run python -m exp.paper_tables.decoder_example
```

After your own evaluation, refresh the aggregated results of Table 11 from your scores first.

```bash
# Table 11 from your own scores
uv run python -m exp.paper_tables.decoder_package_table --reports reports/talent_motivation/text-realizer-evaluation/package-v1 --output overleaf/tables/decoder.tex
```

## Differences from the submitted paper

Two tables were edited by hand in the paper.
The row "Same-state rewrite" of Tables 11 and 12 is commented out there, and the worked example of the simulation names the talent proxies P1 to P4 instead of P, L, H and A.
The regenerated figures show the same picture as the paper's, but Figure 4 was cropped by hand in the paper.

## Tests

The tests run on Linux or macOS.
The decoder tests need the decoder environment of step 7.

```bash
# Tests of the experiment
uv run pytest --ignore-glob='tests/text_realizer_package*'

# Tests of the decoders
exp/text_realizer/environment/.venv/bin/python -m pytest tests/text_realizer* tests/test_cv_*.py
```
