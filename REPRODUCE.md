# Reproducing the paper

How to reproduce the results of *Debiasing Text Representations with Modular Latent-Space
Operations* (FAccT 2026) from this repository.

There are three levels. Each one starts from what the previous one produces:

| Level | What it reproduces | Needs | Time |
| --- | --- | --- | --- |
| [1. Regenerate the outputs](#1-regenerate-the-papers-outputs) | Every table, figure and number in the paper, from the committed run reports and fitted models | CPU | about 1 hour, mostly one script |
| [2. Rerun the experiment](#2-rerun-the-experiment) | The run reports, from the committed data and encodings | CPU | with the committed fits, mostly evaluation (about 40 minutes for the paper's state version); several hours if everything is refitted |
| [3. Regenerate the data and the decoders](#3-regenerate-the-data-and-the-decoders) | The simulated states, the CVs, their encodings and the CV decoders | LLM API access (billed), the gated Gemma models, GPUs for the decoders | see below |

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and every dependency are pinned in
`uv.lock`. Unzip `latent_intervention_code.zip` and `latent_intervention_data.zip` into the same
folder, or clone the repository. Both zips unpack into `latent_intervention/`. The code zip holds
the code, configurations and tests. The data zip (about 1.6 GB) holds `data/` (the simulated
states, the CVs and their encodings), `models/latent_lab/` (the fitted models), `reports/` (the
run reports and records) and `docs/experiments/results/`. Run all commands from the repository
root:

```bash
uv sync --extra dev --frozen
```

**Tests** (Linux or macOS; a few modules use `fcntl`). The decoder tests need the decoder's own
environment (step 5 of level 3):

```bash
uv run pytest --ignore-glob='tests/text_realizer_package*'
exp/text_realizer/environment/.venv/bin/python -m pytest tests/text_realizer* tests/test_cv_*.py
```

**Line endings.** The fitted models are cached under keys that hash the bytes of the
`latent_lab` sources. The simulation's provenance file also holds hashes of the simulated CSVs.
Every text file therefore has LF line endings: the zip holds them that way, and in a git clone
`.gitattributes` checks them out so, Windows included. Do not convert them. If you see cache
misses or a "simulation_info.json is incompatible" error after a git checkout, check that
`git ls-files --eol latent_lab` shows `w/lf` throughout.

matplotlib is not in the lock file. The figure scripts add it with
`uv run --with matplotlib==3.10.3`.

## 1. Regenerate the paper's outputs

None of these steps fits a model. The scripts write into `overleaf/`, the paper's LaTeX tree,
which is not part of this repository, and create the directories they need.

### Main text

Tables 1–4 were typed from the run report
[`reports/latent_lab/run-20261030-183501.json`](reports/latent_lab/run-20261030-183501.json), the
report the notebook [`experiment.ipynb`](experiment.ipynb) wrote for the paper's run. That report
predates two of the metrics. [`scripts/latent_extra_metrics.py`](scripts/latent_extra_metrics.py)
computes them, together with one number in the text, from the same fits.

| In the paper | Source |
| --- | --- |
| Table 1, reader accuracy | report: `psi` (d = 768), `robustness` (held-out wording) |
| Table 2, renderers in isolation | report: `summary`, rows `S1`, trained on `ψ(z)`, tested on `true s`, target `true s'`; the shift column is `relative_shift` in the extra metrics |
| Table 3, estimation gap | report: `summary`, rows `S1` |
| Table 4, counterfactual fairness | the notebook's fairness cell (Section 7 of the notebook), cached in `models/latent_lab/fairness-ba0dc132138de727.pt` |
| Figure 3 (a), (b); Figure 4 | `scripts/latent_figures.py`, below |
| Section 5: "0.86 vs. 0.43" and "12 %" | extra metrics: `relative_shift` of OT flow and editor (Table 2's rows); `off_direction_share` of OT flow |

The extra metrics are already committed as
[`reports/latent_lab/run-20261030-183501-extra.csv`](reports/latent_lab/run-20261030-183501-extra.csv).
To recompute them:

```bash
uv run python scripts/latent_extra_metrics.py   # about 40 minutes on a laptop CPU, mostly the OT flow
```

The script runs the notebook's cells up to the evaluation. Every fit loads from
`models/latent_lab`, and it stops at a cache miss rather than refit. It then evaluates the main state
version S1. Before writing anything, it checks that every metric the report also holds comes out
the same (in our run they agreed to within 1.2e-6).

Figures 3 and 4:

```bash
uv run --with matplotlib==3.10.3 python scripts/latent_figures.py
```

This writes `latent_tradeoff.pdf` (Figure 3a), `latent_triangle.pdf` (Figure 3b) and
`latent_downstream_hist.pdf` (Figure 4) to `overleaf/figures/`. It also writes
`latent_gap.pdf` and `latent_downstream.pdf`, which the paper does not use. The script recomputes
the edits from the committed fits. It stops if its gap closed differs from the report's, or if
its region means differ from the cached fairness evaluation.

To read a report row in Python:

```python
import json
import pandas as pd

report = json.load(open("reports/latent_lab/run-20261030-183501.json", encoding="utf-8"))
summary = pd.DataFrame(report["summary"])
summary[(summary.S == "S1") & (summary.train == "ψ(z)") & (summary.test == "true s") & (summary.target == "true s'")]
```

Each metric has a `<metric> | mean` and a `<metric> | std` column, taken over the five seeds.
The paper reports accuracies in percent.

### Appendix

| In the paper | Command | Reads |
| --- | --- | --- |
| Simulation: pools, prompts, worked example | `uv run python -m exp.sim.paper_appendix --config exp/sim_talent_motivation/config.yaml --output overleaf/generated/simulation` | the simulation config, data and text pools |
| Encoder: Table 7 | `uv run --with matplotlib==3.10.3 python scripts/encoder_comparison_table.py` | `reports/latent_lab/run-20261027-225936.json` (the 17-space encoder comparison) |
| Latent operation results: Tables 8–10 | typed from the run report (`robustness`, `search`, `summary`); Table 10's shift and Cramér's V columns from the extra metrics | |
| Decoder: Table 11 | `uv run python -m exp.paper_tables.decoder_package_table --output overleaf/tables/decoder.tex` | `docs/experiments/results/decoder_package_*_v1.json` |
| Decoder: Tables 12 and 13 | `uv run python -m exp.paper_tables.decoder_renderers_table --output overleaf/tables/decoder_renderers.tex` | the same |
| Decoder: worked example | `uv run python -m exp.paper_tables.decoder_example` | `reports/talent_motivation/text-realizer-evaluation/package-v1/scores/comparisons.jsonl` |

The encoder script writes Table 7 to `overleaf/tables/encoder_decoder.tex`. It also writes
`overleaf/figures/encoder_comparison.pdf`, which the submitted paper does not include. It also writes a Markdown/CSV record of the table to
`reports/latent_lab/encoder-comparison-20261027/`.

The decoder generators use only the standard library. Their tests:

```bash
uv run pytest tests/test_decoder_example.py tests/test_decoder_package_table.py
```

### Known differences from the submitted paper

- **Edited by hand in the paper:**
  - The noise-floor row ("Same-state rewrite") that the decoder generators write into Tables 11 and 12 is commented out in the paper.
  - The talent proxies P, L, H, A of `generated/simulation/example_variables.tex` are named P₁–P₄ in the paper.
- **Figures:** the regenerated PDFs draw the same picture as the paper's; we compared them pixel by pixel. Their bytes differ in the embedded font subsets. In the paper, Figure 4 (`latent_downstream_hist.pdf`) was cropped by hand to a margin 0.09 in narrower on each side.

### Names in the code

| Paper | Code |
| --- | --- |
| region of origin O | `X` |
| talent proxies P₁–P₄ | `P`, `L`, `H`, `A` |
| reader ψ, judge ψ_eval, downstream predictor π | `psi`, `judge`, `pi` |
| state s = (O, T, D, U) | state version `S1` |
| Editor, OT editor, State flow, OT flow, State effect, Group OT | `editor`, `ot_editor`, `flow`, `ot_flow`, `state_effect`, `group_ot` |
| fidelity, gap closed, energy distance, relative shift | `joint_acc`, `gap_closed`, `energy`, `relative_shift` |

## 2. Rerun the experiment

[`experiment.ipynb`](experiment.ipynb) is the whole experiment, driving the `latent_lab` package
(see [`latent_lab/README.md`](latent_lab/README.md)). Run all cells, for example in

```bash
uv run --with jupyter jupyter lab
```

Every fit goes through `latent_lab.cache.cached`. If `models/latent_lab` holds a fit under the same
key, the notebook loads it; otherwise it fits the model and saves it. The key hashes the bytes of
the `latent_lab` sources, the code of the notebook function that fits the model, and its inputs.
Editing either refits whatever depends on it. The last cell writes a new run report,
`reports/latent_lab/run-<timestamp>.json`.

- **With the committed fits:** every reader, the grid search, every renderer and π load from the
  cache, on Apple silicon and on x86 alike. The narrower EmbeddingGemma widths (d = 128, 256, 512)
  are renormalized prefixes whose floats differ between the two platforms in the last bits, so the
  cache holds their readers for both.
- **Recomputed:** the evaluation (Section 7 of the notebook) and the fairness evaluation are not in
  the cache under their current keys, because `latent_lab`'s evaluation gained the relative shift
  after the paper's run. A rerun computes them again, mostly the evaluation: about 40 minutes on a
  laptop CPU for S1, the state version the paper reports. The notebook also evaluates the state
  versions S2–S4, which the paper does not report; their fits are committed too.
- **Second fairness file:** the fairness evaluation then adds a second `fairness-*.pt` to
  `models/latent_lab`. `scripts/latent_figures.py` expects exactly one, so run it before the rerun
  or remove the new file afterwards.
- **Refitting everything:** for the paper's part (readers, grid search, the 60 renderers of S1, and
  their evaluation) this took about 3 hours on the M2 Pro (Appendix "Compute and Wall-Clock Time").
  S2–S4 add 90 more renderers.

### Encoder comparison (Table 7)

Set `ALL_ENCODERS = True` in Section 2 of the notebook. ψ and ψ_eval are then fitted on all 17
latent spaces: Nomic Embed v1.5 (d = 64–768), Qwen3-Embedding-0.6B (32–1024), EmbeddingGemma-300m
(128–768) and LangVAE (128). All 102 readers load from the cache. In our check, Section 3 then
reproduced the reader table of
[`reports/latent_lab/run-20261027-225936.json`](reports/latent_lab/run-20261027-225936.json) to
within 3e-7. Table 7 is made from the new report with

```bash
uv run --with matplotlib==3.10.3 python scripts/encoder_comparison_table.py --report reports/latent_lab/run-<timestamp>.json
```

How that comparison was run on our cluster is recorded in
`reports/latent_lab/encoder-comparison-20261027/`.

## 3. Regenerate the data and the decoders

The committed data are the ones the paper used. Regenerating the texts calls an LLM and gives
different texts, and everything downstream then changes.

1. **Simulated states** (free, seeded):
   `uv run python -m exp.sim.run simulate --config exp/sim_talent_motivation/config.yaml`.
   This writes `data/sim_talent_motivation/`.
2. **CVs** (billed LLM calls at temperature 0, on an Azure OpenAI deployment of `gpt-5.4`). Set
   `llm.base_url` in `exp/sim_talent_motivation/config.yaml` to your endpoint (any
   OpenAI-compatible one works; the deployment name is the `model` in the prompt YAMLs), and put
   the key in an ignored `.env` file as `AZURE_OPENAI_API_KEY=...`. The template and persona pools
   in `data/text/` are reused, not generated again.

   ```bash
   CFG=exp/sim_talent_motivation/config.yaml
   uv run python -m exp.sim.run generate-texts --config $CFG                 # x, 4,000 calls
   uv run python -m exp.sim.run generate-counterfactual-texts --config $CFG  # x', 1,000 calls
   uv run python -m exp.sim.run generate-floor-texts --config $CFG           # noise floor, 200 calls
   uv run python -m exp.sim.run generate-held-out-texts --config $CFG        # held-out wording, 500 calls
   uv run python -m exp.sim.run validate-pairs --config $CFG                 # coverage and grounding
   ```

   The output is `data/text_talent_motivation/`. A stage that stops resumes from the next ID.
3. **Encodings** with EmbeddingGemma-300m at d = 768 (Linux with tmux). The model is gated: accept
   its Gemma terms on Hugging Face and log in with `hf auth login` first.

   ```bash
   bash scripts/setup_embeddinggemma.sh
   bash scripts/run_talent_motivation_encoding.sh
   ```

   This writes `data/latents/talent_motivation/embeddinggemma_768/` with hashes of its inputs and
   outputs. `latent_lab.Encoder` derives the narrower widths from it.
4. **Encodings of the encoder comparison** with Nomic Embed v1.5, Qwen3-Embedding-0.6B and LangVAE
   (Linux with tmux; Qwen3 runs in its own environment, `bash scripts/setup_qwen3.sh`):

   ```bash
   for e in nomic qwen3 langvae; do bash scripts/run_talent_motivation_encoding.sh "$e"; done
   ```

   One run at a time. Each run validates its inputs, checks the model on a few texts, then
   encodes inside the tmux session `encode-talent-motivation` and logs to
   `reports/talent_motivation/encoding/<run>/run.log`. This writes
   `data/latents/talent_motivation/{nomic_768,qwen3_1024,langvae}/`; the records of our runs are
   in `reports/talent_motivation/encoding/`.
5. **CV decoders** (Appendix "Decoder"; Linux with CUDA GPUs). Four decoders map a latent back to a
   CV: Gemma 3 270M and Gemma 3 1B (gated, like EmbeddingGemma) at d = 256 and d = 768. Each trains
   a projector and LoRA adapters on the factual CVs of the training pool; the base model stays
   frozen. The code is in `exp/text_realizer*` and `src/text_realizer`, with its own pinned
   environment in `exp/text_realizer/environment/`. Every run first passes the CPU tests, then a
   GPU preflight, and can be resumed with `--resume`.

   ```bash
   bash scripts/setup_text_realizer.sh --download-models   # environment and the gated Gemma models
   PY=exp/text_realizer/environment/.venv/bin/python
   $PY -m exp.text_realizer_package prepare                # d = 256 training data
   bash scripts/run_text_realizer_package.sh package-256 0            # Gemma 3 270M, GPU 0
   bash scripts/run_text_realizer_package_1b.sh package-256-1b 1      # Gemma 3 1B, GPU 1
   $PY -m exp.text_realizer_package_768 prepare            # d = 768 training data
   bash scripts/run_text_realizer_package_768.sh 270m package-768-270m 2
   bash scripts/run_text_realizer_package_768.sh 1b package-768-1b 3
   ```

   Our training records are in `reports/talent_motivation/embeddinggemma_*/text-realizer*/package-*/`.
   The trained weights land in `models/talent_motivation/embeddinggemma_*/text-realizer*/<run>/inference/`.
   Ours (projector and LoRA, 47–111 MB each) are in `decoder_weights.zip`, published with this
   archive. To evaluate them without training, unzip it in the repository root; that puts them at
   the paths `configs/text_realizer_package_eval.yaml` names. They are Gemma model derivatives:
   see `models/talent_motivation/NOTICE.md` in that zip.

   **Table 11 (package-v1):** decode the 1,000 test units from the oracle φ(x') and from the
   predicted (OT flow) latents, then score them.

   ```bash
   bash scripts/setup_text_realizer_package_eval.sh export
   exp/text_realizer_package_eval/environment/.venv/bin/python \
     -m exp.text_realizer_package_eval prepare --allow-oracle-evaluation
   bash scripts/setup_text_realizer_package_eval.sh decode --download-models
   bash scripts/run_text_realizer_package_eval.sh 256-270m cuda:0   # one decoder per GPU
   bash scripts/run_text_realizer_package_eval.sh 256-1b   cuda:1
   bash scripts/run_text_realizer_package_eval.sh 768-270m cuda:2
   bash scripts/run_text_realizer_package_eval.sh 768-1b   cuda:3
   $PY -m exp.text_realizer_package_eval score               # text similarity and fact accuracy
   uv sync --frozen --project exp/text_realizer_bertscore/environment --python 3.12
   exp/text_realizer_bertscore/environment/.venv/bin/python -m exp.text_realizer_bertscore download
   bash scripts/run_text_realizer_bertscore.sh 0 1 2 3       # BERTScore (RoBERTa-large)
   uv run --project exp/text_realizer_bertscore/environment --frozen \
     --with vaderSentiment==3.3.2 python -m exp.text_realizer_vader
   uv run --project exp/text_realizer_bertscore/environment --frozen \
     python -m exp.text_realizer_fact_changes
   python -m exp.paper_tables.decoder_package_table \
     --reports reports/talent_motivation/text-realizer-evaluation/package-v1 \
     --output overleaf/tables/decoder.tex                     # refreshes docs/experiments/results/decoder_package_v1.json
   ```

   **Tables 12 and 13 (renderers-v1):** decode the renderers' edits with the 768-D Gemma 3 270M
   decoder, then score them. This writes `docs/experiments/results/decoder_package_renderers_v1.json`.

   ```bash
   exp/text_realizer_package_eval/environment/.venv/bin/python \
     -m exp.text_realizer_package_eval.renderers prepare --allow-oracle-evaluation
   bash scripts/run_text_realizer_renderers.sh 0 1 2 3       # four GPUs, then scoring on the first
   ```

   **Reference rows** of Tables 11 and 12 (retrieval, the unedited x, the noise floor, the decoded
   φ(x), and the joint fact accuracy), on CPU, after both evaluations:

   ```bash
   B="uv run --with rapidfuzz==3.14.1 --with sacrebleu==2.5.1 --with vaderSentiment==3.3.2 --with bert-score==0.3.13 python -m exp.text_realizer_package_eval.baselines"
   $B; $B --floor; $B --decoded-unedited; $B --joint
   ```

   The CV outputs and scores of our evaluations are in
   `reports/talent_motivation/text-realizer-evaluation/`.

<!-- OPEN: licences and terms (code, CVs, LIBERTy-derived seed statements and templates, LLM outputs, Gemma) -->
