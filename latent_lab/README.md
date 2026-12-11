# latent_lab

latent_lab is the package behind the experiment of the paper.
It implements modular latent operations (MLO), which change what the latent `z = φ(x)` of a frozen text encoder says about a structured state.
An MLO does this in three exchangeable steps.
A reader ψ reads the state `s = ψ(z)` from the latent, an operator ω_S maps it to a target state `s' = ω_S(s)`, and a renderer ρ writes the target into the latent, `z' = ρ(z; s, s')`.

The package is meant to be driven from one notebook, [experiment.ipynb](../experiment.ipynb) in the repository root.
This README first walks through one MLO in the order the notebook runs it.
It then describes how each reader and renderer is built and trained.

## Setup

Open the notebook in Jupyter, or in VS Code with `.venv` as the kernel.

```bash
# Open the notebook
uv run --with jupyter jupyter lab
```

The notebook caches every fitted model and result in `models/latent_lab/`, through `cached(name, lambda: ...)` from `latent_lab.cache`.
A cached result is reloaded as long as latent_lab's code, the cached function and the notebook variables it reads are unchanged.
Otherwise it is computed again.
Delete the folder to start from scratch.

## Step 1: load the encodings

The encoder φ is not run here.
The CVs were encoded beforehand (by the code in `exp/encoding/`), and `Encoder` loads the cached encodings.

```python
from latent_lab import Encoder

# EmbeddingGemma at full width, on the CVs of the paper
latents = Encoder("embeddinggemma", 768).latents("talent_motivation")

# The latents of the factual CVs x, and of the counterfactual CVs x' where they exist
z = latents.factual(ids)
z_target = latents.counterfactual(test_ids)
```

Encodings are included for four encoders: EmbeddingGemma (d = 768), Nomic Embed (768), Qwen3-Embedding (1024) and LangVAE (128).
A narrower width is the renormalized prefix of the full one (Matryoshka), so `Encoder("embeddinggemma", 256)` needs no extra encoding.

The states come as a plain table, which the notebook loads with `pd.read_csv`.
Any table of discrete states, with levels 0 to k−1 and indexed by unit id, works.
In pandas, use `df["T"]` for the talent column, since `df.T` is the transpose.

## Step 2: read the state

A `Reader` predicts the state columns from the latent, with one output head per column.
With `hidden=0` it is a linear probe, otherwise an MLP with that many hidden layers.

```python
from latent_lab import Reader

# ψ: an MLP reader of region, talent, degree and university
reader = Reader(["X", "T", "D", "U"], hidden=2).fit(z, states)
reader.predict(z)
```

When a renderer is trained on the states ψ reads, these readings should come from a reader that has not seen the unit.
`cross_fit` does this: it reads each fold with a reader fitted on the other folds.
`mean_predict` averages the predictions of several readers, and `mean_sample` draws from their average.
`state_metrics` reports the accuracy, NLL and calibration error (ECE) of the readings.

## Step 3: choose the operator

An operator is any function that takes a table of states and returns a table of target states.
The causal operators of the paper come from `LinearSCM`, the data-generating model of the simulation.

```python
from latent_lab import LinearSCM

# The structural causal model; print(scm) shows its equations
scm = LinearSCM(levels, parents, noise)

# do(X = 3), and its path-specific version that keeps D's dependence on the observed X
operator = scm.do(X=3)
operator_path = scm.do(X=3, blocked={"D": ["X"]})
```

Each non-root node is `clip(round(Σ w · parent + ε), 0, k − 1)` with `ε ~ N(μ, σ)`.
`do()` draws each node's noise from the truncated normal that is consistent with its observed level.
It then sets the intervened values and recomputes their descendants with that noise.
`blocked` lets a node keep reading a parent's observed value, which gives path-specific effects.

## Step 4: fit the renderer

A renderer is fitted on observed latents and their states, and then moves a latent from a source state to a target state.

```python
from latent_lab import FlowRenderer

# ρ, trained on the states that ψ reads
renderer = FlowRenderer(["X", "T", "D", "U"]).fit(z, states_read)
```

The package has eight renderers in three families:

- Renderers that keep a residual: they infer what the state does not explain, and render it again under the target.
  - `FlowRenderer`, a conditional normalizing flow
  - `OTFlowRenderer`, a flow matched by optimal transport
- Minimal edits: they move `z` until a critic reads the target.
  - `EditorRenderer`
  - `OTEditorRenderer`, the same with a convex potential
- Closed-form baselines: `StateEffectRenderer`, `GroupOTRenderer`, `ConstantRenderer` and `IdentityRenderer`

A new renderer subclasses `Renderer` and implements `_fit` and `_render`.

## Step 5: run and evaluate the MLO

`Pipeline` chains the three pieces.
It reads the state of each unit, applies the operator and renders the target.

```python
from latent_lab import Pipeline

# The MLO ω_Z: z' = ρ(z; ψ(z), ω_S(ψ(z)))
result = Pipeline(reader, operator, renderer)(z_test)
result.z_prime, result.s, result.s_prime
```

With `reader=None`, the pipeline uses the true source states passed to it, so that only the renderer can err.

`evaluate` compares the edited latents with the target latents φ(x'), the encodings of real CVs with the target state.
It reports three kinds of metrics:

- fidelity: how often an independent reader (the judge ψ_eval) reads the target state from z'
- latent distances: how much of the gap to φ(x') the edit closes, how far it moves z, and the energy distance between the edited and the target latents
- downstream: the accuracy of a predictor π on z', and the gap in its predictions between groups
`evaluate_samples` does the same for K sampled edits per unit.

## How the models are built

All models are fitted on observed pairs `(z, s)` only, never on edited latents.
Every network except the reader sees the latents standardized per coordinate.
Every renderer except `ConstantRenderer` returns `z` unchanged where `s' = s`.
The defaults below are the constructor defaults; the notebook overrides a few, as noted.

### Reader

The reader is a shared trunk with one head per column.
The trunk is `hidden` times [Linear(width) → GELU → Dropout], and each head is a linear layer that gives the logits of its column.
A softmax per column gives the probabilities, and the joint probability of a state is their product.

The heads are conditionally independent, ψ(s | z) = ∏ ψ(s_c | z).
So a subset of columns is read by dropping heads, and the joint over all states is one outer product.
A linear probe (`hidden=0`) puts the heads directly on z, which the guard of a `StateEffectRenderer` requires.
The notebook uses `hidden=2` for ψ, for the judge ψ_eval and for the downstream predictor π.

GELU is a smooth ReLU.
Against ReLU (`activation="relu"`, 5 seeds, d = 256) it lowers the joint NLL by 0.029 ± 0.014 and every per-variable NLL, at +0.010 joint accuracy.

The loss is the mean cross-entropy over the columns.
Training keeps the epoch with the lowest joint NLL on a held-out `validation` share, halves the learning rate after 10 epochs without improvement, and stops after `patience` epochs.
It uses its own random generator, so fitting leaves the global one alone.
The defaults are `width=256`, `dropout=0.1`, `epochs=300`, `lr=1e-3`, `weight_decay=1e-4`, `batch_size=64`, `validation=0.2` and `patience=30`.

### FlowRenderer

The `FlowRenderer` is a conditional RealNVP.
It maps a latent under its state `s` to a residual `u ~ N(0, I)`, and maps the same `u` back under the target `s'`:

- standardize z
- run the coupling blocks in reverse under the state code c(s), which gives u
- run them forward under c(s')
- unstandardize, which gives z'

The state code c(s) embeds each column in 16 dimensions and passes the result through Linear(64) → SiLU → Linear(64).
One code is shared by all blocks, which gives the state far more weight than a one-hot appended to d inputs would.

Each coupling block permutes the coordinates by a fixed random permutation and splits them by parity.
The kept half and the code pass through Linear(136) → SiLU → Linear(136) → SiLU → Linear(2 · d/2), which gives a log-scale and a shift for the changed half, x · exp(scale) + shift.
The log-scale is bounded to [−2, 2] by 2·tanh(·/2), which keeps the likelihood and the inverse stable.
The permutation of the second block is built so that every coordinate is transformed at least once.
The last layers start at zero, so the untrained flow is the identity.

The flow is fitted by maximum likelihood of p(z | s), with AdamW (`lr=1e-3`, weight decay 1e-5), batch size 64 and gradient clipping at 5.
A `validation` share selects the epoch with the lowest objective per coordinate, the learning rate halves after 10 epochs without improvement, and training stops after `patience` epochs.

In high dimensions, maximum likelihood alone barely uses the state.
log p(z | s) = log p(z) + log p(s | z) − log p(s), and only the middle term depends on s.
That term is at most H(S) nats (log 108 ≈ 4.7), while the NLL grows with d, so the flow hardly moves z.

`fidelity=λ` (default 0) therefore adds a classification term, and the objective becomes NLL / d + λ · CE.
The CE is that of the flow's own Bayes classifier, p(s | z) ∝ p(z | s) π(s), with π the add-one smoothed state frequencies of the training units.
It picks the true state against every state that differs from it in one column: 10 candidates for {X, T, D, U}, so 10 flow passes per batch.
For EmbeddingGemma at d = 768 (seed 0, fitted on pool folds 1 to 4), λ = 0.1 to 0.3 nearly triples the fidelity in the search (from 0.27 to 0.72–0.77), with slightly better realism and an unchanged `acc_M`.
At λ ≥ 1 the CE term overfits: validation is best after a few epochs, and early stopping keeps a flow that is close to the identity.
The notebook searches λ in {0, 0.1, 0.3}.

The defaults are `blocks=8`, `hidden=136`, `condition=64`, `embed=16`, `epochs=500`, `batch_size=64`, `validation=0.2` and `patience=30`.
They were selected for EmbeddingGemma at d = 256 by a search over learning rate and width, and give 648k parameters there.
SiLU keeps the scale, shift and log-determinant smooth in the input; it was not compared against ReLU.
One known limit remains: the best validation likelihood comes early (about epoch 12), and with fewer training units the flow uses s less.

### OTFlowRenderer

The `OTFlowRenderer` also keeps a residual, but through a velocity field v(x, t; s) that is shared by all states.
It integrates from the latent back to a reference point, and forward again under the target:

- standardize z
- integrate from t = 1 to t = 0 under v(·, t; s), which gives the reference point u
- integrate from t = 0 to t = 1 under v(·, t; s')
- unstandardize, which gives z'

The velocity field takes x, a learned 16-dimensional embedding per column of s, and sin/cos of 8 frequencies of t.
It passes them through Linear(512) → SiLU → Linear(512) → SiLU → Linear(d), with the last layer starting at zero, so the untrained flow is the identity.
SiLU keeps the field smooth, so RK4 keeps its fourth-order accuracy, where ReLU kinks would need many more steps.

The field is trained by flow matching.
Each batch draws a state by its frequency, a batch of its latents (smoothed with N(0, 0.01²) noise) and as many N(0, I) reference points.
An entropic OT plan (Sinkhorn, ε = 0.05, cost |x − y|² / d) pairs them, and v is regressed on the straight path from each reference point to its partner.
Latents are never paired across states.

A `validation` share gets one fixed paired batch per state, weighted by its frequency.
Training keeps the epoch with the lowest flow-matching loss on it and stops after `patience` epochs without improvement.
The ODE is solved with RK4, doubling the steps from 64 up to 256 until two solutions agree to 1e-4; otherwise it raises an error.
The defaults are `hidden=512`, `epochs=100`, `lr=3e-4`, `batch_size=64`, `smoothing_std=0.01`, `validation=0.2` and `patience=30`, with no learning-rate schedule or gradient clipping.

### EditorRenderer

The minimal editors do not infer a residual.
They move `z` towards the target until a critic reads it.
Both are trained on random targets `s' ~ Uniform(S)`, so no operator appears in training.

The `EditorRenderer` standardizes z to x and computes an edit Δ from [x, onehot(s')] with Linear(512) → SiLU → Linear(d).
The edited latent is x' = x + Δ, unstandardized to z'.
The last layer starts at zero, so training starts from the identity.

The critic is a `Reader` (`hidden=1`), fitted on the training rows and their states and then frozen.
The editor minimizes CE(critic(z'), s') + 0.1 · mean (x' − x)².
The first term makes the critic read `s'`, and the second keeps the edit small.
With ψ(z) as training states, the critic learns ψ's readings.

A `validation` share with fixed random targets scores each epoch by the same loss.
Training keeps the best epoch and stops after `patience` epochs without improvement.
The defaults are `proximity=0.1`, `hidden=512`, `critic_hidden=1`, `epochs=200`, `lr=1e-3`, `batch_size=256`, `validation=0.2` and `patience=30`.
One known limit: the editor beats the critic off the data manifold, so the critic reads z' better than real latents.

### OTEditorRenderer

The `OTEditorRenderer` replaces the editor's network by the gradient of a convex potential, x' = ∇ₓΦ(x; s').
The potential is built in three layers from the standardized x and a 16-dimensional embedding e per column of s':

- h₁ = softplus(Linear(512)([x, e]))
- h₂ = softplus(h₁ · softplus(W) + Linear(512)([x, e])), so the weights on h₁ are non-negative
- Φ = ⟨h₂, softplus(w)⟩ + ⟨a, x⟩ + ½ Σ (softplus(q) + 1e-3) x²

The edit x' = ∇ₓΦ is computed by autograd.
Φ is convex in x for each fixed target, because the hidden path has non-negative weights and convex, non-decreasing activations.
So x' = ∇ₓΦ is a quadratic-cost transport map onto its own output distribution.
That does not say whether it is the right edit for a given unit.

softplus is used instead of ReLU because convexity needs a convex, non-decreasing activation, and a smooth one keeps x ↦ ∇Φ continuous.
The learnable diagonal quadratic (with a floor of 1e-3) lets the map contract, and at initialization ∇Φ ≈ x.
Training and defaults are those of the `EditorRenderer`.
It learns more slowly from its near-identity start, so its unit test uses `lr=1e-2`.

### Closed-form renderers

The four closed-form renderers are baselines that need no training.

The `StateEffectRenderer` fits a ridge regression z ≈ b + Σ_c W_c onehot(s_c) (`ridge=1e-3`), which gives a mean m(s) for every state.
It edits z' = z + m(s') − m(s), so the effect is additive in the levels.
With `guard=`, a linear `Reader` (for example of the talent proxies), it projects the edit off the guard's directions, so the guard's probabilities stay unchanged.

The `GroupOTRenderer` estimates a mean and a covariance for each level of one column (`on="X"`), with `shrink=0.1` pulling each covariance towards a scaled identity.
It edits z' = μ_b + (z − μ_a) A_ab, with A_ab the Gaussian OT map from level a to level b.
It transports between the groups of that column only, not between full states.

The `ConstantRenderer` adds one direction per target level, z' = z + E[z | on = s'_on] − E[z], and ignores the source state.
It is the only renderer that also moves units with `s' = s`.

The `IdentityRenderer` returns z' = z, the lower reference.
