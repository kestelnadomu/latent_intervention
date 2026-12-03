"""The three paper numbers that the notebook's run report does not hold.

experiment.ipynb stores its run in ``reports/latent_lab/run-*.json``. The paper's run,
``run-20261030-183501.json``, lacks three numbers:

- the relative shift |z' - z| / |phi(x') - z|, which ``latent_lab.evaluate`` reports since
  f5acc59 (Table 2, the "shift" column of Table 10, "0.86 vs. 0.43" in Section 5);
- Cramér's V of the factual region and pi's predicted class, each unit under its own
  do(X = k) (Table 10; the Cramér's V of Table 4 comes from the notebook's fairness cell);
- the share of OT-flow edits that lie further off the direction z -> phi(x') than the whole
  length |phi(x') - z| ("12 %" in Section 5).

The script runs the notebook's cells up to the evaluation unchanged. Every fit loads from
``models/latent_lab``, and a cache miss stops the run instead of refitting. It then evaluates
the S1 renderers like cell 19, for both targets, and checks the recomputed metrics against
the run report. It writes one row per renderer, training states, test states, seed and
target to ``reports/latent_lab/run-20261030-183501-extra.csv`` and prints the means.

    uv run python scripts/latent_extra_metrics.py

The cache keys hash the bytes of latent_lab's sources. On Windows, clone with
``git config --global core.autocrlf false`` (LF line endings), or every fit misses. It takes
about an hour on a laptop CPU, mostly the OT flow.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # the notebook resolves its paths from the working directory
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # the notebook prints Greek letters

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from latent_lab.cache import CACHE_DIR, KEY_VERSION, digest  # noqa: E402

NOTEBOOK = ROOT / "experiment.ipynb"
REPORT = ROOT / "reports/latent_lab/run-20261030-183501.json"
OUTPUT = ROOT / "reports/latent_lab/run-20261030-183501-extra.csv"
EVALUATION_CELL = 19  # "def evaluate_all": the cells before it build every fit


def from_cache(name: str, fn, folder=None):
    """``latent_lab.cache.cached``, but a miss is an error: nothing may be refitted here."""
    path = Path(folder or CACHE_DIR) / f"{name}-{digest((KEY_VERSION, fn))[:16]}.pt"
    if not path.exists():
        raise RuntimeError(f"cache miss: {name} ({path.name}); see the docstring on line endings")
    return torch.load(path, weights_only=False)


def run_notebook() -> dict:
    """The notebook's namespace after its cells up to the evaluation."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    if not "".join(cells[EVALUATION_CELL]["source"]).startswith("def evaluate_all"):
        raise ValueError(f"cell {EVALUATION_CELL} of the notebook is no longer the evaluation")
    ns = {"__name__": "__main__"}  # notebook functions must look like the notebook's for the cache key
    for i, cell in enumerate(cells[:EVALUATION_CELL]):
        if cell["cell_type"] != "code":
            continue
        t = time.time()
        exec(compile("".join(cell["source"]), f"cell-{i}", "exec"), ns)
        if i == 1:
            ns["cached"] = from_cache
        if "encoders" in ns and len(ns["encoders"]) > 1 and "ENCODER" in ns:
            # the three numbers use the main width only; the others would only add readers to load
            ns["encoders"] = {ns["ENCODER"]: ns["encoders"][ns["ENCODER"]]}
        print(f"cell {i} done in {time.time() - t:.0f}s", flush=True)
    return ns


def cramers_v(y_hat: np.ndarray, x: np.ndarray) -> float:
    """As in the notebook's fairness cell: 0 = the same class shares in every region."""
    table = pd.crosstab(x, y_hat).to_numpy()
    n = table.sum()
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / n
    phi2 = ((table - expected) ** 2 / expected).sum() / n
    r, k = table.shape
    return float(np.sqrt(phi2 / min(k - 1, r - 1)))


def main() -> None:
    nb = run_notebook()
    z_eval, z_cf, s_eval, s_cf = nb["z_eval"], nb["z_cf"], nb["s_eval"], nb["s_cf"]
    region = s_eval["X"].to_numpy()
    before = (z_eval - z_cf).norm(dim=1)
    moving = before > 1e-6  # as in latent_lab.evaluate

    def score(z_prime: torch.Tensor) -> dict:
        a = (z_prime - z_eval).norm(dim=1)[moving] / before[moving]  # distance from z, in |phi(x') - z|
        b = (z_prime - z_cf).norm(dim=1)[moving] / before[moving]    # distance from phi(x')
        along = (a ** 2 - b ** 2 + 1) / 2                             # position along z -> phi(x')
        off = (a ** 2 - along ** 2).clamp(min=0).sqrt()               # distance off that direction
        return {**nb["score"](z_prime),
                "cramers_v": cramers_v(nb["predict"](z_prime).numpy(), region),
                "off_direction_share": float((off > 1).float().mean())}

    rows, t0 = [], time.time()
    runs = [(key, renderer) for key, renderer in nb["rho"].items() if key[0] == nb["MAIN"]]
    for n, ((S, kind, arm, seed), renderer) in enumerate(runs, 1):
        for test, states in {"true s": s_eval, "ψ(z)": nb["s_read"][seed]}.items():
            unit = {"S": S, "rho": kind, "train": arm, "test": test, "seed": seed}
            # as cell 19: the operator's target, then the true s' (the renderer alone)
            z_prime = nb["Pipeline"](None, nb["operator"](seed), renderer)(z_eval, states).z_prime
            rows.append({**unit, "target": "ω_S(s)", **score(z_prime)})
            s, s_prime = states.reset_index(drop=True), s_cf[states.columns].reset_index(drop=True)
            rows.append({**unit, "target": "true s'", **score(renderer(z_eval, s, s_prime))})
        print(f"{n}/{len(runs)} {kind}, trained on {arm}, seed {seed} ({time.time() - t0:.0f}s)", flush=True)
    for kind, renderer in {"identity": nb["IdentityRenderer"](nb["STATE"]),
                           "constant": nb["ConstantRenderer"](nb["STATE"], on="X").fit(nb["z_pool"], nb["s_pool"])}.items():
        z_prime = nb["Pipeline"](None, nb["operator"](), renderer)(z_eval, s_eval).z_prime
        rows.append({"S": nb["MAIN"], "rho": kind, "train": "-", "test": "true s", "seed": 0,
                     "target": "ω_S(s)", **score(z_prime)})
    rows.append({"S": nb["MAIN"], "rho": "real φ(x')", "train": "-", "test": "-", "seed": 0, "target": "-",
                 "cramers_v": cramers_v(nb["predict"](z_cf).numpy(), region)})
    frame = pd.DataFrame(rows)

    # the fits must be the report's: every metric the report holds must come out the same
    keys = ["rho", "train", "test", "target"]
    report = {tuple(r[k] for k in keys): r for r in json.loads(REPORT.read_text(encoding="utf-8"))["summary"]
              if r["S"] == nb["MAIN"]}
    means = frame[frame["target"] != "-"].groupby(keys).mean(numeric_only=True)
    worst = max(abs(row[c] - report[key][f"{c} | mean"]) for key, row in means.iterrows()
                for c in ("joint_acc", "gap_closed", "energy", "shift", "down_acc", "down_agree"))
    if worst > 1e-5:
        raise ValueError(f"recomputed metrics differ from {REPORT.name} by up to {worst:.2e}")

    frame.to_csv(OUTPUT, index=False)
    print(f"wrote {OUTPUT.relative_to(ROOT)}; metrics agree with {REPORT.name} to {worst:.1e}")
    summary = frame.groupby(keys, sort=False)[["relative_shift", "cramers_v", "off_direction_share"]].mean()
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
