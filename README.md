# thesis

Behavior and electrophysiology analysis code for my Churchland Lab thesis.

## Question

How do an animal's own movements change the way its primary visual cortex (V1)
responds to what it sees? Mice make visual decisions about flash rates while
they move freely, and Neuropixels probes record from V1 neurons.

## Models

- **Encoding model of V1 units** (`src/thesis/ephys/analyses/glm/`): a
  Poisson GLM that predicts each unit's spikes from the flashes, the center
  entry, the left or right choice, and its own spike history. The designs are
  in `glm/models.py` (M5 is the model); a change is judged by predicted
  against observed responses (`glm/checks.py`). Run it with
  `THESIS_GLM_MODEL=M5 uv run glm`.
- **Choice strategy** (`src/thesis/behavior/glmhmm.py`): a GLM-HMM after
  Ashwood et al. 2022, built on `dynamax` (JAX), that finds when a mouse
  changes between choice strategies.
- **Decoders** (`src/thesis/ephys/analyses/category_decoding.py`): classify the
  flash-rate category from population activity, against a label shuffle.

## Checks

- `uv run python -m thesis.behavior.glmhmm --check`: fits a simulated
  3-state GLM-HMM and checks that the fit recovers it.
- `tests/`: offline regression tests. `.github/workflows/checks.yml` runs them,
  with Ruff lint and format checks, on every push and pull request.

## Install

```bash
uv sync --locked
```

## Import elsewhere

Run a script from another directory using this repo's environment:

```bash
uv run --project /path/to/thesis python my_analysis.py
```

In the script:

```python
from thesis.ephys.trials import build_trial_table
from thesis.ephys.units import fetch_unit_table
```

For notebooks, select this repo's `.venv` as the Python kernel.
