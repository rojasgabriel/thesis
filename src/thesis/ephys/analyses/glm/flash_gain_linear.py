"""Fit the model plus a flash gain that rises linearly with the time since the last flash.

Question: does a gain that rises linearly with the IFI follow the growth of the
flash response with the IFI better than the saturating gain of the December
fits, 1 - exp(-IFI / 120 ms)? The term is not in the model (`models.py`).

Comparison: the 50 columns of the model (M5) plus 16 columns: a second flash
kernel (the basis of the flash kernels) for each period, in-port and post-exit
flashes, with each flash scaled by its gain value min(IFI, 300 ms) / 300 ms.
The value is centered on its mean over the flashes that are not the first of a
trial, one mean for both periods; a first flash has the value 0. Sessions,
trials, exclusions, units, alignment, folds and penalty grid are those of
`fit.py`; the penalty is chosen for each unit and fold. Sampling unit: the
unit. No baseline is subtracted.

`--check DIR`: DIR is the session folder of the December fit with the
saturating gain per period. It builds that design here and compares each
column, then repeats its cross-validation for three units and compares the
held-out likelihood of each fold. Then a difference between the two forms
cannot come from the code.

    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.flash_gain_linear \\
        --session GRB068_20261123_161832 --output OUTPUT_DIR [--check DIR]

Writes OUTPUT_DIR/<session>/ with the design and `all_fit_me/checkpoints`, the
layout that `conditional_dispersion.unit_predictions` reads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat, fit
from thesis.ephys.analyses.glm.models import OUT

MODEL = "M5"
LIMIT_S = 0.3
SATURATING_TAU_S = 0.12
CHECK_UNITS = 3


def gain_value(gaps_s: np.ndarray, form: str) -> np.ndarray:
    """Return the centered gain value of each flash; 0 for the first of a trial."""
    later = np.isfinite(gaps_s)
    raw = (
        np.minimum(gaps_s, LIMIT_S) / LIMIT_S
        if form == "linear"
        else 1 - np.exp(-gaps_s / SATURATING_TAU_S)
    )
    return np.where(later, raw - raw[later].mean(), 0.0)


def write_design(name: str, root: Path, form: str) -> None:
    """Save the design of the model with the gain columns after the flash kernels."""
    source = OUT / MODEL / name
    root.mkdir(parents=True, exist_ok=True)
    windows = root / "stimulus_windows_me.npz"
    if not windows.exists():
        windows.symlink_to((source / windows.name).resolve())
    metadata = json.loads((source / "common_design_me.json").read_text())
    if metadata["model"] != MODEL or metadata["base_columns"] != 50:
        raise ValueError(f"{source} is not the design of {MODEL}.")
    base = np.load(source / "common_design_me.npy", mmap_mode="r", allow_pickle=False)
    prepared = dmat._load_windows(windows)
    trials = dmat._load_selected_trials(prepared)
    flashes = dmat.flash_events(trials)
    value = gain_value(dmat.flash_gaps(trials), form)
    after = dmat.flash_after_exit(trials).astype(bool)
    basis = dmat.task_temporal_bases(defer=True)[dmat.FLASH_POST_EXIT]
    design = dmat.DesignMatrix(
        prepared["alignments"], dmat.PRE_S, dmat.POST_S, dmat.BINWIDTH_S
    )
    terms = {"gain_in_port": ~after, "gain_post_exit": after}
    for term, mask in terms.items():
        design.add_regressor(
            dmat.EventRegressor(
                term,
                flashes,
                event_values=np.where(mask, value, 0.0),
                basis_objects=[basis],
                tags=["sensory"],
            )
        )
    design.build_matrix()
    train, _, _ = dmat._split_masks(prepared["split"], dmat._valid_bin_mask(prepared))
    scaled, _, _ = dmat.training_zscore(np.array(design.X, dtype=float), train)
    names = [f"{t}_basis_{i + 1:02d}" for t in terms for i in range(dmat.FLASH_BASES)]
    if scaled.shape[1] != len(names):
        raise ValueError("Unexpected number of gain columns.")
    at = sum(c.startswith("flash_") for c in metadata["column_names"])
    np.save(
        root / "common_design_me.npy",
        np.hstack([base[:, :at], scaled.astype(np.float32), base[:, at:]]),
    )
    columns = [*metadata["column_names"][:at], *names, *metadata["column_names"][at:]]
    (root / "common_design_me.json").write_text(
        json.dumps(
            {
                "model": f"{MODEL} + {form} flash gain for each period",
                "base_columns": len(columns),
                "column_names": columns,
            }
        )
    )


def crossvalidate(root: Path, workers: int, unit_ids=None) -> None:
    fit.crossvalidate(
        root / "stimulus_windows_me.npz",
        root / "common_design_me.npy",
        "all",
        root / "all_fit_me",
        0,
        workers,
        unit_ids=unit_ids,
    )


def check(name: str, output: Path, december: Path, workers: int) -> None:
    """Repeat the December fit with the saturating gain for a few units."""
    root = output / "check" / name
    write_design(name, root, "saturating")
    here, then = (
        np.load(p / "common_design_me.npy", mmap_mode="r") for p in (root, december)
    )
    if here.shape != then.shape:
        raise ValueError(f"Design {here.shape}, December {then.shape}.")
    error = max(
        float(np.abs(here[:, i] - then[:, i]).max()) for i in range(then.shape[1])
    )
    print(f"{name}: largest design difference {error:.2g}, shape {here.shape}")
    if error > 1e-4:
        raise ValueError("The saturating design differs from that of December.")
    saved = {
        int(r["unit_id"]): r
        for r in fit.load_unit_records(
            december / "all_fit_me/checkpoints", "unit_*_folds.json"
        )
    }
    ids = sorted(saved)[:: max(1, len(saved) // CHECK_UNITS)][:CHECK_UNITS]
    crossvalidate(root, workers, set(ids))
    for unit in ids:
        path = root / f"all_fit_me/checkpoints/unit_{unit}_folds.json"
        pairs = zip(
            json.loads(path.read_text())["folds"], saved[unit]["folds"], strict=True
        )
        error = max(
            abs(a["test"]["mean_nll"] / b["test"]["mean_nll"] - 1) for a, b in pairs
        )
        print(f"{name} unit {unit}: largest likelihood difference {error:.2g}")
        if error > 1e-4:
            raise ValueError("The repeated fit differs from that of December.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", required=True, choices=SESSIONS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", type=Path, help="session folder of December")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if dmat.MODEL != MODEL:
        raise SystemExit(f"Set THESIS_GLM_MODEL={MODEL}.")
    if args.check:
        check(args.session, args.output, args.check, args.workers)
    root = args.output / args.session
    write_design(args.session, root, "linear")
    crossvalidate(root, args.workers)


if __name__ == "__main__":
    main()
