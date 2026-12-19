"""Command-line entry point and artifact orchestration for the V1 GLM.

`PoissonGLM` fixes the artifact layout for one session and drives the pipeline
stages in order: prepare (windows, motion-energy PCs, shared design), fit
(selection, cross-validation, refit, and the population figures), and unique
(per-regressor deviance, its figure, and the example-unit figures). `main` is
the `glm` console command.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.dmat import (
    _common_design_is_current,
    prepare_common_design,
    write_stimulus_windows,
)
from thesis.ephys.analyses.glm.fit import (
    LINK_SUFFIX,
    crossvalidate,
    fit_models,
    refit_final,
)
from thesis.ephys.analyses.glm.models import OUT as MODELS_OUT

PIPELINE = """\
pipeline
  uv run glm prepare                 trial windows, motion-energy PCs, design
  uv run glm fit --units all         penalty, cross-validation, refit, summary
  uv run glm unique --units all      deviance per regressor, example figures

Artifacts go to results/glm/<subject>_<session>/. Restart checkpoints stay in
the fit directory's checkpoints/ folder; figures stay in that fit directory.
With THESIS_GLM_MODEL set to a model of `models.py` the artifacts go to
results/glm/models/<model>/<subject>_<session>/, with links to the windows and
video of results/glm. Use --units sample for a 20-unit smoke run. The example unit is unit 197 if it
was fit, else the unit whose flash kernel explains the most deviance per second.
"""


@contextmanager
def _artifact_lock(root: Path):
    """Prevent two GLM commands from writing to one session at the same time."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".glm.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"Another GLM command is already running for {root}."
            ) from None
        yield


@dataclass
class PoissonGLM:
    """Default artifact layout and the commands that produce a fitted GLM."""

    subject: str = "GRB006"
    session: str = "20240821_121447"
    root: Path = Path("results/glm/GRB006_20240821_121447")

    @property
    def windows(self) -> Path:
        return self.root / "stimulus_windows_me.npz"

    @property
    def video(self) -> Path:
        return self.root / "video_me_features.npz"

    @property
    def design(self) -> Path:
        return self.root / "common_design_me.npy"

    def fit_dir(self, units: str) -> Path:
        return self.root / f"{units}_fit_me{LINK_SUFFIX}"

    def prepare(self, trials: Path | None = None) -> None:
        """Write the windows, the video features and the design.

        `trials` is a JSON list of trial numbers: only those trials are
        prepared and fit (use it with another `root`).
        """
        from thesis.ephys.analyses.glm.video_svd import write_video_svd

        if self.windows.exists():
            print(f"Reused prepared windows: {self.windows}", flush=True)
        else:
            write_stimulus_windows(
                self.subject,
                self.session,
                self.windows,
                json.loads(trials.read_text()) if trials else None,
            )
            print(f"Completed prepared windows: {self.windows}", flush=True)
        if self.video.exists():
            print(f"Reused motion-energy features: {self.video}", flush=True)
        else:
            write_video_svd(self.windows, self.video)
            print(f"Completed motion-energy features: {self.video}", flush=True)
        if _common_design_is_current(self.design):
            print(f"Reused common design: {self.design}", flush=True)
        else:
            prepare_common_design(self.windows, self.video, self.design)
            print(f"Completed common design: {self.design}", flush=True)

    def fit(self, units: str = "sample", workers: int | None = None) -> None:
        """Select the PC count, cross-validate it, then refit on every trial.

        One command keeps the coefficients and comparisons in the same run.
        """
        directory = self.fit_dir(units)
        fit_models(self.windows, self.design, units, directory, workers)
        with (directory / "validation_summary.json").open() as handle:
            components = int(json.load(handle)["selected_video_components"])
        crossvalidate(self.windows, self.design, units, directory, components, workers)
        refit_final(self.windows, self.design, units, directory, components, workers)

    def unique(self, units: str = "sample", workers: int | None = None) -> None:
        from thesis.ephys.analyses.glm.unique_dev import run_unique

        run_unique(self.windows, self.design, self.fit_dir(units), units, workers)


def _unit_set(value: str) -> str:
    if not re.fullmatch(r"all|sample[1-9]?", value):
        raise argparse.ArgumentTypeError("use all, sample, or sample1 to sample9")
    return value


def main() -> None:
    # The GLM reads trials and spikes from labdata, never from the pickle cache.
    os.environ.pop("THESIS_CACHE_DIR", None)
    parser = argparse.ArgumentParser(
        prog="glm",
        description=(
            "Poisson GLM for V1 spiking from flashes, task events, movement, "
            "and each unit's own spike history."
        ),
        epilog=PIPELINE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, help_text in (
        ("prepare", "Trial windows, motion-energy PCs, and the shared design"),
        ("fit", "Compare PC counts, cross-validate, refit, and plot"),
        ("unique", "Unique and maximal explained deviance per regressor"),
    ):
        command = subparsers.add_parser(
            name, help=help_text, description=help_text + "."
        )
        command.add_argument("--subject", default="GRB006", help="Subject name.")
        command.add_argument(
            "--session", default="20240821_121447", help="Session name."
        )
        command.add_argument(
            "--root",
            type=Path,
            help="Artifact directory. Defaults to results/glm/<subject>_<session>.",
        )
        if name == "prepare":
            command.add_argument(
                "--trials",
                type=Path,
                help="JSON list of trial numbers: prepare only those trials.",
            )
            continue
        command.add_argument(
            "--units",
            type=_unit_set,
            default="sample",
            help=(
                "`sample` fits 20 sampled units and `all` fits every eligible "
                "one. `sample1`, `sample2`, ... fit 20 other units each."
            ),
        )
        command.add_argument(
            "--workers",
            type=int,
            help="Units to fit at once. Defaults to one less than the core count.",
        )
    args = parser.parse_args()
    name = f"{args.subject}_{args.session}"
    model_root = MODELS_OUT / str(dmat.MODEL) / name
    model = PoissonGLM(
        subject=args.subject,
        session=args.session,
        root=args.root
        or (Path("results/glm") / name if dmat.MODEL is None else model_root),
    )
    if dmat.MODEL is not None:
        # A model of `models.py` (`THESIS_GLM_MODEL`, `models.py`) builds only its design:
        # it links the windows and the video of the full model.
        model.root.mkdir(parents=True, exist_ok=True)
        for link in (model.windows, model.video):
            source = Path("results/glm") / name / link.name
            if not link.exists() and source.exists():
                link.symlink_to(source.resolve())
    with _artifact_lock(model.root):
        if args.command == "prepare":
            model.prepare(args.trials)
            return
        getattr(model, args.command)(args.units, args.workers)


if __name__ == "__main__":
    main()
