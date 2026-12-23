"""The one measure of a flash response, for the observed rate and the model alike.

Every comparison of flash responses (in port against after exit, one gap against
another) uses this measure:

- the trial-mean rate around the flashes of a condition, in `PSTH_BIN_MS` bins;
- the baseline is the pre-stimulus rate of each unit, the mean from -40 to 0
  ms before the first flash of the trial (`prestim_rate`), and the same
  baseline is taken from every condition (Gabriel, 2026-12-17: the default
  for every analysis). The rate of the reference condition (the first of the
  pair) in `BASELINE_MS` before each flash is only a named check;
- the peak (`window_peak`) is the mean baseline-corrected rate over the bins
  within `PEAK_HALF_MS` of the center of the largest 10 ms bin in `PEAK_MS`,
  found in each condition apart (spikes/s). No smoothing, also not for the
  search. Since 2026-11-15 every analysis uses it; the single-largest-bin
  `peaks` is removed.

Exception: the figures that compare inter-flash intervals (IFIs) read every
unit, IFI and series in one window for each period (`shared_window`; Gabriel,
2026-12-18). At short IFIs the largest bin of one unit is mostly noise.

The same function gives the peak of the observed counts, of the rate of the
fitted model, and of that rate with some terms set to 0. The units are those
with the "excited" classification of StimulusResponse: a peak has no meaning
for a unit with no response to the flash.

The flash-excited units of every analysis are saved in `EXCITED_UNITS` and
read with `load_excited_units`. This module writes that file from
`excited_units` (it needs the database; run it where the database is
reachable). The flash-suppressed units ("suppressed" classification, the same
rule) are saved the same way in `SUPPRESSED_UNITS`:

    uv run python -m thesis.ephys.analyses.glm.peaks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.fit import (
    _write_json_atomic,
)
from thesis.ephys.units import fetch_unit_table, sorting_key

PSTH_BIN_MS = 10
BASELINE_MS = (-40, 0)
# The peak is searched from the flash on (2026-12-17, Gabriel: find where the peak
# is). Before: from 30 ms, which missed the post-exit peak at about 25 ms. After
# 120 ms the next flash can respond. A peak before about 20 ms cannot be visual;
# for single units give one half of the trials as `latency_from` (noise picks).
PEAK_MS = (0, 120)
# Half-width of the window around the peak bin that gives the peak (2026-11-12,
# Anne: a window, not the single largest bin). 10 ms since 2026-12-17 (Gabriel:
# the response is fast); the window is 20 ms wide. Before: 20, in practice five
# 10 ms bins = 50 ms.
PEAK_HALF_MS = 10
# The center of the shared window (`shared_window`): the largest 10 ms bin of the
# mean trace of the 4 mice (`SESSIONS`) at IFI >= 280 ms. `flash_by_ifi` reports
# the bin again, so a change of the data shows there.
SHARED_PEAK_MS = {"in-port": 35, "post-exit": 25}
LAGS_MS = np.arange(BASELINE_MS[0], PEAK_MS[1])
STIM_RESPONSE_PARAM_ID = 0
# The flash-excited units of each session, {session: [unit id]} (`main`).
# Until 2026-11-07: results/glm/raw_video_trust_classification.json.
EXCITED_UNITS = Path("results/glm/flash_excited_units.json")
SUPPRESSED_UNITS = Path("results/glm/flash_suppressed_units.json")


def load_excited_units() -> dict[str, list[int]]:
    """Return the saved flash-excited units of each session."""
    return json.loads(EXCITED_UNITS.read_text())


def load_suppressed_units() -> dict[str, list[int]]:
    """Return the saved flash-suppressed units of each session."""
    return json.loads(SUPPRESSED_UNITS.read_text())


def excited_units(
    subject: str, session: str, response_type: str = "excited"
) -> set[int]:
    """Return the stable units with a classification of StimulusResponse.

    Stable: the units of `fetch_unit_table` with quality criteria 1 and
    stability 0, the unit rule of the GLM. StimulusResponse itself has no
    stability filter (28 and 21 excited units in GRB006 and GRB064, against 23
    and 15 stable ones).
    """
    from labdata_plugin.schema import StimulusResponse

    query = {
        **sorting_key(subject, session),
        "unit_criteria_id": 1,
        "stim_response_param_id": STIM_RESPONSE_PARAM_ID,
        "response_type": response_type,
    }
    stable = fetch_unit_table(
        subject,
        session,
        unit_criteria_id=1,
        stability_param_id=0,
        include_metrics=False,
    )["unit_id"].astype(int)
    excited = {int(unit) for unit in (StimulusResponse.Unit & query).fetch("unit_id")}
    return excited & set(stable)


def split_half_peak(
    flashes: np.ndarray,
    trial: np.ndarray,
    centers: np.ndarray,
    latency_from: np.ndarray | None = None,
    splits: int = 50,
    flash_weight: np.ndarray | float = 1.0,
) -> float:
    """Return the `window_peak` of one unit without the bias of a noisy peak.

    The largest bin of a few flashes of one unit is often noise, so a peak found
    and measured on the same trials is too large. Here the peak is found in the
    mean of one half of the trials and measured in the other half (both ways,
    mean of `splits` random splits; the same splits for every unit of a
    session). `flashes` and `latency_from` are (flash, time), `trial` is the
    trial of each flash. With few flashes the found peak can miss the real one,
    which makes the value too small. `flash_weight` (one for each flash) gives a
    weighted mean of the flashes, for groups that are matched. NaN when all
    flashes come from one trial (no split is possible); callers leave such units
    out.
    """
    names, ids = np.unique(trial, return_inverse=True)
    if len(names) < 2:
        return np.nan
    order = np.random.default_rng(0).random((splits, len(names))).argsort(1).argsort(1)
    half = (order < len(names) // 2)[:, ids]
    weight = np.concatenate([half, ~half]) * np.asarray(flash_weight, dtype=float)
    weight /= weight.sum(1, keepdims=True)
    source = weight @ (flashes if latency_from is None else latency_from)
    other = np.roll(source, splits, 0)
    return float(window_peak(weight @ flashes, centers, other).mean())


def window_peak(
    trace: np.ndarray,
    centers: np.ndarray,
    latency_from: np.ndarray | None = None,
    end_ms: float = PEAK_MS[1],
) -> np.ndarray:
    """Return the mean from -`PEAK_HALF_MS` to +`PEAK_HALF_MS` around the peak.

    The trace (last axis: time, never smoothed) has equal bins of at most
    `PSTH_BIN_MS` with these `centers`. The peak is the center of the largest
    `PSTH_BIN_MS` bin of `latency_from` (default: `trace`), from `PEAK_MS[0]` to
    `end_ms` (default `PEAK_MS[1]`). Each bin counts with the part of it that is
    in the window, so the window is `2 * PEAK_HALF_MS` wide for each bin size:
    20 bins of 1 ms, or the peak bin and one half of each neighbor for 10 ms
    bins (the spikes of a bin count as equally spread; give 1 ms bins when you
    have them). The window is clipped to the trace and to `end_ms`. Give the
    observed trace as `latency_from` to measure a model trace in the same
    window, or one half of the trials to measure the other half without the
    bias of a peak picked on the same trials.
    """
    source = trace if latency_from is None else latency_from
    step = centers[1] - centers[0]
    k = round(PSTH_BIN_MS / step)
    assert k >= 1 and abs(k * step - PSTH_BIN_MS) < 1e-6, "bins of 10 ms or less"
    # The tolerance handles centers such as 1000 * 0.035 = 34.999...
    before_end = centers < end_ms - 1e-6
    search = np.flatnonzero((centers >= PEAK_MS[0] - 1e-6) & before_end)
    search = search[: len(search) // k * k]
    bins = source[..., search].reshape(*source.shape[:-1], -1, k).mean(-1)
    at = centers[search].reshape(-1, k).mean(-1)[bins.argmax(-1)]
    away = np.abs(centers - np.expand_dims(at, -1))
    weight = np.clip((PEAK_HALF_MS - away) / step + 0.5, 0, 1) * before_end
    return (trace * weight).sum(-1) / weight.sum(-1)


def shared_window(
    trace: np.ndarray, centers: np.ndarray, period: str, at: float | None = None
) -> np.ndarray:
    """Return the mean of the trace in the one window of all units of a period.

    The window is ±`PEAK_HALF_MS` around `SHARED_PEAK_MS[period]`: 25 to 45 ms
    in-port, 15 to 35 ms post-exit. It does not depend on the trace, so no split
    of the trials is necessary. `at` (the center of a 10 ms bin) gives another
    window, for a model with a later peak. `trace` and `centers` are those of
    `window_peak`; no baseline is taken off.
    """
    at = SHARED_PEAK_MS[period] if at is None else at
    mark = (np.abs(centers - at) < PSTH_BIN_MS / 2).astype(float)
    return window_peak(trace, centers, np.broadcast_to(mark, np.shape(trace)))


def window_label(period: str) -> str:
    """Return the shared window as text, such as "25 to 45 ms"."""
    at = SHARED_PEAK_MS[period]
    return f"{at - PEAK_HALF_MS} to {at + PEAK_HALF_MS} ms"


def window_peaks(
    trace: np.ndarray,
    latency: np.ndarray | None = None,
    baseline: float | None = None,
) -> np.ndarray:
    """Return the window peak of each condition; trace is (condition, 1-ms bin), spikes/s.

    `baseline` (same unit as `trace`) is taken from all conditions: give the
    pre-stimulus rate (`prestim_rate`). Without it the baseline is the first
    condition in `BASELINE_MS` before the flash (a check only). `latency`
    (same shape, default `trace`) gives the window of each condition: give
    the observed trace to measure a model trace in the observed window.
    """
    binned = trace.reshape(len(trace), -1, PSTH_BIN_MS).mean(-1)
    source = (
        binned
        if latency is None
        else latency.reshape(binned.shape[0], -1, PSTH_BIN_MS).mean(-1)
    )
    centers = LAGS_MS.reshape(-1, PSTH_BIN_MS).mean(-1) + 0.5
    if baseline is None:
        baseline = binned[
            0, (centers >= BASELINE_MS[0]) & (centers < BASELINE_MS[1])
        ].mean()
    return window_peak(binned, centers, source) - baseline


def evoked_time(
    trace: np.ndarray,
    fraction: float,
    end_ms: int = 80,
    baseline: np.ndarray | float | None = None,
) -> np.ndarray:
    """Return the time (ms) when `fraction` of the evoked spikes have arrived.

    `trace` (..., ms) is raw firing in 1-ms bins from `BASELINE_MS[0]`, never
    smoothed. `baseline` (broadcasts against `trace[..., :1]`, same unit) is
    subtracted and the rest is summed from the flash on. Give the pre-stimulus
    rate (`prestim_rate`), the default of every analysis. Without it the mean
    of `trace` before the flash is used: report that as the check "40 ms before
    each flash". With the pre-stimulus baseline a firing level before the flash
    that differs from it adds to the sum: a higher level makes the time early,
    a lower level makes it late or NaN, so the time mixes the level with the
    response. Report next to it the time with the 40 ms before each flash and
    the time of flash minus empty slot (`baseline=0`: the shared baseline
    cancels). The evoked spikes are the largest value of this running sum up
    to `end_ms`, so firing below the baseline after the peak does not count
    (the sum at `end_ms` would be too small and the time too early). The time
    is the first crossing of `fraction` of that value, linear inside the bin; NaN
    without a response. The size of the response cancels, so a pure gain change
    gives the same time. The time between two fractions (0.25 and 0.75) is the
    duration of the response.

    No response: the largest value is not above 2 SD of the noise of the running
    sum there, from the SD of the 1-ms bins before the flash. Without this limit
    a noise bump gives a time near 0 ms; with it, about 7 % of empty traces still
    get a time. Report the share of NaN draws with each interval: the draws that
    are left are the larger and earlier ones. A unit with few spikes before the
    flash has no useful noise estimate; select such units with a separate test.

    This replaces peak and half-rise times: with few flashes or a weak response,
    noise makes those late by up to 17 ms at equal timing (checked in
    `flash_gain_latency.demo`).
    """
    zero = -BASELINE_MS[0]
    trace = np.asarray(trace, dtype=float)
    if baseline is None:
        baseline = trace[..., :zero].mean(-1, keepdims=True)
    evoked = trace - np.asarray(baseline, dtype=float)
    total = np.cumsum(evoked[..., zero : zero + end_ms], axis=-1)
    total = np.concatenate([np.zeros((*total.shape[:-1], 1)), total], axis=-1)
    peak, at = total.max(-1, keepdims=True), total.argmax(-1)[..., None]
    # Noise of `at` summed bins minus `at` times the mean of `zero` bins.
    noise = trace[..., :zero].std(-1, ddof=1, keepdims=True)
    noise = noise * np.sqrt(at + at**2 / zero)
    goal = fraction * peak
    k = np.maximum((total >= goal).argmax(-1), 1)[..., None]
    low, high = (np.take_along_axis(total, i, -1) for i in (k - 1, k))
    with np.errstate(invalid="ignore", divide="ignore"):
        time = k - 1 + (goal - low) / (high - low)
    return np.where((peak > 0) & (peak > 2 * noise), time, np.nan)[..., 0]


def prestim_rate(path: Path, trials=None) -> np.ndarray:
    """Return the pre-stimulus rate of each unit, ÷ its mean rate.

    `path` is a file of the pre-stimulus rates: `prestim` (unit, trial) is the
    firing from -40 to 0 ms before the first flash of the trial ÷ the mean rate
    of the unit, in the unit order of the session file, with `prestim_trial`
    (trial numbers), `n_trials` and `unit_ids`. The rate is the mean over the
    trials (`trials`: trial numbers to use; default all). Multiply by the mean
    rate for spikes/s. The session file (`../sessions/<same name>`) has no unit
    ids, so only the number of units is checked against it.
    """
    data = np.load(path)
    rates = data["prestim"]
    session = np.load(path.parents[1] / "sessions" / path.name)
    assert len(data["unit_ids"]) == len(rates) == len(session["rate"]), path.name
    if trials is not None:
        rates = rates[:, np.isin(data["prestim_trial"], trials)]
    return rates.mean(1)


def paired_flashes(trials) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the trial row and the times of the still and the move flash.

    In each trial: the last flash whose window (`BASELINE_MS[0]` to
    `PEAK_MS[1]`) is in the fixation, and the first flash at or after the
    center exit whose window ends before the response entry. Only trials with
    both, so the comparison is paired over the same trials.
    """
    before_s, after_s = -BASELINE_MS[0] / 1000, PEAK_MS[1] / 1000
    rows, still, move = [], [], []
    for row, (flashes, entry, leave, response) in enumerate(
        zip(
            trials["stim_pulse_times_s"],
            trials["center_entry_s"],
            trials["center_exit_s"],
            trials["response_port_entry_s"],
            strict=True,
        )
    ):
        flashes = np.asarray(flashes, dtype=float)
        inside = flashes[(flashes - before_s >= entry) & (flashes + after_s <= leave)]
        outside = flashes[(flashes >= leave) & (flashes + after_s <= response)]
        if len(inside) and len(outside):
            rows.append(row)
            still.append(inside[-1])
            move.append(outside[0])
    return np.asarray(rows), np.asarray(still), np.asarray(move)


def main() -> None:
    """Write the flash-excited and flash-suppressed units of each session of `SESSIONS`.

    Entries of other sessions stay. A saved list that differs from the rule is
    reported and kept, unless `--replace`: the saved results used it.
    """
    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    for response_type, path in (
        ("excited", EXCITED_UNITS),
        ("suppressed", SUPPRESSED_UNITS),
    ):
        saved = json.loads(path.read_text()) if path.exists() else {}
        for session in SESSIONS:
            subject, stamp = session.split("_", 1)
            units = sorted(excited_units(subject, stamp, response_type))
            old = saved.get(session)
            name = f"{session} ({response_type})"
            if old is not None and old != units:
                print(
                    f"{name}: the rule gives {len(units)} units, the file has "
                    f"{len(old)}; only the rule: {sorted(set(units) - set(old))}, "
                    f"only the file: {sorted(set(old) - set(units))}"
                    + ("; replaced" if args.replace else "; kept (use --replace)")
                )
                if not args.replace:
                    continue
            elif old == units:
                print(f"{name}: {len(units)} units, as saved")
            else:
                print(f"{name}: {len(units)} units, new entry: {units}")
            saved[session] = units
        _write_json_atomic(path, saved)


if __name__ == "__main__":
    main()
