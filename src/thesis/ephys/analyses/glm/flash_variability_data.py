"""Extract the data of `flash_variability` and `correlation_buildup`.

Sessions: the analyzed session of each mouse (`SESSIONS`). Trials: those of
`flash_context.trial_data` (completed, nonoverlapping, probe-covered visual
trials). Units: `fit.analysis_units(..., "all")` (quality 1, stability 0, fit
exclusions) with >= 2 spikes/s.

`<out>/sessions/<session>.npz`: raw 1 ms counts of every unit from -40 to 120 ms
around nonfirst flashes and around empty 40 ms flash slots, both with no flash in
the 120 ms before (gap >= 3 slots), up to 1 s after the first flash, with the
whole window before the response entry. Windows may cross the center exit.
- spikes: unit x event x 160 (uint8)
- rate: mean rate of each unit over the valid bins (spikes/s)
- prestim: pre-stimulus rate of each unit, -40 to 0 ms before the first flash,
  mean of all trials (spikes/s): the shared baseline of in-port and post-exit
- events: trial, post-exit, gap (40 ms slots), flash (1) or empty (0), time to
  the next flash (ms), time from the exit (ms), time from the first flash (ms)

`<out>/trials/<session>.npz`: raw 10 ms counts of every unit over whole trials.
- n_first: unit x trial x 210 bins, -0.6 to 1.5 s from the first flash (uint8)
- rate: mean rate of each unit from 0.5 s before the first flash to 0.5 s
  after the response entry (spikes/s)
- trial, side (-1 left, 1 right), and flashes (NaN padded), entry, exit_s,
  response: times in s from the first flash

Run where the database is reachable (Hodgkin):
`uv run python -m thesis.ephys.analyses.glm.flash_variability_data <out>`
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat, fit
from thesis.ephys.analyses.glm.flash_context import trial_data


def flash_events(t, align, centers, valid):
    """Rows (trial x 1 ms bins) of each event window, and the event table."""
    lags, slot = np.arange(-40, 120), dmat.FLASH_SLOT_S
    rows, events = [], []
    for i, r in enumerate(t.itertuples()):
        times = np.asarray(r.stim_pulse_times_s)
        at = np.rint((times - times[0]) / slot).astype(int)
        for k in range(3, 25):
            last = at[at < k].max()
            gap = k - last
            if gap < 3:
                continue
            j = np.flatnonzero(at == k)
            # an empty slot keeps the timing offset of the flash before it
            time = (
                times[j[0]]
                if len(j)
                else times[np.flatnonzero(at == last)[0]] + gap * slot
            )
            ix = int(np.rint((time - align[i] - centers[0]) / dmat.BINWIDTH_S)) + lags
            if ix[0] < 0 or ix[-1] >= len(centers) or not valid[i, ix].all():
                continue
            later = times[at > k]
            following = (later[0] - time) * 1000 if len(later) else 1e4
            events.append(
                [
                    r.trial_num,
                    time >= r.center_exit_s,
                    gap,
                    len(j) > 0,
                    following,
                    (time - r.center_exit_s) * 1000,
                    (time - align[i]) * 1000,
                ]
            )
            rows.append(i * len(centers) + ix)
    return np.array(rows), np.array(events, float)


def extract(name, out):
    m, d = name.split("_", 1)
    t, align, centers, valid, _ = trial_data(m, d)
    rows, events = flash_events(t, align, centers, valid)
    units = fit.analysis_units(
        dict(metadata=dict(subject_name=m, session_name=d)), "all"
    )
    pre = (centers >= -0.04) & (centers < 0)
    spikes, scale, prestim = [], [], []
    for u in units:
        y = fit.build_unit_counts(align, u["spike_times"])
        rate = y[valid.ravel()].mean() / dmat.BINWIDTH_S
        if rate >= 2:
            spikes.append(y[rows].astype("uint8"))
            scale.append(rate)
            prestim.append(y.reshape(len(t), -1)[:, pre].mean() / dmat.BINWIDTH_S)
    np.savez_compressed(
        out / "sessions" / f"{name}.npz",
        spikes=spikes,
        rate=scale,
        prestim=prestim,
        events=events,
    )

    edges = np.arange(-60, 151) / 100
    span = np.clip(t.response_port_entry_s.to_numpy(float) - align + 0.5, 0, 2.6)
    counts, rates = [], []
    for u in units:
        s = np.sort(u["spike_times"])
        rate = (
            np.searchsorted(s, align - 0.5 + span) - np.searchsorted(s, align - 0.5)
        ).sum() / span.sum()
        if rate >= 2:
            rates.append(rate)
            counts.append(
                np.diff(np.searchsorted(s, align[:, None] + edges), axis=1).astype(
                    "uint8"
                )
            )
    flashes = np.full((len(t), max(map(len, t.stim_pulse_times_s))), np.nan)
    for i, x in enumerate(t.stim_pulse_times_s):
        flashes[i, : len(x)] = x
    np.savez_compressed(
        out / "trials" / f"{name}.npz",
        n_first=counts,
        rate=rates,
        trial=t.trial_num.to_numpy(int),
        side=t.response.to_numpy(float),
        flashes=flashes - align[:, None],
        entry=t.center_entry_s.to_numpy(float) - align,
        exit_s=t.center_exit_s.to_numpy(float) - align,
        response=t.response_port_entry_s.to_numpy(float) - align,
    )
    return f"{name}: trials {len(t)}, events {len(events)}, units {len(scale)} / {len(rates)}"


def main(out):
    for sub in ("sessions", "trials"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    with Pool(2) as pool:
        for line in pool.starmap(extract, [(s, out) for s in sorted(SESSIONS)]):
            print(line, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
