"""Is the early post-exit flash response a visual response with a true short latency?

The post-exit response starts near 20 ms after the flash, which is short for
mouse V1. Alternatives: a clock offset (then all flashes are early), an error in
the exit time, a light artifact, or a larger response that only looks earlier.

Comparison: three flash sets of the same units and trials.
- first: the first flash of the trial, in-port, minus the 40 ms before it.
- in-port: later flashes -480 to -120 ms from the center exit.
- post-exit: flashes 0 to 200 ms from the exit.
In-port and post-exit are flash minus matched empty flash slots, as in
`flash_unit_timing` (the shared pre-stimulus baseline cancels there). Check "own
baseline": the same flashes minus the 40 ms before each flash, no empty slots,
which is the rule of the first flash.
Alignment: the recorded onset of each flash (`stim_pulse_times_s`), one hardware
line for all flashes of a session; -40 to 120 ms windows that end before the
response entry.
Baseline: the first flash uses its own -40 to 0 ms, which is the shared
pre-stimulus window. It has no matched empty slot.

Sessions: the main session of each mouse (`SESSIONS`, 4 mice). Units: all stable
units of both signs, >=2 spikes/s, equal weight, ÷ mean firing rate.
Exclusions: trials that `flash_context.trial_data` leaves out (not completed,
overlapping, not visual); first flashes <=120 ms before the exit; flashes with a
gap <160 ms before them (not for the first flash); exit steps without a matched
empty slot.
Window: responses are read to `END` = 60 ms. The next flash comes >=40 ms later
and its response starts >=19 ms after it, so this window is clean for every
flash. Check "next flash >=120 ms": only flashes with no other flash for 120 ms,
read to 80 ms.

Measures, all on raw 1 ms bins:
- onset: start of the first `RUN` ms in a row with the population response above
  1.96 SD, the trial-resampled noise of that bin. It depends on the size of the
  response and on the number of flashes, so two guards are given: the same
  onset with the number of flashes of the post-exit set, and the onset of the
  in-port response with the size and the noise of the post-exit response
  ("in-port, scaled").
- 10 % and 25 % time (`evoked_time`), which do not depend on the size.
- evoked spikes in 5 ms steps from 0 to 30 ms, to find a light artifact: it
  starts at 0 ms or at the end of the flash (15 ms).
By time from the exit: flash minus empty slot in steps of 40 ms from -160 to
200 ms (longer steps before), with early spikes (15 to 30 ms) and the 25 % time.
An error in the exit time moves flashes between these steps. It cannot move
spikes against the flash.
Responsive units: units with a 10 ms bin >=`RESPONSE` SD (10 ms to the end) to
any of the three sets in one half of the trials; their times in the other half
(both directions, `SPLITS` splits; median onset, times of the mean trace).
Which units: units with an early post-exit response (15 to 30 ms, >=`RESPONSE` SD)
in one half of the trials; their in-port, first-flash and post-exit responses
in the other half (both directions, `SPLITS` splits).

Two printed checks of the post-exit flashes: left against right choices (side of
the turn), and the body speed around the exit (`flash_body_speed.read_speed`,
only if DIR has the `speed/` files of `flash_video`; GRB006 has no bottom view).

Limits: no photodiode test exists, so a constant offset between the flash line
and the light, or between the clocks, is not excluded. It would move the three
sets by the same time. The head is hidden in the bottom view at these times, so
the view of the LED panel cannot be tested.

Run on Hodgkin: `--extract DIR` writes `DIR/sessions/*.npz` (later flashes and
empty slots, the same files as for `flash_unit_timing`; a file that exists is
kept) and `DIR/first/*.npz` (first flashes) and prints the structure of the flash
line. `DIR` alone runs the analysis and writes `flash_latency.svg` (traces and
times) and `flash_latency_exit.svg` (time from the exit and units with early
spikes), each the size of one slide. `--plot DIR` draws them again from the
saved result. `--demo` is the self-check.

Sampling unit: the mouse; mean ± SEM between mice. The noise inside a mouse
resamples trials (`DRAWS`).
"""

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.flash_body_speed import read_speed
from thesis.ephys.analyses.glm.flash_unit_timing import bins, contrast, traces
from thesis.ephys.analyses.glm.peaks import evoked_time
from thesis.plotting import (
    OBSERVED_COLOR,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_marker,
    mouse_points,
)

DRAWS = 1000
SPLITS = 20
RUN = 4
RESPONSE = 3
END = 60
SPEED_STEPS = np.arange(-160, 81, 40)
EARLY = (15, 30)
SETS = ["first", "in-port", "post-exit"]
EDGES = [-480, -320, -160, -120, -80, -40, 0, 40, 80, 120, 160, 200]
STEPS = np.arange(0, 31, 5)


def onset(y, sd):
    """Return the start (ms) of the first `RUN` bins in a row above 1.96 SD."""
    above = np.asarray(y)[..., 40:] > 1.96 * np.asarray(sd)[..., 40:]
    run = np.lib.stride_tricks.sliding_window_view(above, RUN, axis=-1).all(-1)
    return np.where(run.any(-1), run.argmax(-1).astype(float), np.nan)


def step_weights(events, copies, low, high, isolated, least_gap=4):
    """Return weights (draw x event) of flashes - empty slots, one exit step."""
    trial, _, gap, flash, following, exit_ms, _ = events.T
    w = copies[:, np.unique(trial, return_inverse=True)[1]]
    use = (exit_ms >= low) & (exit_ms < high) & (following >= isolated)
    use &= gap >= least_gap
    cell = np.digitize(gap, [4, 5, 7]) * 100 + np.floor(exit_ms / 40) + 20
    out, n = np.zeros(w.shape), np.zeros(len(w))
    for c in np.unique(cell[use]):
        f, s = (use & (cell == c) & (flash == k) for k in (1, 0))
        a, b = w[:, f].sum(1), w[:, s].sum(1)
        ok = (a > 0) & (b > 0)
        out[:, f] = w[:, f] * ok[:, None]
        out[:, s] = -w[:, s] * (ok * a / np.maximum(b, 1))[:, None]
        n += a * ok
    return out / np.where(n > 0, n, np.nan)[:, None]


def window(y, low, high):
    """Return the summed evoked spikes (÷ mean firing rate) from low to high ms."""
    return y[..., 40 + low : 40 + high].sum(-1) / 1000


def own_baseline(y):
    return y - y[..., :40].mean(-1, keepdims=True)


def extract(root):
    """Save the 1 ms spikes of every unit around flashes and empty flash slots.

    Columns of `events` in `sessions`: trial, post-exit, gap (40 ms slots),
    flash 1 / empty 0, time to the next flash, time from the exit, time from the
    first flash (ms); gaps >=120 ms, windows may cross the exit. In `first`:
    trial, time to the next flash, time from the exit (ms), choice (-1 left,
    1 right).
    """
    from thesis.ephys.analyses.glm import dmat, fit
    from thesis.ephys.analyses.glm.flash_context import trial_data

    slot = dmat.FLASH_SLOT_S
    for folder in ("sessions", "first"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    for name in SESSIONS:
        mouse, date = name.split("_", 1)
        t, align, centers, valid, _ = trial_data(mouse, date)
        found = {"sessions": ([], []), "first": ([], [])}

        def add(folder, i, time, event):
            ix = int(np.rint((time - align[i] - centers[0]) / dmat.BINWIDTH_S))
            ix += np.arange(-40, 120)
            if ix[0] >= 0 and ix[-1] < len(centers) and valid[i, ix].all():
                found[folder][0].append(i * len(centers) + ix)
                found[folder][1].append(event)

        for i, trial in enumerate(t.itertuples()):
            times = np.asarray(trial.stim_pulse_times_s)
            at = np.rint((times - times[0]) / slot).astype(int)
            number, leave = int(trial.trial_num), trial.center_exit_s
            following = (times[1] - times[0]) * 1000 if len(times) > 1 else 1e4
            event = [number, following, (times[0] - leave) * 1000, trial.response]
            add("first", i, times[0], event)
            for k in range(3, 25):
                last = at[at < k].max()
                if k - last < 3:
                    continue
                j = np.flatnonzero(at == k)
                # an empty slot keeps the timing offset of the flash before it
                before = times[np.flatnonzero(at == last)[0]]
                time = times[j[0]] if len(j) else before + (k - last) * slot
                later = times[at > k]
                following = (later[0] - time) * 1000 if len(later) else 1e4
                event = [number, time >= leave, k - last, len(j) > 0, following]
                event += [(time - leave) * 1000, (time - align[i]) * 1000]
                add("sessions", i, time, event)
        counts, rates, units = [], [], []
        metadata = dict(subject_name=mouse, session_name=date)
        for u in fit.analysis_units(dict(metadata=metadata), "all"):
            y = fit.build_unit_counts(align, u["spike_times"])
            rate = y[valid.ravel()].mean() / dmat.BINWIDTH_S
            if rate >= 2:
                counts.append(y.astype("uint8"))
                rates.append(rate)
                units.append([u["unit_id"], u["depth"]])
        for folder, (rows, events) in found.items():
            file = root / folder / f"{name}.npz"
            if not file.exists():
                np.savez_compressed(
                    file,
                    spikes=[y[np.array(rows)] for y in counts],
                    rate=rates,
                    events=np.array(events, float),
                    meta=np.array(units, float),
                )
        print(name, len(rates), "units", {k: len(v[0]) for k, v in found.items()})
        flash_line(mouse, date)


def flash_line(mouse, date):
    """Print the source of the flash times and the pulses inside a flash."""
    from labdata.schema import DatasetEvents

    from thesis.ephys.events import _find_sess_ev_sources

    source = _find_sess_ev_sources(mouse, date)["visual_stim"]
    stamps, values = (DatasetEvents.Digital() & source).fetch1(
        "event_timestamps", "event_values"
    )
    print("   flash line:", source["stream_name"], source["event_name"])
    up = np.asarray(stamps)
    if values is not None:
        up = up[np.asarray(values) == 1]
    start = np.flatnonzero(np.r_[True, np.diff(up) > 0.02])
    stop = np.r_[start[1:], len(up)] - 1
    if (stop > start).any():
        length = np.percentile((up[stop] - up[start]) * 1000, [0, 5, 50, 95, 100])
        print("   flash length (ms), 0/5/50/95/100%:", length.round(2))
        print("   time between pulses (ms), median:", np.median(np.diff(up)) * 1000)


def side_check(events, sides, pop, end):
    """Return left and right: flashes, early spikes, SD, onset, 10 %, 25 % time."""
    rng, ids = np.random.default_rng(0), np.unique(events[:, 0])
    out = []
    for side in (-1, 1):
        pick = np.flatnonzero([sides.get(i) == side for i in ids])
        copies = np.zeros((401, len(ids)))
        copies[0, pick] = 1
        n = len(pick)
        copies[1:, pick] = rng.multinomial(n, np.ones(n) / n, 400)
        w = contrast(events, copies, (0, 4))[1]
        y = w @ pop
        early = window(y, *EARLY)
        time = times(y[0], np.nanstd(y[1:], 0), end)
        out.append([(w[0] > 0).sum(), early[0], np.nanstd(early[1:]), *time])
    return np.array(out)


def both_files(root, name):
    d, f = np.load(root / "sessions" / name), np.load(root / "first" / name)
    assert np.allclose(d["rate"], f["rate"]), name
    return d, f


def times(y, sd, end=END):
    """Return onset, 10 % and 25 % time (ms)."""
    parts = [evoked_time(y, q, end, 0) for q in (0.1, 0.25)]
    return np.array([onset(y, sd), *parts])


def session_job(args):
    root, name, isolated = args
    end = 80 if isolated else END
    rng = np.random.default_rng(int(name[7:15]))
    d, f = both_files(root, f"{name}.npz")
    rate, events, fe = d["rate"], d["events"], f["events"]
    late, first = d["spikes"].astype(np.float32), f["spikes"].astype(np.float32)
    pop = (late * (1000 / rate)[:, None, None]).mean(0)  # event x ms
    sides = dict(zip(fe[:, 0], fe[:, 3]))
    speed = read_speed(root / "sessions" / f"{name}.npz")
    moving = [
        2 ** np.nanmedian(speed[use]) if use.any() else np.nan
        for use in (
            (events[:, 5] >= low) & (events[:, 5] < low + 40) & np.isfinite(speed)
            for low in SPEED_STEPS
        )
    ]
    # the first flash: clean, and its window ends before the exit
    good = (fe[:, 1] >= isolated) & (fe[:, 2] < -120)
    first, fe = first[:, good], fe[good]
    first_pop = own_baseline((first * (1000 / rate)[:, None, None]).mean(0))
    ids = np.union1d(events[:, 0], fe[:, 0])
    n = len(ids)
    copies = np.ones((DRAWS + 1, n))
    copies[1:] = rng.multinomial(n, np.ones(n) / n, DRAWS)
    of_late = np.searchsorted(ids, np.unique(events[:, 0]))
    of_first = np.searchsorted(ids, fe[:, 0])
    rule = (isolated, 4)

    def responses(c):
        """Return set x draw x ms population responses, and the own-baseline ones."""
        w = contrast(events, c[:, of_late], rule)
        a = c[:, of_first]
        a = (a / a.sum(1, keepdims=True)) @ first_pop
        plus = w.clip(min=0)
        return np.stack([a, w[0] @ pop, w[1] @ pop]), np.stack(
            [a, *(own_baseline(x @ pop) for x in plus)]
        )

    y, own = responses(copies)
    sd, own_sd = np.nanstd(y[:, 1:], 1), np.nanstd(own[:, 1:], 1)
    real = contrast(events, np.ones((1, len(of_late))), rule)[:, 0]
    count = np.array([len(fe), *((real > 0).sum(1))])
    share = count[2] / count[:2]

    # the same number of flashes as post-exit: a part of the trials
    equal = np.full((3, DRAWS, 3), np.nan)
    for i, q in enumerate(share):
        if q < 1:
            part = (rng.random((DRAWS, n)) < q).astype(float)
            noise = sd[i] * q**-0.5
            equal[:, :, i] = times(responses(part)[0][i], noise, end)
    equal[:, :, 2] = times(y[2, 0], sd[2], end)[:, None]

    # in-port response with the size and the noise of the post-exit response
    scaled = np.full((3, DRAWS, 2), np.nan)
    gains = []
    for i in (0, 1):
        # the size is the largest running sum, as in `evoked_time`
        size = [np.cumsum(y[k, 0, 40 : 40 + end]).max() for k in (i, 2)]
        gains.append(size[1] / size[0])
        sim = gains[-1] * y[i, 0] + y[2, 1:] - np.nanmean(y[2, 1:], 0)
        scaled[:, :, i] = times(sim, sd[2], end)

    steps = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        w = step_weights(events, copies[:, of_late], low, high, isolated)
        z = w @ pop
        steps.append(
            [
                (w[0] > 0).sum(),
                window(z[0], *EARLY),
                np.nanstd(window(z[1:], *EARLY)),
                evoked_time(z[0], 0.25, end, 0),
                np.nanstd(evoked_time(z[1:], 0.25, end, 0)),
                window(z[0], 0, end),
            ]
        )

    # split half: units with early post-exit spikes
    def unit_responses(c):
        w = contrast(events, c[None, of_late], rule)[:, 0]
        a = c[of_first] / max(c[of_first].sum(), 1)
        return np.stack(
            [
                own_baseline(np.einsum("e,uek->uk", a, first) * 1000 / rate[:, None]),
                *(traces(late, rate, x[None])[0] for x in w),
            ]
        )

    some = copies[:301]
    a = some[:, of_first] / some[:, of_first].sum(1, keepdims=True)
    cloud = np.stack(
        [
            own_baseline(traces(first, rate, a)),
            *(traces(late, rate, x) for x in contrast(events, some[:, of_late], rule)),
        ]
    )  # set x draw x unit x ms
    full = cloud[:, 0]
    # half of the trials: the noise is sqrt(2) larger
    cloud = 2**0.5 * (cloud[:, 1:] - np.nanmean(cloud[:, 1:], 1, keepdims=True))
    noise = np.nanstd(window(cloud, *EARLY), 1)
    peak_sd = np.nanstd(bins(cloud), 1)
    z_full = window(full[2], *EARLY) / noise[2] * 2**0.5
    halves, tally, responsive, starts, size = [], [], [], [], []
    for _ in range(SPLITS):
        a = rng.permutation(n) % 2
        pair = [unit_responses(c.astype(float)) for c in (a, 1 - a)]
        if not np.isfinite(pair).all():
            continue
        for x, z in (pair, pair[::-1]):
            keep = ((bins(x) / peak_sd).max(-1) >= RESPONSE).any(0)
            responsive.append(z[:, keep].mean(1))
            spread = np.nanstd(cloud[:, :, keep].mean(2), 1)
            starts.append(onset(responsive[-1], spread))
            size.append(keep.sum())
            early = window(x[2], *EARLY) / noise[2] >= RESPONSE
            if not early.any():
                continue
            halves.append(z[:, early].mean(1))
            mine = window(z[:, early], *EARLY).sum(1) / window(z, *EARLY).sum(1)
            respond = ((bins(x[:2]) / peak_sd[:2]).max(-1) >= RESPONSE).any(0)
            part = window(z[2], *EARLY)
            tally.append(
                [early.sum(), mine[2], respond.mean(), part[respond].sum() / part.sum()]
            )
    mean = np.mean(responsive, 0)
    held = np.array(
        [
            np.where(
                np.isfinite(starts).mean(0) >= 0.5, np.nanmedian(starts, 0), np.nan
            ),
            *(evoked_time(mean, q, end, 0) for q in (0.1, 0.25)),
        ]
    )
    units = dict(
        depth=f["meta"][:, 1],
        unit=f["meta"][:, 0],
        z=z_full,
        early=np.array([window(x, *EARLY) for x in full]).T,
        zero=np.array([window(x, 0, 10) for x in full]).T,
        late=np.array([window(x, 30, 80) for x in full]).T,
        # largest 1 ms bin as a part of the 10 to 30 ms spikes
        sharp=full[2][:, 50:70].max(-1)
        / np.maximum(full[2][:, 50:70].clip(min=0).sum(-1), 1e-9),
    )
    return dict(
        mouse=name[:6],
        n=len(rate),
        count=count,
        y=y[:, 0],
        sd=sd,
        times=times(y[:, 0], sd, end),
        held=held,
        responsive=mean,
        n_responsive=np.mean(size),
        times_sd=np.nanstd(times(y[:, 1:], sd[:, None], end), 2),
        own=times(own[:, 0], own_sd, end),
        false=np.mean(
            [
                np.isfinite(
                    onset(y[:, 1:] - y[:, 1:].mean(1, keepdims=True), sd[:, None])
                )
            ]
        ),
        equal=np.nanmedian(equal, 1),
        scaled=np.nanpercentile(scaled, [2.5, 50, 97.5], 1),
        gains=gains,
        parts=np.array([window(y, a, a + 5) for a in STEPS[:-1]])[:, :, 0],
        parts_sd=np.array([window(y[:, 1:], a, a + 5).std(1) for a in STEPS[:-1]]),
        steps=np.array(steps, float),
        halves=np.mean(halves, 0) if halves else np.full((3, 160), np.nan),
        tally=np.mean(tally, 0) if tally else np.full(4, np.nan),
        units=units,
        sides=side_check(events, sides, pop, end),
        speed=moving,
    )


def mean_sem(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return "too few mice"
    return f"{x.mean():.3g} ± {x.std(ddof=1) / len(x) ** 0.5:.2g} (n={len(x)})"


def report(name, result):
    print(f"\n===== {name}")
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    labels = ["onset", "10% time", "25% time"]
    for r in result:
        print(f"\n{r['mouse']}: {r['n']} units; flashes {SETS}: {r['count'].tolist()}")
        for k, label in enumerate(labels):
            print(
                f"  {label}: {r['times'][k].round(1)} (SD {r['times_sd'][k].round(1)});"
                f" own baseline {r['own'][k].round(1)}; equal flashes"
                f" {r['equal'][k].round(1)}; scaled to post-exit, from first"
                f" {r['scaled'][:, k, 0].round(1)}, from in-port"
                f" {r['scaled'][:, k, 1].round(1)}"
            )
        print(f"  gains {np.round(r['gains'], 2)}; onset in noise {r['false']:.2f}")
        for i, s in enumerate(SETS):
            z = r["parts"][:, i] / r["parts_sd"][:, i]
            print(f"  {s}: spikes in 5 ms steps {r['parts'][:, i]} z {z.round(1)}")
        print("  exit step: flashes, early spikes, SD, 25% time, SD, all spikes")
        for low, high, s in zip(EDGES[:-1], EDGES[1:], r["steps"]):
            print(f"   {low:5d} to {high:4d}: {s[0]:4.0f} {s[1:]}")
        u = r["units"]
        top = np.argsort(-u["z"])[: max((u["z"] >= 4).sum(), 1)]
        print(
            f"  responsive units, held out ({r['n_responsive']:.0f}): onset"
            f" {r['held'][0]}, 10% {r['held'][1].round(1)}, 25% {r['held'][2].round(1)}"
        )
        for side, v in zip(("left", "right"), r["sides"]):
            print(
                f"  {side}: flashes {v[0]:.0f}, early {v[1]:.4f} ± {v[2]:.4f},", end=""
            )
            print(f" onset, 10%, 25% {v[3:].round(1)}")
        print(
            f"  body speed (pixels/s) in 40 ms steps from {SPEED_STEPS[0]} ms:", end=""
        )
        print(np.round(r["speed"], 0))
        t = r["tally"]
        print(
            f"  units with early post-exit spikes: {(u['z'] >= 4).sum()} (>=4 SD);"
            f" held-out {t[0]:.1f} units with {t[1]:.0%} of these spikes."
            f" Units that respond to an in-port flash: {t[2]:.0%} of units,"
            f" {t[3]:.0%} of the early post-exit spikes"
        )
        half = window(r["halves"], *EARLY)
        print(f"   early units, 15-30 ms spikes (held out) {half}")
        half = window(r["halves"], 30, 80)
        print(f"   their 30-80 ms spikes (held out) {half}")
        print("   depth range of all units", np.nanpercentile(u["depth"], [0, 50, 100]))
        print("   unit, depth, z, early x3, 30-80 ms x3, 0-10 ms x3, largest bin")
        for k in top:
            print(
                f"   {u['unit'][k]:.0f} {u['depth'][k]:.0f} {u['z'][k]:.1f}"
                f" {u['early'][k]} {u['late'][k]} {u['zero'][k]} {u['sharp'][k]:.2f}"
            )
    print("\nacross mice")
    for k, label in enumerate(labels):
        for what in ("held", "times", "own", "equal"):
            row = [mean_sem([r[what][k][i] for r in result]) for i in range(3)]
            print(f"  {label}, {what}: {dict(zip(SETS, row))}")
        for a, b in ((2, 1), (2, 0), (1, 0)):
            for what in ("held", "times"):
                d = [r[what][k][a] - r[what][k][b] for r in result]
                text = f"{mean_sem(d)} {np.round(d, 1)}"
                print(f"  {label}, {what}, {SETS[a]} - {SETS[b]}: {text}")
    for j, a in enumerate(STEPS[:-1]):
        row = [mean_sem([r["parts"][j, i] for r in result]) for i in range(3)]
        print(f"  {a}-{a + 5} ms spikes: {dict(zip(SETS, row))}")
    sides = np.array([r["sides"][:, 1] for r in result])
    print("  early spikes left, right:", *map(mean_sem, sides.T), end="")
    print("; left - right", mean_sem(sides[:, 0] - sides[:, 1]))
    for low, high, s in zip(
        EDGES[:-1], EDGES[1:], np.swapaxes([r["steps"] for r in result], 0, 1)
    ):
        print(f"  {low} to {high}: early {mean_sem(s[:, 1])}, 25% {mean_sem(s[:, 3])}")


def legend(ax, texts, x, y):
    """Write one colored label under the other, right-aligned."""
    for i, (text, color) in enumerate(texts):
        ax.text(x, y - 0.085 * i, text, color=color, ha="right", va="top",
                transform=ax.transAxes)  # fmt: skip


def mouse_key(fig, mice, left):
    """Write the marker of each mouse in one row above the panels."""
    for j, mouse in enumerate(mice):
        x = left + 0.095 * j
        fig.add_artist(
            plt.Line2D(
                [x],
                [0.965],
                marker=mouse_marker(mouse),
                color="white",
                mec="0.3",
                ms=6,
                ls="none",
            )  # fmt: skip
        )
        fig.text(x + 0.008, 0.965, mouse, va="center", fontsize=12)


def plot(result, out):
    """Draw two figures: the latency of the three sets, and the exit and the units."""
    orange, green = PERIOD_COLORS.values()
    colors = [OBSERVED_COLOR, orange, green]
    names = list(zip(["first flash", "later in-port", "post-exit"], colors))
    mice = [r["mouse"] for r in result]

    def line(ax, values, color):
        # 2 ms bins for display, not smoothed
        v = np.array(values).reshape(len(values), -1, 2).mean(-1)
        x = np.arange(-40, 120, 2) + 1
        shown = (x > -10) & (x < 60)
        x, v = x[shown], v[:, shown]
        m, e = v.mean(0), v.std(0, ddof=1) / len(v) ** 0.5
        ax.fill_between(x, m - e, m + e, color=color, alpha=0.2, lw=0)
        ax.plot(x, m, color=color, lw=2.2)

    def trace_panel(ax, key, title):
        ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        ax.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
        for i, color in enumerate(colors):
            line(ax, [r[key][i] for r in result], color)
        ax.set(xlim=(-10, 60), xlabel="time from flash (ms)", title=title)
        ax.set_ylabel("flash response\n(÷ mean firing rate)")

    def save(fig, axes, name, left):
        mouse_key(fig, mice, left)
        label_panels(axes, x=-0.17, y=1.04, size=17)
        fig.savefig(out / f"{name}.png", dpi=1600 / 12)
        fig.savefig(out / f"{name}.svg")
        plt.close(fig)

    box = dict(left=0.09, right=0.985, top=0.85, bottom=0.14, wspace=0.28)
    with plt.rc_context(SLIDE_STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.25), gridspec_kw=box)
        trace_panel(a, "responsive", "responsive units")
        legend(a, names, 0.99, 0.98)
        held = np.array([r["held"] for r in result])  # mouse x measure x set
        for i, color in enumerate(colors):
            mouse_points(b, np.arange(3) + (i - 1) * 0.22, held[..., i], mice, color)
        b.set_xticks(
            range(3), ["onset", "10% of\nevoked spikes", "25% of\nevoked spikes"]
        )
        b.set(ylim=(0, None), ylabel="time from flash (ms)", title="responsive units")
        save(fig, (a, b), "flash_latency", 0.62)

        fig, (c, d) = plt.subplots(1, 2, figsize=(12, 5.25), gridspec_kw=box)
        middle = np.add(EDGES[:-1], EDGES[1:]) / 2
        early = np.array([r["steps"][:, 1] for r in result]) * 1000
        for use, color in ((middle < 0, orange), (middle > 0, green)):
            mouse_points(c, middle[use], early[:, use], mice, color)
        c.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        c.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
        c.set(xlabel="flash time from center exit (ms)", title="all units")
        c.set_ylabel("evoked spikes, 15 to 30 ms\n(÷ mean firing rate, x 1000)")
        trace_panel(d, "halves", "units with early post-exit spikes")
        legend(d, names, 0.99, 0.98)
        save(fig, (c, d), "flash_latency_exit", 0.12)


def demo():
    """A larger response has an earlier onset but the same 10 % time."""
    x = np.arange(-40, 120) + 0.5
    shape = np.exp(-((x - 45) ** 2) / (2 * 8**2))
    sd = np.full(160, 0.1)
    noise = np.random.default_rng(0).normal(0, 0.1, (500, 160))
    small, large = (np.nanmedian(times(g * shape + noise, sd), 1) for g in (0.5, 3))
    assert large[0] < small[0] - 4 and abs(large[1] - small[1]) < 3, (small, large)
    assert np.isfinite(onset(noise, sd)).mean() < 0.05
    print("demo passed")


def main(root):
    names = list(SESSIONS)
    with Pool(4) as pool:
        for label, isolated in (("main", 0), ("next flash >=120 ms", 119)):
            result = pool.map(session_job, [(root, n, isolated) for n in names])
            report(label, result)
            if not isolated:
                (root / "flash_latency.pkl").write_bytes(pickle.dumps(result))
                plot(result, root)


if __name__ == "__main__":
    if sys.argv[1] == "--demo":
        demo()
    elif sys.argv[1] == "--extract":
        extract(Path(sys.argv[2]))
    elif sys.argv[1] == "--plot":
        folder = Path(sys.argv[2])
        plot(pickle.loads((folder / "flash_latency.pkl").read_bytes()), folder)
    else:
        main(Path(sys.argv[1]))
