"""Does the early flash peak need a task exit? Test it in passive replay.

After the task, the rig replays the flash trains of earlier trials. There are
no port events to act on and no reward, and the mouse is almost always out of
the center port. If the early post-exit peak comes from the task exit, replay
flashes must look like in-port flashes. If it comes from being out of the port
(view of the LED panel, posture) or from movement, replay must show it too.

Comparison: in-port, post-exit and replay flashes of the same units and
sessions, with the isolated-flash rule of exit_controls (train-first flashes
excluded, gaps of >=120 ms on both sides). Units and normalization are those of
the task (stable units of both signs, >=2 Hz, divided by the task mean rate).
Baseline for replay: the mean of the other replay trains of the session that
have no flash within the gap at the same time from the first flash of the train.
Replay flashes with the mouse in the center port are excluded and counted.
Baseline: every curve (task and replay) is flash minus the no-flash trials or
trains at the same time, so the shared pre-stimulus baseline (-40 to 0 ms before
the first flash) cancels and no other baseline is taken off. The rate before
the first flash of each replay train is in the extracted window (-300 ms on),
but this difference does not need it.
Timing: `peaks.evoked_time`, the time to 25% of the evoked spikes (0-80 ms),
from the raw 1-ms curves. Check `t25_local` removes the mean of the 20 ms before
the flash (the curves start at -20 ms), the earlier rule.
The 5-ms boxcar on the plotted curves is for display only.
Sessions: >=10 isolated replay flashes. Only GRB061 and GRB068 have replay, so
intervals resample trials within session and no test across mice is possible.

Mouse position: body parts from the bottom-view pose model at each flash, in
the sessions with validated frame times. A replay flash is "at the exit place"
when the trunk is inside the range of positions of the post-exit flashes of the
session (+15 pixels) and the body axis points toward the ports as much as in
them. Moving is faster than the lowest quarter of the post-exit flashes.
These groups pool the flashes of the sessions of a mouse.

Order: --extract on the data host with flash_context.jsonl on stdin (save as
results/exit_replay.jsonl); --targets here (save as exit_replay_targets.json);
--frames on the data host with the targets on stdin (save as DIR/frames.json);
--clip DIR with OpenCV (writes clip.avi and clip.json); `dlc-pose` on clip.avi, csv and clip.json into
results/exit_replay_pose; then run with no option for the summary and figure.
"""

import contextlib
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("results")
EDGES = np.arange(-300, 1401)
LAGS = np.arange(-20, 120)  # the same as exit_controls
GAP = 100  # ms; flashes are on a 40 ms grid, so this keeps gaps of >=120 ms


def in_port(entries, exits, t):
    """Return whether the last port event before each time is an entry."""
    entries, exits = np.sort(entries), np.sort(exits)
    i = np.searchsorted(entries, t, "right")
    j = np.searchsorted(exits, t, "right")
    last_in = np.r_[-np.inf, entries][i]
    last_out = np.r_[-np.inf, exits][j]
    return last_in > last_out


def extract():
    from thesis.ephys.analyses.glm import dmat, fit
    from thesis.ephys.analyses.glm.flash_context import trial_data
    from thesis.ephys.events import fetch_session_events
    from thesis.ephys.trials import build_replay_table

    for ref in map(json.loads, sys.stdin):
        m, d = ref["mouse"], ref["date"]
        with contextlib.redirect_stdout(sys.stderr):
            t, align, _, valid, _ = trial_data(m, d)
            replay = build_replay_table(m, d)
            trains = [np.asarray(x, float) for x in replay["stim_pulse_times_s"]]
            trains = [x for x in trains if len(x)]
            if not trains:
                continue
            events, _ = fetch_session_events(
                m, d, allow_incomplete=True, include_frames=False
            )
            first = np.array([x[0] for x in trains])
            total = np.zeros((len(trains), len(EDGES) - 1))
            n, last = 0, -np.inf
            for u in fit.analysis_units(
                dict(metadata=dict(subject_name=m, session_name=d)), "all"
            ):
                spikes = np.sort(np.asarray(u["spike_times"]).ravel())
                last = max(last, spikes[-1])
                scale = (
                    fit.build_unit_counts(align, spikes)[valid.ravel()].mean()
                    / dmat.BINWIDTH_S
                )
                if scale < 2:
                    continue
                edges = first[:, None] + EDGES / 1000
                total += np.diff(np.searchsorted(spikes, edges), axis=1) / scale
                n += 1
            assert n == ref["units"], (m, d, n, ref["units"])
            rows = [
                dict(
                    first_s=x[0],
                    flashes=((x - x[0]) * 1000).tolist(),
                    ports={
                        p: in_port(
                            events[f"{p}_port"], events[f"{p}_port_exit"], x
                        ).tolist()
                        for p in ("left", "center", "right")
                    },
                )
                for x in trains
            ]
        # Drop trains that run past the last spike of the probe recording.
        keep = first + EDGES[-1] / 1000 <= last
        rate = np.round(total[keep] / n * 1000, 2)
        rows = [r for r, k in zip(rows, keep, strict=True) if k]
        print(json.dumps([m, d, n, len(trains), rows, rate.tolist()]), flush=True)


def responses(rows, rate):
    """Return train, flash number, gap before and response of isolated flashes."""
    rate = np.asarray(rate)
    trains = [np.array(r["flashes"]) for r in rows]
    out = []
    for i, f in enumerate(trains):
        for j in range(1, len(f)):
            after = f[j + 1] - f[j] if j + 1 < len(f) else np.inf
            if min(f[j] - f[j - 1], after) < GAP or rows[i]["ports"]["center"][j]:
                continue
            sham = [np.abs(g - f[j]).min() >= GAP for g in trains]
            if sum(sham) < 5:
                continue
            cols = int(np.rint(f[j])) - EDGES[0] + LAGS
            out.append(
                (i, j, f[j] - f[j - 1], rate[i, cols] - rate[sham][:, cols].mean(0))
            )
    return out


def load():
    """Return, per session, the isolated flashes of the three periods."""
    from thesis.ephys.analyses.glm.exit_controls import isolated

    lines = (ROOT / "exit_replay.jsonl").read_text().splitlines()
    replay = {(r[0], r[1]): r for r in map(json.loads, lines)}
    with gzip.open(ROOT / "exit_flash_1ms.jsonl.gz", "rt") as file:
        task = {
            (r[0], r[1]): r for r in map(json.loads, file) if (r[0], r[1]) in replay
        }
    lines = (ROOT / "flash_trains.jsonl").read_text().splitlines()
    clock = {(r[0], r[1]): r[2] for r in map(json.loads, lines)}
    out = {}
    for key, (_, _, units, total, rows, rate) in replay.items():
        found = responses(rows, rate) if rows else []
        if len(found) < 10:
            print("too few replay flashes", key, len(found), file=sys.stderr)
            continue
        trials = task[key][2]
        onset, trial, gap, resp = isolated(trials, task[key][3], GAP)
        times = []
        for x, i in zip(onset, trial, strict=True):
            f = np.array(trials[i]["flashes"])
            absolute = np.array(clock[key][str(trials[i]["trial"])])
            assert len(f) == len(absolute)
            np.testing.assert_allclose(np.diff(f), np.diff(absolute) * 1000, atol=0.01)
            times.append(absolute[np.abs(f - x).argmin()])
        out[key] = dict(
            units=units,
            trains=total,
            period=np.r_[np.where(onset < 0, 0, 1), np.full(len(found), 2)],
            block=np.r_[trial, [r[0] for r in found]].astype(int),
            time=np.r_[
                times,
                [
                    rows[i]["first_s"] + rows[i]["flashes"][j] / 1000
                    for i, j, *_ in found
                ],
            ],
            gap=np.r_[gap, [r[2] for r in found]],
            response=np.vstack([resp, [r[3] for r in found]]),
        )
    return out


def frames():
    """Find the video frames at -40, 0 and +40 ms from each flash."""
    with contextlib.redirect_stdout(sys.stderr):
        from labdata.utils import prefs

        from thesis.ephys.preprocessing.audit_camera_pulses import align_video_frames
    out = []
    for m, d, times in json.load(sys.stdin):
        folder = Path(prefs["local_paths"][0]) / m / d / "chipmunk"
        (video,) = folder.glob("*BottomView*.avi")
        try:
            with contextlib.redirect_stdout(sys.stderr):
                clock, _, _ = align_video_frames(m, d)
        except Exception as error:
            print(m, d, "no frame times:", error, file=sys.stderr, flush=True)
            continue
        want = np.array(times)[:, None] + np.array([-0.04, 0, 0.04])
        right = np.clip(np.searchsorted(clock, want), 1, len(clock) - 1)
        index = right - (want - clock[right - 1] < clock[right] - want)
        ok = (np.abs(clock[index] - want) < 0.008).all(1)
        out.append(
            [m, d, str(video), ok.tolist(), index.tolist(), clock[index].tolist()]
        )
    print(json.dumps(out))


def clip(folder):
    """Write the frames found by `frames` to one clip (needs OpenCV only)."""
    import cv2

    writer = cv2.VideoWriter(
        str(folder / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 80, (640, 512)
    )
    log, count = [], 0
    for m, d, video, ok, index, clock in json.loads(
        (folder / "frames.json").read_text()
    ):
        needed = np.unique(np.array(index)[ok])
        position = {}
        capture = cv2.VideoCapture(video)
        for i in range(needed[-1] + 1):
            assert capture.grab(), (m, d, i)
            if i != needed[len(position)]:
                continue
            frame = capture.retrieve()[1]
            assert frame.shape == (512, 640, 3)
            writer.write(frame)
            position[i] = count
            count += 1
        capture.release()
        rows = [[position.get(i, -1) for i in row] for row in index]
        log.append([m, d, ok, rows, clock])
        print(m, d, len(ok), sum(ok), count, flush=True)
    writer.release()
    (folder / "clip.json").write_text(json.dumps(log))


def pose(folder, sessions):
    """Return body position, heading to the center port and speed per flash.

    Position is the trunk center (pixels). Heading is the angle between the
    body axis (tail base to trunk center) and the direction from the trunk to
    the center port, 0 when the mouse faces the port and the LED panel above it.
    """
    (path,) = folder.glob("clipDLC*.csv")
    head = path.read_text().splitlines()[1:3]
    names = [f"{a}_{b}" for a, b in zip(*(h.split(",") for h in head), strict=True)]
    table = np.loadtxt(path, delimiter=",", skiprows=3)

    def part(name):
        xy = table[:, [names.index(f"{name}_{c}") for c in "xy"]].copy()
        xy[table[:, names.index(f"{name}_likelihood")] < 0.4] = np.nan
        return xy

    body, tail, nose = part("body_mid"), part("tail_base"), part("nose")
    out = {}
    for m, d, ok, rows, clock in json.loads((folder / "clip.json").read_text()):
        data = sessions[m, d]
        rows, clock = np.array(rows), np.array(clock)
        xy = body[rows]
        speed = np.linalg.norm(xy[:, 2] - xy[:, 0], axis=1) / (
            clock[:, 2] - clock[:, 0]
        )
        axis = xy[:, 1] - tail[rows[:, 1]]
        out[m, d] = dict(
            xy=xy[:, 1], axis=axis, speed=speed, nose=nose[rows[:, 1]], ok=np.array(ok)
        )
        assert len(ok) == len(data["period"])
    return out


def average(sessions, masks, draws=None):
    """Mean response per mouse: flashes within session, then sessions."""
    out = {}
    for key, data in sessions.items():
        mask = masks[key]
        if mask.sum() < 5:
            continue
        resp = data["response"][mask]
        if draws is None:
            curve = resp.mean(0)
        else:
            w = draws[key][:, data["block"][mask] + (data["period"][mask] == 2) * 10000]
            with np.errstate(invalid="ignore"):
                curve = w @ resp / w.sum(1)[:, None]
        out.setdefault(key[0], []).append(curve)
    return {m: np.nanmean(v, 0) for m, v in out.items()}


def resample(sessions, n, rng):
    """Draw trials and replay trains with replacement within each session."""
    draws = {}
    for key, data in sessions.items():
        w = np.zeros((n, 20000))
        for replay, offset in ((False, 0), (True, 10000)):
            blocks = np.unique(data["block"][(data["period"] == 2) == replay])
            picks = rng.multinomial(
                len(blocks), np.full(len(blocks), 1 / len(blocks)), n
            )
            w[:, blocks + offset] = picks
        draws[key] = w
    return draws


def place(sessions, poses):
    """Return, per session, whether each flash is at the exit place, and moving."""
    out = {}
    for key, p in poses.items():
        after = sessions[key]["period"] == 1
        angle = np.abs(np.degrees(np.arctan2(p["axis"][:, 0], -p["axis"][:, 1])))
        low, high = np.nanmin(p["xy"][after], 0), np.nanmax(p["xy"][after], 0)
        near = ((p["xy"] >= low - 15) & (p["xy"] <= high + 15)).all(1)
        out[key] = dict(
            near=near & (angle <= np.nanmax(angle[after])),
            fast=p["speed"] >= np.nanpercentile(p["speed"][after], 25),
            known=np.isfinite(angle) & np.isfinite(p["speed"]),
        )
    return out


GROUPS = {
    "in-port": lambda t, q: t == 0,
    "post-exit": lambda t, q: t == 1,
    "replay, exit place": lambda t, q: (t == 2) & q["known"] & q["near"],
    "replay, elsewhere, moving": lambda t, q: (
        (t == 2) & q["known"] & ~q["near"] & q["fast"]
    ),
    "replay, elsewhere, still": lambda t, q: (
        (t == 2) & q["known"] & ~q["near"] & ~q["fast"]
    ),
}


def evoked(curve, fraction=0.25, end_ms=80, baseline=0):
    """`peaks.evoked_time` for curves from LAGS[0]: repeat the 20 bins
    before the flash to fill its 40 ms of noise estimate (same mean and SD).

    The curves are flash minus no-flash trials, so the shared pre-stimulus
    baseline cancels (`baseline=0`). `baseline=None` takes the mean of the
    20 ms before the flash instead (the check).
    """
    from thesis.ephys.analyses.glm.peaks import evoked_time

    curve = np.asarray(curve, float)
    return evoked_time(
        np.concatenate([curve[..., LAGS < 0], curve], -1), fraction, end_ms, baseline
    )


def main(n_boot=2000):
    from thesis.ephys.analyses.glm.exit_controls import index, window

    rng = np.random.default_rng(417)
    sessions = load()
    draws = resample(sessions, n_boot, rng)
    poses = pose(ROOT / "exit_replay_pose", sessions)
    places = place(sessions, poses)
    measures = dict(
        early=lambda c: window(c, 20),
        late=lambda c: window(c, 60),
        index=index,
        t25=evoked,
        # Checks of the timing: other fractions and ends of the sum.
        t10=lambda c: evoked(c, 0.10),
        t50=lambda c: evoked(c, 0.50),
        t25_to70=lambda c: evoked(c, end_ms=70),
        t25_to100=lambda c: evoked(c, end_ms=100),
        t25_local=lambda c: evoked(c, baseline=None),
    )

    def interval(v):
        return np.nanpercentile(v, [2.5, 97.5], axis=0).tolist()

    report = {}
    periods = ("in-port", "post-exit", "replay")
    curves, boots = {}, {}
    for i, name in enumerate(periods):
        masks = {k: v["period"] == i for k, v in sessions.items()}
        curves[name] = average(sessions, masks)
        boots[name] = average(sessions, masks, draws)
    for m in sorted(curves["replay"]):
        mine = {k: v for k, v in sessions.items() if k[0] == m}
        r = report[m] = dict(
            sessions=[k[1] for k in mine], periods={}, groups={}, differences={}
        )
        for i, name in enumerate(periods):
            r["periods"][name] = dict(
                flashes=int(sum((v["period"] == i).sum() for v in mine.values())),
                curve=curves[name][m].tolist(),
                curve_ci=interval(boots[name][m]),
                # Share of draws without a t25 (no response above noise).
                no_t25=float(np.isnan(evoked(boots[name][m])).mean()),
                **{
                    k: [float(f(curves[name][m])), *interval(f(boots[name][m]))]
                    for k, f in measures.items()
                },
            )
        for a, b in (
            ("post-exit", "in-port"),
            ("replay", "in-port"),
            ("replay", "post-exit"),
        ):
            r["differences"][f"{a} - {b}"] = {
                k: [
                    float(f(curves[a][m]) - f(curves[b][m])),
                    *interval(f(boots[a][m]) - f(boots[b][m])),
                ]
                for k, f in measures.items()
            }
        samples = {}
        for name, pick in GROUPS.items():
            top, bottom, values = 0, 0, []
            for k, v in mine.items():
                if k not in places:
                    continue
                mask = pick(v["period"], places[k])
                early = window(v["response"][mask], 20)
                w = draws[k][:, v["block"][mask] + (v["period"][mask] == 2) * 10000]
                top, bottom = top + w @ early, bottom + w.sum(1)
                values.extend(early)
            samples[name] = top / bottom
            r["groups"][name] = [
                len(values),
                float(np.mean(values)),
                *interval(samples[name]),
            ]
        for other in ("post-exit", "in-port", "replay, elsewhere, moving"):
            name = "replay, exit place"
            r["groups"][f"{name} - {other}"] = [
                r["groups"][name][1] - r["groups"][other][1],
                *interval(samples[name] - samples[other]),
            ]
        r["xy"] = {
            name: np.vstack(
                [
                    poses[k]["xy"][v["period"] == i]
                    for k, v in mine.items()
                    if k in poses
                ]
            ).tolist()
            for i, name in enumerate(periods)
        }
    (ROOT / "exit_replay.json").write_text(json.dumps(report))
    for m, r in report.items():
        print(m, r["sessions"])
        for part in ("periods", "differences", "groups"):
            for name, v in r[part].items():
                if isinstance(v, dict):
                    v = {
                        k: np.round(x, 2).tolist()
                        for k, x in v.items()
                        if k in measures
                    }
                else:
                    v = np.round(v, 2).tolist()
                print(
                    "  ",
                    name,
                    r[part][name].get("flashes", "") if part == "periods" else "",
                    v,
                )
    plot(report)


def plot(report):
    import matplotlib.pyplot as plt

    from thesis.ephys.analyses.glm.exit_controls import EXIT, PORT
    from thesis.plotting import (
        OBSERVED_COLOR,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        mouse_marker,
        save_figure,
    )

    colors = {"in-port": PORT, "post-exit": EXIT, "replay": OBSERVED_COLOR}
    smooth = np.ones(5) / 5
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(
            2, 3, figsize=(13.5, 8), gridspec_kw={"width_ratios": [1.1, 1, 1.5]}
        )
        fig.subplots_adjust(wspace=0.42, hspace=0.36)
        axes[1, 0].sharey(axes[0, 0])
        axes[1, 2].sharey(axes[0, 2])
        for row, (m, r) in zip(axes, report.items(), strict=True):
            ax = row[0]
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
            for i, (name, p) in enumerate(r["periods"].items()):
                y, a, b = (
                    np.convolve(v, smooth, "same")[2:-2]
                    for v in (p["curve"], *p["curve_ci"])
                )
                ax.fill_between(LAGS[2:-2], a, b, color=colors[name], alpha=0.2, lw=0)
                ax.plot(LAGS[2:-2], y, color=colors[name], lw=2.2)
                if m == min(report):
                    ax.text(
                        0.98,
                        0.97 - 0.11 * i,
                        name,
                        color=colors[name],
                        ha="right",
                        va="top",
                        transform=ax.transAxes,
                    )
            ax.set(xlim=(-20, 120), xticks=[0, 50, 100])
            ax.set_ylabel("firing above no-flash\ntrains (÷ mean rate)")
            ax.set_title(f"{m}, {len(r['sessions'])} sessions", pad=8)

            ax = row[1]
            for name in ("replay", "post-exit"):
                xy = np.array(r["xy"][name])
                ax.scatter(*xy.T, s=14, color=colors[name], alpha=0.5, lw=0)
            ax.set(xlim=(0, 640), ylim=(512, 0), aspect="equal", xticks=[], yticks=[])
            ax.spines[["top", "right"]].set_visible(True)
            ax.text(320, 20, "ports and LED panel", ha="center", va="top", fontsize=12)

            ax = row[2]
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            for i, name in enumerate(GROUPS):
                n, value, a, b = r["groups"][name]
                c = colors[name.split(",")[0]]
                ax.vlines(i, a, b, color=c, lw=1.8)
                ax.plot(i, value, mouse_marker(m), mfc="white", mec=c, mew=1.6, ms=9)
                ax.text(i, b + 0.05, n, ha="center", fontsize=12, color=c)
            ax.set_xticks(
                range(5),
                [
                    "in-port",
                    "post-exit",
                    "replay:\nexit\nplace",
                    "replay:\naway,\nmoving",
                    "replay:\naway,\nstill",
                ],
                fontsize=11,
            )
            ax.set(
                ylim=(-0.12, 1.95),
                xlim=(-0.5, 4.5),
                ylabel="response 20-40 ms\nafter flash (÷ mean rate)",
            )
        axes[1, 0].set_xlabel("time from flash (ms)")
        axes[1, 1].set_xlabel("trunk position at the flash\n(camera below the floor)")
        label_panels(axes[0], x=-0.24, y=1.03, size=17)
        save_figure(fig, Path("figures/exit_replay"))


if __name__ == "__main__":
    if "--extract" in sys.argv:
        extract()
    elif "--targets" in sys.argv:
        print(json.dumps([[*k, v["time"].tolist()] for k, v in load().items()]))
    elif "--frames" in sys.argv:
        frames()
    elif "--clip" in sys.argv:
        clip(Path(sys.argv[-1]))
    else:
        main()
