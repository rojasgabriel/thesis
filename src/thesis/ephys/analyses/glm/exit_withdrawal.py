"""Does the early flash peak grow before the head starts to leave the port?

The head is inside the port until after the exit signal, so the bottom-view pose
model cannot see it (nose and head base are found in <5% of the frames). The
withdrawal is decoded from the image around the port instead: neck, chest, paws
and the headstage when it is visible.

Withdrawal score, per session: ridge regression on the change of the image over
150 ms, frames 20 to 100 ms after the exit against in-port frames (-300 to -120
ms), five folds of whole trials. Every score comes from a fold that did not see
the trial. 0 = median in-port frame, 1 = median frame 20 to 100 ms after exit.
The score at a flash is that of the frame 12 ms after its onset (pulse 15 ms).

Comparison: response 20-40 ms after isolated flashes near the exit whose score
is not above the median in-port flash of the session, against in-port flashes
(-440 to -120 ms) under the same limit. If it is larger, the withdrawal that the
camera can see is not its cause. A head rotation or an eye movement hidden by
the port is not seen. Outcome: at most 5 flashes per mouse pass the limit in the
last 40 ms before the exit, so this test is not possible. The figure shows the
time course of the score and of the response, and the response of the flashes
80 to 0 ms before the exit against their score (exploratory, score and time from
exit are correlated; the joint fit holds one constant for the other). Flash rule, units and normalization: exit_emergence.
21 sessions, 3 mice with bottom-view video. Intervals resample trials within
session; tests use the mice.

Order: --decode K, then --score K, for each line K of emergence_frames.jsonl on
the data host (images/ holds the frames, about 200 MB per session; scores go to
results/exit_withdrawal/); then no option.
"""

import gzip
import json
import subprocess as sp
import sys
from pathlib import Path

import numpy as np

ROOT = Path("results")
BOX = (300, 220, 160, 50)  # width, height, left, top: the center port and below
LAG = 12  # frames, 150 ms
PORT_TIME, OUT_TIME = (-300, -120), (20, 100)


def session(k):
    lines = (ROOT / "emergence_frames.jsonl").read_text().splitlines()
    m, d, path, total, index, t = json.loads(lines[k])
    return m, d, path, total, np.array(index), np.array(t) * 1000


def decode(k):
    m, d, path, total, index, _ = session(k)
    want = np.unique(index)
    w, h, left, top = BOX
    images = np.empty((len(want), h // 2, w // 2), np.uint8)
    command = ["ffmpeg", "-loglevel", "fatal", "-threads", "3", "-i", path]
    command += ["-vf", f"format=gray,crop={w}:{h}:{left}:{top}", "-vsync", "0"]
    n = done = 0
    with sp.Popen([*command, "-f", "rawvideo", "-"], stdout=sp.PIPE) as video:
        while len(data := video.stdout.read(w * h)) == w * h:
            if done < len(want) and n == want[done]:
                image = np.frombuffer(data, np.uint8).reshape(h // 2, 2, w // 2, 2)
                images[done] = image.mean((1, 3))
                done += 1
            n += 1
    assert n == total and done == len(want), (n, total, done)
    Path("images").mkdir(exist_ok=True)
    np.save(f"images/{m}_{d}.npy", images)
    print(m, d, images.shape, flush=True)


def auc(a, b):
    """Return the probability that a value of b is above a value of a."""
    from scipy.stats import rankdata

    rank = rankdata(np.r_[a, b])[len(a) :]
    return (rank.sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))


def score(k):
    m, d, _, _, index, t = session(k)
    images = np.load(f"images/{m}_{d}.npy").astype(np.float32)
    images = images.reshape(len(images), -1)
    images /= images.mean()
    inverse = np.unique(index, return_inverse=True)[1].reshape(index.shape)
    port = (t >= PORT_TIME[0]) & (t < PORT_TIME[1])
    out = (t >= OUT_TIME[0]) & (t < OUT_TIME[1])
    use = port | out
    fold = np.random.default_rng(417).permutation(len(index)) % 5
    scores = np.full(index.shape, np.nan)
    for f in range(5):
        i, j = np.nonzero(use & (fold != f)[:, None])
        x = images[inverse[i, j]] - images[inverse[i, j - LAG]]
        label = out[i, j]
        weight = np.where(label, 0.5 / label.sum(), 0.5 / (~label).sum())
        center = weight @ x
        root = np.sqrt(weight * len(x))[:, None]
        a = (x - center) * root
        kernel = a @ a.T
        kernel[np.diag_indices(len(x))] += 0.3 * np.trace(kernel) / len(x)
        beta = a.T @ np.linalg.solve(kernel, (label - 0.5) * root.ravel())
        for row in np.flatnonzero(fold == f):
            z = images[inverse[row]]
            scores[row, LAG:] = (z[LAG:] - z[:-LAG] - center) @ beta
    low, high = np.median(scores[port]), np.median(scores[out])
    scores = (scores - low) / (high - low)
    (ROOT / "exit_withdrawal").mkdir(exist_ok=True)
    np.save(ROOT / "exit_withdrawal" / f"{m}_{d}.npy", scores.astype(np.float32))
    middle = t.mean(0)
    curve = {
        int(c): round(auc(scores[port], scores[:, np.abs(middle - c).argmin()]), 2)
        for c in (-350, -100, -75, -50, -25, 0, 25, 50, 75, 100, 150)
    }
    print(m, d, "AUC", curve, flush=True)


WINDOWS = {
    "in-port": (-440, -120),
    "-120 to -80": (-120, -80),
    "-80 to -40": (-80, -40),
    "-40 to 0": (-40, 0),
    "0 to 40": (0, 40),
    "40 to 80": (40, 80),
    "80 to 180": (80, 180),
    "-40 to 40": (-40, 40),
}
BINS = np.arange(-400, 161, 40)
SCORES = (-np.inf, 0, 0.3, 0.7, np.inf)


def load():
    """Return, per mouse, the isolated flashes and the scores of its sessions."""
    from thesis.ephys.analyses.glm.exit_controls import GAPS, isolated

    clock = {}
    for line in (ROOT / "emergence_frames.jsonl").read_text().splitlines():
        r = json.loads(line)
        clock[r[0], r[1]] = np.array(r[5]) * 1000
    out = {}
    with gzip.open(ROOT / "exit_flash_1ms.jsonl.gz", "rt") as file:
        for m, d, trials, y in map(json.loads, file):
            if (m, d) not in clock:
                continue
            t = clock[m, d]
            scores = np.load(ROOT / "exit_withdrawal" / f"{m}_{d}.npy")
            assert len(t) == len(trials) == len(scores)
            x, trial, _, resp = isolated(trials, y, GAPS[0], crossing=True)
            frame = np.abs(t[trial] - x[:, None] - 12).argmin(1)
            assert np.abs(t[trial, frame] - x - 12).max() < 8
            score = scores[trial, frame]
            limit = np.nanmedian(score[(x >= -440) & (x < -120)])
            out.setdefault(m, []).append(
                dict(
                    date=d,
                    x=x,
                    trial=trial,
                    trials=len(trials),
                    response=resp,
                    score=score,
                    still=score <= limit,
                    t=t.mean(0),
                    scores=scores,
                )
            )
    return out


def main(n_boot=2000):
    from thesis.ephys.analyses.glm.exit_controls import window
    from thesis.ephys.analyses.glm.flash_speed import summary

    rng = np.random.default_rng(417)
    report = {}
    for m, sessions in load().items():
        x, resp, score, still = (
            np.concatenate([s[k] for s in sessions])
            for k in ("x", "response", "score", "still")
        )
        w = [
            rng.multinomial(s["trials"], np.full(s["trials"], 1 / s["trials"]), n_boot)
            for s in sessions
        ]
        w = np.hstack([v[:, s["trial"]] for v, s in zip(w, sessions, strict=True)])
        early = window(resp, 20)

        def mean(mask, v=early, w=w):
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = (w[:, mask] @ v[mask]).T / w[:, mask].sum(1)
            return v[mask].mean(0), boot.T

        def row(value, boot):
            return [float(value), *np.nanpercentile(boot, [2.5, 97.5])]

        def curve(f):
            """Average a function of one frame of a session over the sessions."""
            return np.mean(
                [[f(s, j) for j in range(LAG, len(s["t"]))] for s in sessions], 0
            ).tolist()

        def against_port(s, j):
            port = (s["t"] >= PORT_TIME[0]) & (s["t"] < PORT_TIME[1])
            return auc(s["scores"][:, port].ravel(), s["scores"][:, j])

        r = report[m] = dict(
            sessions=[s["date"] for s in sessions],
            t=np.mean([s["t"] for s in sessions], 0)[LAG:].tolist(),
            auc=curve(against_port),
            score=[
                curve(lambda s, j, q=q: np.percentile(s["scores"][:, j], q))
                for q in (25, 50, 75)
            ],
            windows={},
        )
        ref = mean((x >= -440) & (x < -120) & still)
        for k, (a, b) in WINDOWS.items():
            inside = (x >= a) & (x < b)
            g = r["windows"][k] = dict(score=float(np.median(score[inside])))
            for part, mask in (
                ("still", inside & still),
                ("leaving", inside & ~still),
            ):
                if mask.sum() < 5:
                    continue
                v = mean(mask)
                g[part] = dict(
                    flashes=int(mask.sum()),
                    early=row(*v),
                    change=row(v[0] - ref[0], v[1] - ref[1]),
                )
        port = mean((x >= -440) & (x < -120))
        r["port"] = row(*port)
        r["curve"] = [row(*mean((x >= a) & (x < a + 40))) for a in BINS[:-1].tolist()]
        r["by_score"] = []
        for a, b in zip(SCORES[:-1], SCORES[1:], strict=True):
            mask = (x >= -80) & (x < 0) & (score > a) & (score <= b)
            if mask.sum() >= 5:
                v = mean(mask)
                r["by_score"].append(
                    [
                        float(np.median(score[mask])),
                        int(mask.sum()),
                        float(np.median(x[mask])),
                        *row(*v),
                        *row(v[0] - port[0], v[1] - port[1]),
                    ]
                )
        # Joint fit on the same flashes: time from exit and withdrawal score.
        near = (x >= -120) & (x < 60)
        design = np.column_stack([np.ones(near.sum()), x[near] / 40, score[near]])

        def fit(v, design=design, y=early[near]):
            a = design * v[:, None]
            return np.linalg.lstsq(a.T @ design, a.T @ y, rcond=None)[0]

        beta, boot = fit(np.ones(near.sum())), np.array([fit(v) for v in w[:, near]])
        r["joint"] = {
            k: row(beta[i], boot[:, i])
            for i, k in ((1, "40 ms later"), (2, "full withdrawal"))
        }
        r["trace"] = {}
        for k, mask in {
            "in-port": (x >= -440) & (x < -120) & still,
            "near": (x >= -40) & (x < 40) & still,
            "post-exit": (x >= 40) & (x < 180),
        }.items():
            v, boot = mean(mask, resp)
            r["trace"][k] = [
                v.tolist(),
                *np.nanpercentile(boot, [2.5, 97.5], 0).tolist(),
            ]
    tests = {}
    for k in WINDOWS:
        for part in ("still", "leaving"):
            rows = [r["windows"][k].get(part) for r in report.values()]
            if k != "in-port" and all(rows):
                tests[f"{k}, {part}"] = summary([v["change"][0] for v in rows])
    (ROOT / "exit_withdrawal.json").write_text(
        json.dumps(
            dict(mice=report, tests=tests), default=lambda v: np.asarray(v).tolist()
        )
    )
    for m, r in report.items():
        print(m)
        print(
            "   AUC",
            [(round(a), round(b, 2)) for a, b in zip(r["t"], r["auc"], strict=True)][
                ::3
            ],
        )
        for k, g in r["windows"].items():
            print("  ", k, "median score", round(g["score"], 2))
            for part in ("still", "leaving"):
                if part in g:
                    v = g[part]
                    print(
                        "     ",
                        part,
                        v["flashes"],
                        np.round(v["early"], 2),
                        np.round(v["change"], 2),
                    )
        for k, v in r["joint"].items():
            print("   joint", k, np.round(v, 2))
        for v in r["by_score"]:
            print("   score, n, time, early, change", np.round(v, 2))
    for k, v in tests.items():
        print(k, *(np.round(v[i], 3) for i in ("mice", "mean", "ci", "p")))
    plot(report)


def plot(report):
    import matplotlib.pyplot as plt

    from thesis.ephys.analyses.glm.exit_controls import EXIT, PORT
    from thesis.plotting import mouse_marker

    plt.rcParams.update(
        {
            "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 11,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(3, 3, figsize=(10, 9.2), sharey="row")
    fig.subplots_adjust(
        left=0.1, right=0.98, top=0.95, bottom=0.07, hspace=0.45, wspace=0.14
    )
    for j, (m, r) in enumerate(sorted(report.items())):
        ax, t = axes[0, j], np.array(r["t"])
        ax.axhline(0, color=".75", lw=0.8)
        ax.axvline(0, color=".4", lw=0.9, ls="--")
        low, middle, high = np.array(r["score"])
        ax.fill_between(t, low, high, color="k", alpha=0.18, lw=0)
        ax.plot(t, middle, color="k", lw=1.8)
        ax.set_title(m, loc="left", size=11, weight="bold")
        ax.set(xlim=(-400, 170), xticks=[-400, -200, 0], xlabel="time from exit (ms)")

        ax = axes[1, j]
        ax.axhspan(*r["port"][1:], color=PORT, alpha=0.18, lw=0)
        ax.axvline(0, color=".4", lw=0.9, ls="--")
        for x, (v, a, b) in zip(BINS[:-1] + 20, r["curve"], strict=True):
            c = EXIT if x > 0 else PORT
            ax.plot([x, x], [a, b], color=c, lw=1.2)
            ax.plot(x, v, mouse_marker(m), color=c, ms=5.5)
        ax.set(
            xlim=(-400, 170), xticks=[-400, -200, 0], xlabel="flash time from exit (ms)"
        )

        ax = axes[2, j]
        ax.axhspan(*r["port"][1:], color=PORT, alpha=0.18, lw=0)
        for x, n, _, v, a, b, *_ in r["by_score"]:
            ax.plot([x, x], [a, b], color=PORT, lw=1.5)
            ax.plot(x, v, mouse_marker(m), color=PORT, ms=6.5)
            ax.text(x, b + 0.04, n, ha="center", size=9, color=PORT)
        ax.set(
            xlim=(-0.45, 1.25),
            xticks=[0, 0.5, 1],
            xlabel="withdrawal score at the flash",
        )
    axes[0, 0].set_ylabel("withdrawal score\n(median trial, middle 50%)")
    axes[1, 0].set_ylabel("response 20–40 ms after flash\n(÷ unit mean rate)")
    axes[2, 0].set_ylabel("response, flashes in the last\n80 ms before exit")
    axes[1, 0].text(-385, 1.45, "in-port", color=PORT, weight="bold")
    axes[1, 0].text(-385, 1.27, "post-exit", color=EXIT, weight="bold")
    for ax, letter in zip(axes[:, 0], "abc", strict=True):
        ax.text(-0.28, 1.07, letter, transform=ax.transAxes, weight="bold", size=15)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/exit_withdrawal.svg")
    plt.close(fig)


if __name__ == "__main__":
    if "--decode" in sys.argv:
        decode(int(sys.argv[-1]))
    elif "--score" in sys.argv:
        score(int(sys.argv[-1]))
    else:
        main()
