"""Measure bottom-view feature speed around each post-exit flash in flash_overlap.

Use targets locally to export aligned flash times. Pipe these to frames
on the data host, then pipe that JSONL to decode and speed (in the same
scratch directory). speed requires OpenCV and accepts an optional folder of
median camera backgrounds and a DLC CSV for validation. Decoding uses frame
numbers, never video container timestamps. The output is in original pixels/s.
"""

import argparse
import contextlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def targets():
    from thesis.ephys.analyses.glm.flash_exit_time import ROOT, load_sessions

    s = load_sessions()
    with (ROOT / "flash_trains.jsonl").open() as f:
        print(
            json.dumps(
                [
                    [m, d, [t[str(int(r[0]))][0] + r[4] / 1000 for r in s[m, d]]]
                    for m, d, t in map(json.loads, f)
                ]
            )
        )


def frames():
    with contextlib.redirect_stdout(sys.stderr):
        from labdata.utils import prefs

        from thesis.ephys.preprocessing.audit_camera_pulses import align_video_frames
    for m, d, t in json.load(sys.stdin):
        try:
            videos = list(
                (Path(prefs["local_paths"][0]) / m / d / "chipmunk").glob(
                    "*Bottom*.avi"
                )
            )
            if len(videos) != 1:
                raise ValueError(str(videos))
            with contextlib.redirect_stdout(sys.stderr):
                f, _, _ = align_video_frames(m, d)
            ix = np.searchsorted(
                f, np.array(t)[:, None] + np.array([-0.08, -0.04, 0, 0.04, 0.08])
            )
            ix = np.clip(ix, 1, len(f) - 1)
            ix -= abs(
                f[ix - 1]
                - np.array(t)[:, None]
                - np.array([-0.08, -0.04, 0, 0.04, 0.08])
            ) < abs(
                f[ix] - np.array(t)[:, None] - np.array([-0.08, -0.04, 0, 0.04, 0.08])
            )
            print(
                json.dumps(
                    [
                        m,
                        d,
                        str(videos[0]),
                        len(f),
                        ix.tolist(),
                        (f[ix] - np.array(t)[:, None]).tolist(),
                    ]
                ),
                flush=True,
            )
        except Exception as e:
            print(json.dumps([m, d, str(e)]), flush=True)


def decode(r):
    if len(r) < 6:
        return
    m, d, path, n, ix, dt = r

    frames, inv = np.unique(ix, return_inverse=True)
    out = np.empty((len(frames), 128, 160), np.uint8)
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            path,
            "-filter_threads",
            "1",
            "-vf",
            "scale=160:128:flags=fast_bilinear,format=gray",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=subprocess.PIPE,
    ) as p:
        offset = 0
        while data := p.stdout.read(160 * 128 * 64):
            chunk = np.frombuffer(data, np.uint8).reshape(-1, 128, 160)
            a, b = np.searchsorted(frames, [offset, offset + len(chunk)])
            out[a:b] = chunk[frames[a:b] - offset]
            offset += len(chunk)
        if p.wait() or offset != n:
            raise ValueError((offset, n))
    np.savez(m + d, images=out, idx=inv.reshape(-1, 5), dt=dt)
    print(m, d, n, flush=True)


def background(video, n, bg):
    import cv2

    if bg and bg.exists():
        return cv2.resize(cv2.imread(str(bg), 0), (160, 128))
    cap = cv2.VideoCapture(video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    sample = []
    for i in np.linspace(0, n - 200, 61, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            sample.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 128)))
    cap.release()
    if len(sample) < 30:
        raise ValueError("Insufficient background frames")
    return np.median(sample, 0).astype(np.uint8)


def speed(r, bg_dir, dlc):
    import cv2

    cv2.setNumThreads(1)
    m, d, video, n, ix, dt = r
    z = np.load(m + d + ".npz")
    idx = z["idx"]
    images = z["images"]
    dt = np.array(dt)
    assert np.max(abs(dt - np.arange(-2, 3) * 0.04)) < 0.008
    np.testing.assert_allclose(z["dt"], dt)
    np.testing.assert_equal(np.unique(ix)[idx], ix)
    bg = background(video, n, bg_dir / f"{m}_{d}.png" if bg_dir else None)
    kernel = np.ones((3, 3), np.uint8)

    def body(f):
        mask = (cv2.absdiff(f, bg) > 25).astype(np.uint8)
        # Exclude arena walls and floor glare outside the three-port region.
        mask[:, :32] = mask[:, 128:] = 0
        mask[:10] = mask[86:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        count, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            return None
        k = 1 + np.argmax(stats[1:, 4])
        if not 100 <= stats[k, 4] <= 3500:
            return None
        return (lab == k).astype(np.uint8), cent[k]

    masks = [body(f) for f in images]

    def pair(i, j):
        if masks[i] is None or masks[j] is None:
            return [np.nan, np.nan]
        f, g = images[i], images[j]
        mask, c = masks[i]
        centroid = np.linalg.norm(masks[j][1] - c)
        pts = cv2.goodFeaturesToTrack(f, 80, 0.005, 3, mask=mask)
        if pts is None:
            return [np.nan, centroid]
        opts = dict(winSize=(11, 11), maxLevel=2)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(f, g, pts, None, **opts)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(g, f, q, None, **opts)
        good = (ok & valid).ravel().astype(bool) & (
            np.linalg.norm(back - pts, axis=2).ravel() < 1.0
        )
        flow = np.linalg.norm(q - pts, axis=2).ravel()[good]
        return [np.median(flow) if len(flow) >= 5 else np.nan, centroid]

    pairs = np.array([[pair(i, j) for i, j in zip(row[:-1], row[1:])] for row in idx])
    speeds = pairs * 4 / np.diff(dt)[:, :, None]
    validation = {}
    if dlc and dlc.name.startswith(m + "_" + d):
        pose = np.loadtxt(
            dlc, delimiter=",", skiprows=3, usecols=(1, 2, 3, 16, 17, 18, 19, 20, 21)
        )
        assert len(pose) == n
        for part, xy in zip(
            ["nose", "body_mid", "tail_base"], np.split(pose, 3, axis=1)
        ):
            points = xy[np.array(ix)[:, 1:4]]
            points[points[:, :, 2] < 0.6] = np.nan
            validation[part] = (
                (
                    np.linalg.norm(np.diff(points[:, :, :2], axis=1), axis=2)
                    / np.diff(dt[:, 1:4])
                )
                .mean(1)
                .tolist()
            )
    print(json.dumps([m, d, speeds.tolist(), validation]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["targets", "frames", "decode", "speed"])
    parser.add_argument("--bg", type=Path)
    parser.add_argument("--dlc", type=Path)
    args = parser.parse_args()
    if args.stage == "targets":
        targets()
    elif args.stage == "frames":
        frames()
    else:
        for r in map(json.loads, sys.stdin):
            if len(r) == 6:
                if args.stage == "decode":
                    decode(r)
                else:
                    speed(r, args.bg, args.dlc)
