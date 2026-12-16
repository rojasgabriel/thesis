"""Extract video movement around center exit without using neural responses.

Run targets locally into onset_targets.json. On the video host pipe targets
to frames, save as onset_frames.jsonl and feed to decode then motion in
the same scratch directory. Motion requires OpenCV. Save as onset_motion.jsonl. Also run body on the same frame list to onset_body.jsonl.
All times are on the validated hardware clock. Use complete H264 keyframe
groups to avoid seeking by unreliable container timestamps.
"""

import contextlib
import json
import subprocess as sp
import sys
import tempfile
from pathlib import Path

import numpy as np


def targets():
    from thesis.ephys.analyses.glm.flash_exit_time import ROOT, load_sessions

    sessions = load_sessions()
    videos = {
        (m, d)
        for m, d, *_ in map(
            json.loads, (ROOT / "speed_roi.jsonl").read_text().splitlines()
        )
    }
    output = []
    for m, d, t in map(
        json.loads, (ROOT / "flash_trains.jsonl").read_text().splitlines()
    ):
        if (m, d) not in videos:
            continue
        output.append(
            [
                m,
                d,
                {
                    int(r[0]): t[str(int(r[0]))][0] + (r[4] - r[3]) / 1000
                    for r in sessions[m, d]
                },
            ]
        )
    print(json.dumps(output))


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
            t = np.array(list(t.values()))
            ix = np.searchsorted(f, t)[:, None] + np.arange(-48, 29)
            assert ix.min() >= 0 and ix.max() < len(f)
            print(
                json.dumps(
                    [
                        m,
                        d,
                        str(videos[0]),
                        len(f),
                        ix.tolist(),
                        (f[ix] - t[:, None]).tolist(),
                    ]
                ),
                flush=True,
            )
        except Exception as e:
            print(json.dumps([m, d, str(e)]), flush=True)


def gop(r):
    m, d, path, n, ix, dt = r

    frames, inv = np.unique(ix, return_inverse=True)
    probe = sp.check_output(
        [
            "ffprobe",
            "-loglevel",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "packet=dts,size,pos,flags",
            "-of",
            "csv=p=0",
            path,
        ]
    )
    packets = probe.splitlines()
    assert len(packets) == n, (len(packets), n)
    starts = np.array([i for i, p in enumerate(packets) if b"K" in p] + [n])
    selected = np.unique(np.searchsorted(starts, frames, "right") - 1)
    out = np.empty((len(frames), 128, 160), np.uint8)
    target = []
    count = 0
    with open(path, "rb") as video, tempfile.TemporaryFile() as tmp:
        for k in selected:
            a, b = starts[k : k + 2]
            target.extend(frames[(frames >= a) & (frames < b)] - a + count)
            count += b - a
            for i in range(a, b):
                stamp, size, pos, flags = packets[i].split(b",")
                assert int(stamp) == i
                video.seek(int(pos))
                tmp.write(video.read(int(size)))
        tmp.seek(0)
        target = np.array(target)
        with sp.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-f",
                "h264",
                "-i",
                "pipe:0",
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
            stdin=tmp,
            stdout=sp.PIPE,
        ) as p:
            offset = 0
            while data := p.stdout.read(160 * 128 * 64):
                chunk = np.frombuffer(data, np.uint8).reshape(-1, 128, 160)
                a, b = np.searchsorted(target, [offset, offset + len(chunk)])
                out[a:b] = chunk[target[a:b] - offset]
                offset += len(chunk)
            if p.wait() or offset != count:
                raise ValueError((offset, count))
    np.savez(m + d, images=out, idx=inv.reshape(-1, 77), dt=dt)
    print(m, d, n, count, flush=True)


def motion(r, dlc=None):
    import cv2

    cv2.setNumThreads(1)
    m, d, path, n, ix, dt = r
    z = np.load(m + d + ".npz")
    images = z["images"]
    ids = z["idx"]
    np.testing.assert_equal(np.unique(ix)[ids], ix)
    np.testing.assert_allclose(z["dt"], dt)
    dt = np.array(dt)
    assert np.max(abs(np.diff(dt) - 0.0125)) < 0.001
    # Fixed center-port region. Grid features avoid assuming a body color.
    y, x = np.mgrid[11:49:3, 59:102:3]
    points = np.column_stack((x.ravel(), y.ravel())).astype("float32").reshape(-1, 1, 2)

    def pair(f, g):
        q, ok, err = cv2.calcOpticalFlowPyrLK(
            f, g, points, None, winSize=(11, 11), maxLevel=1
        )
        v = np.linalg.norm(q - points, axis=2).ravel()
        good = ok.ravel().astype(bool) & (err.ravel() < 25)
        diff = cv2.absdiff(f[10:50, 59:102], g[10:50, 59:102]).mean()
        return (
            [*np.percentile(v[good], [75, 90]), diff]
            if good.sum() >= 50
            else [np.nan, np.nan, diff]
        )

    values = np.array(
        [[pair(images[i], images[j]) for i, j in zip(row[:-2], row[2:])] for row in ids]
    )
    values[:, :, :2] *= 4 / (dt[:, 2:] - dt[:, :-2])[:, :, None]
    validation = {}
    if dlc and dlc.name.startswith(m + "_" + d):
        pose = np.loadtxt(
            dlc, delimiter=",", skiprows=3, usecols=(16, 17, 18, 19, 20, 21)
        )
        assert len(pose) == n
        for name, xy in zip(["trunk", "tail"], np.split(pose, 2, axis=1)):
            a = xy[np.array(ix)]
            a[a[:, :, 2] < 0.6] = np.nan
            validation[name] = (
                np.linalg.norm(a[:, 2:, :2] - a[:, :-2, :2], axis=2)
                / (dt[:, 2:] - dt[:, :-2])
            ).tolist()
    print(json.dumps([m, d, values.tolist(), validation]), flush=True)


def body(r):
    import cv2

    cv2.setNumThreads(1)
    m, d, _, n, ix, dt = r
    z = np.load(m + d + ".npz")
    imgs = z["images"]
    ids = z["idx"]
    # Local contrast on the body below the port openings, excluding the LEDs.
    v = []
    for row in ids:
        a = imgs[row, 24:63, 54:107].astype(np.float32)
        h = np.stack([cv2.blur(f, (9, 9)) for f in a])
        q = (a - h) / (h + 20)
        v.append(np.minimum(abs(q[2:] - q[:-2]), 0.35).mean((1, 2)).tolist())
    print(json.dumps([m, d, v]), flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "targets":
        targets()
    elif stage == "frames":
        frames()
    elif stage in ["decode", "body", "motion"]:
        for r in map(json.loads, sys.stdin):
            if stage == "decode":
                gop(r)
            elif stage == "body":
                body(r)
            else:
                motion(r, Path(sys.argv[2]) if len(sys.argv) > 2 else None)
