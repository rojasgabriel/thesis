"""Extract the UnitMatch inputs of one session: two half-session waveforms per unit.

UnitMatch (van Beest et al. 2024, Nat Methods) tracks units across sessions
that were sorted one by one. It needs, for each unit, the median raw waveform
on every channel, computed twice: from spikes in the first half of the
session and from spikes in the second half. The within-session agreement of
the two halves sets what a match across sessions must look like.

Units: those that pass unit criterion 1 (UnitCount), the same set as
`fetch_unit_table`. Spikes: up to 500 per unit, evenly spaced over the session
(the first 250 make half 1). Each 82-sample snippet (2.7 ms, trough at sample
41, the UnitMatch default) is cut from the raw `.ap.bin`, high-passed at 300 Hz
(NP 2.0 AP data is wideband), median-referenced across channels, and baseline
corrected on its first 20 samples. Values stay in ADC counts: one probe has one
gain in all sessions.

Output: `results/unit_match/<subject>_<session>.npz`. Step 2 runs UnitMatch on
the files of several sessions in its own environment (it needs numpy < 2):

    uv run unit-match-extract GRB064 20261007_141927 20261008_143359
    uv run src/thesis/ephys/preprocessing/unit_match_run.py \
        results/unit_match/GRB064_*.npz --out results/unit_match/GRB064
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

HALF_WIDTH = 41  # samples each side of the spike time
PAD = 150  # extra samples each side, so the filter edges fall outside the snippet
N_SPIKES = 500
CHUNK_SAMPLES = 2**21  # samples per sequential read (about 1.6 GB)
OUT_DIR = Path("results/unit_match")


def _raw_file(subject: str, session: str, dataset: str, probe: int) -> Path:
    from labdata import prefs

    root = Path(prefs["local_paths"][0]) / subject / session / dataset
    (path,) = root.glob(f"*imec{probe}/*imec{probe}.ap.bin")
    return path


def _n_saved_channels(bin_path: Path) -> int:
    meta = bin_path.with_suffix(".meta").read_text().splitlines()
    return int(
        next(line for line in meta if line.startswith("nSavedChans=")).split("=")[1]
    )


def _picks(spike_samples, n_samples: int) -> np.ndarray:
    """Up to `N_SPIKES` spike samples, evenly spaced over the session, in time order."""
    spike_samples = np.sort(np.asarray(spike_samples).astype(np.int64))
    picks = spike_samples[
        np.linspace(
            0, len(spike_samples) - 1, min(N_SPIKES, len(spike_samples))
        ).astype(int)
    ]
    margin = HALF_WIDTH + PAD
    return picks[(picks >= margin) & (picks < n_samples - margin)]


def _clean(raw: np.ndarray, sos) -> np.ndarray:
    """(spike, 82, channel) from raw snippets (spike, 2 * (HALF_WIDTH + PAD), channel)."""
    snippets = sosfiltfilt(sos, raw.astype(np.float32), axis=1)[:, PAD:-PAD]
    snippets -= np.median(snippets, axis=2, keepdims=True)
    snippets = gaussian_filter1d(snippets, 1, axis=1, radius=2)
    snippets -= snippets[:, :20].mean(axis=1, keepdims=True)
    return snippets.astype(np.float32)


def _halves(snippets: np.ndarray) -> np.ndarray:
    """(82, n_channels, 2): median waveform of each session half."""
    half = len(snippets) // 2
    return np.stack(
        [np.median(snippets[:half], axis=0), np.median(snippets[half:], axis=0)],
        axis=-1,
    ).astype(np.float32)


def session_waveforms(bin_path, n_channels, spike_times, channels, sos, batch=64):
    """Return (unit, 82, channel, 2): the two half-session waveforms of each unit.

    The raw file is read from start to end in blocks of `CHUNK_SAMPLES`, once for
    each `batch` units, instead of one small read for each spike. The processing of
    a snippet does not depend on the blocks, so the waveforms do not change.
    """
    n_samples = Path(bin_path).stat().st_size // 2 // n_channels
    margin = HALF_WIDTH + PAD
    out = []
    for start in range(0, len(spike_times), batch):
        picks = [_picks(t, n_samples) for t in spike_times[start : start + batch]]
        times = np.concatenate(picks)
        clean = np.empty((len(times), 2 * HALF_WIDTH, len(channels)), np.float32)
        for a in range(0, n_samples, CHUNK_SAMPLES):
            inside = np.flatnonzero((times >= a) & (times < a + CHUNK_SAMPLES))
            if not len(inside):
                continue
            lo, hi = a - margin, min(a + CHUNK_SAMPLES + margin, n_samples)
            lo = max(lo, 0)
            block = np.fromfile(
                bin_path, np.int16, (hi - lo) * n_channels, offset=lo * n_channels * 2
            ).reshape(-1, n_channels)
            raw = np.stack(
                [
                    block[t - margin - lo : t + margin - lo, channels]
                    for t in times[inside]
                ]
            )
            clean[inside] = _clean(raw, sos)
        edges = np.cumsum([0, *map(len, picks)])
        out += [_halves(clean[i:j]) for i, j in zip(edges[:-1], edges[1:])]
        print(f"{len(out)} of {len(spike_times)} units", flush=True)
    return np.stack(out)


def extract_session(subject: str, session: str, unit_criteria_id: int = 1) -> Path:
    from labdata.schema import EphysRecording, SpikeSorting, UnitCount

    key = {"subject_name": subject, "session_name": session}
    sorting = (SpikeSorting & key).fetch1()
    channels = np.asarray(sorting["sorting_channel_indices"]).astype(int).ravel()
    channel_pos = np.asarray(sorting["sorting_channel_coords"], dtype=float)
    sampling_rate = float(
        (
            EphysRecording.ProbeSetting & key & {"probe_num": sorting["probe_num"]}
        ).fetch1("sampling_rate")
    )
    passing = UnitCount.Unit & key & {"unit_criteria_id": unit_criteria_id, "passes": 1}
    unit_ids, spike_times = (SpikeSorting.Unit & key & passing).fetch(
        "unit_id", "spike_times", order_by="unit_id"
    )

    bin_path = _raw_file(
        subject, session, sorting["dataset_name"], sorting["probe_num"]
    )
    sos = butter(3, 300, btype="highpass", fs=sampling_rate, output="sos")
    waveforms = session_waveforms(
        bin_path, _n_saved_channels(bin_path), spike_times, channels, sos
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{subject}_{session}.npz"
    np.savez(
        out,
        waveforms=waveforms,
        unit_ids=unit_ids.astype(int),
        channel_pos=channel_pos,
        subject=subject,
        session=session,
    )
    print(f"{out}: {len(unit_ids)} units")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("subject")
    parser.add_argument("sessions", nargs="+")
    parser.add_argument("--unit-criteria-id", type=int, default=1)
    args = parser.parse_args()
    for session in args.sessions:
        extract_session(args.subject, session, args.unit_criteria_id)


if __name__ == "__main__":
    main()
