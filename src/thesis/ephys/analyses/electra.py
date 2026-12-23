# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "ibleatools[full] @ git+https://github.com/int-brain-lab/ibleatools.git@f764b6195ebca116d829da6ba4bf55b6516939c5",
#   "torch==2.13.0",
# ]
# ///
"""Compare the brain regions that ElectRA predicts along two probes with the plan.

Question: do the released ElectRA region decoders (Saguy et al. 2026, bioRxiv
10.64898/2026.12.12.773144) put cortex, hippocampus and thalamus at the depths
that we expect along the probes of GRB061 and GRB068? The decoders were trained
on acute Neuropixels 1.0 recordings only; our probes are chronic Neuropixels
2.0 with four shanks. This is a pilot of the transfer, not a localization.
All definitions below were fixed before the first prediction was made.

Data: the SpikeGLX probe surveys of 2026-11-19 (1444 s, mouse in the task).
Each of the 4 shanks has 2 banks of 384 sites (0-2865 and 2880-5745 um from
the tip), recorded one after the other for about 180 s each. Depth z is always
um from the lowest site of the shank, as in `csd.py`. One combination of shank
and bank is a "block".

Snippets: the first `SETTLE_S` after the switch and the switch itself are out.
The rest of a block is cut into `N_SNIPPETS` equal bins. In each bin the
snippet is the `SNIPPET_S` window (1 s steps; the ibleatools default length)
with the smallest fraction of samples at the ADC limit, the first one if tied.
A sample is at the limit when more than 10 % of the channels are. The limits of `compute_denoised_features` (5 min
margins) do not fit a block, so this is the short-recording route.

Features: ibleatools, one calculator per block, because its features assume one
shank. The channels are sorted by depth; each keeps the ADC sample shift of its
channel number. Units are volts (3.027 uV per bit, gain 100). NP2.0 has no LF
file: the LF band is `neuropixel.NP2Converter.extract_lfp` of the AP samples
(1 kHz low pass, every 12th sample). Bad channels: mode of the ibldsp detector
over 10 batches of 0.33 s in the snippets, after a 300 Hz high pass, because
the detector and the decoders were made with the NP1.0 AP band, which has this
filter in hardware. Channels at the ADC limit in more than 5 % of the snippet
samples, and the known `STUCK` channels, are "dead". Median over snippets,
denoising and waveform columns: the ibleatools defaults.

Decoders: revision 1.0.0 of `ea-decoder-channel-transformer` (whole probe; the
main result) and `ea-decoder-channel-xgboost` (single channels; a check), 13
Cosmos classes. `void` and `void_fluid` are one class here.

Stitch rule: the transformer reads each block alone, and the predictions of the
two blocks are then joined by depth. Reason: a block has 384 channels, as in the
training data; the two blocks of a shank were recorded at different times, so
a stitched table can have a step at 2880 um that is not anatomy, and it has
distances (5.7 mm) that the model never saw (3.8 mm). The cost: the model
does not see the other half of the shank, and a border near 2880 um is at the
edge of both blocks. The stitched version is a secondary check only.

Planned regions: the vvasp plan of both mice (the same file; see `csd.py`)
through the 25 um Allen atlas, with Cosmos classes, in `PLAN`.

Borders (the same function for plan and prediction): the depth is cut into
thalamus, hippocampus, cortex and void, in this order from the tip, so that the
largest number of channels has the class of its segment. All other classes
count for no segment. If several cuts are equally good (for example in
the white matter between cortex and hippocampus), the border is the middle of
their range. So a border is the middle of the fiber gap, which is 110-470 um
wide in the plan. A border is "not found" (NaN) unless, in the `SIDE_UM` on
each side, the expected class has at least `MIN_CHANNELS` channels and at least
half of the channels that are not `root` (fiber tracts).

1. Main contrast: per shank and border, predicted minus planned depth.
   Positive = higher on the shank than planned = the probe is deeper.
2. Independent comparison. GRB061: the flash CSD of the same survey; early
   layer 4 sinks at 3770, 3830, 3900 and 3950 um (shanks 0-3, read from the
   figure on 2026-11-20) against the planned middle of layer 4 give +690, +672,
   +645 and +610 um; the value used is `CSD_OFFSET_UM` = +650. A fully automatic
   sink search gives the same median (+640) but fails on shank 0 (+1375) and
   is lower on shank 1 (+322), so the reference itself is not exact. The surgery
   note (2026-11-04) estimates 200-300 um of descent before the planned
   3636 um: a weaker value, from before the probe moved (2026-11-13 to 16).
   GRB068: no reliable CSD offset. Its flash response (20-40 ms) is at about
   2760-3720 um.
3. Rule. GRB061 "agrees" if the median offset over all found borders is within
   200 um of the CSD offset and the range over shanks (of the median offset of
   each shank) is below 300 um. It is "unclear" if fewer than 6 of the 12
   borders, or borders on fewer than 3 shanks, are found. GRB068: offset and
   range only, and the fraction of the flash band that is Isocortex.
4. Controls. (a) The self test of both models, and one IBL NP1.0 insertion with
   histology (`IBL_PID`, the first repeated-site insertion of the ibleatools
   list with thalamus, hippocampus, cortex and void) through the same code. It
   can be in the training set: it tests the pipeline, not generalization. (b)
   Sites that are outside the brain by the flash response (GRB061 above 4200 um,
   GRB068 above 4600 um) must be void. The detector label "outside" is an input
   of the decoders, so its lowest site is reported too. (c) Per feature, the
   fraction of channels outside the 1-99 % range of the training data (2 % is
   expected), for z < 3500 um (in the brain for each offset of 0 or more). The
   range is that of the example table of the XGBoost model (500 channels of 393
   insertions); for 4 spike-shape columns that it does not have, mean +- 2.33 SD
   of the transformer scaler. The CSD and bipolar features divide by the site
   spacing (15 um here, 20 um rows in NP1.0), so a shift is expected there. (d) Both decoders: agreement, probability. (e)
   Short span: the transformer gets only the sites of the task sessions
   (`TASK_SPAN_UM`), denoised alone; fraction that is Isocortex. The same for
   700 um of cortex in the IBL insertion.
5. Sampling: 2 mice, 4 shanks each. Descriptive; no test over shanks.

This cannot show V1 against its neighbor areas, or layers: the decoders have
one class for the whole isocortex.

Needs its own environment (never the thesis environment). From the repository,
with <survey> the folder of <mouse>.ap.bin and .meta:

Set CUDA_VISIBLE_DEVICES= in the job itself (Slurm drops it from the submission).

    PYTHONPATH=src uv run src/thesis/ephys/analyses/electra.py features <survey> --jobs 8
    PYTHONPATH=src uv run src/thesis/ephys/analyses/electra.py control
    PYTHONPATH=src uv run src/thesis/ephys/analyses/electra.py predict
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import neuropixel
import numpy as np
import pandas as pd
from ephysatlas import load_pretrained
from ephysatlas.aggregation import (
    apply_waveform_remap,
    denoise_raw_features_data,
    get_aggregated_raw_features,
)
from ephysatlas.feature_calculators import (
    FeatureComputationOptions,
    SnippetWindow,
)
from ephysatlas.feature_calculators.base import BaseFeatureCalculator
from ephysatlas.feature_calculators.types import RawSnippet
from ibldsp.voltage import detect_bad_channels
from joblib import Parallel, delayed
from matplotlib.colors import to_rgb
from scipy import signal, stats

from thesis.plotting import (
    FIGURE_STYLE,
    REFERENCE_COLOR,
    REGION_COLORS,
    label_panels,
    mouse_marker,
    save_figure,
)

RESULTS = Path("results/electra")
FIGURE = Path("figures/electra.svg")
MICE = ("GRB061", "GRB068")
SETTLE_S = 2
N_SNIPPETS = 5
SNIPPET_S = 5
STUCK = {"GRB061": (), "GRB068": (70, 110, 191, 242, 260, 353)}
MAX_LIMIT_FRACTION = 0.05
# Electrode block (48 sites) of each channel block, per shank (NP2.0, 4 shanks).
BLOCK = (
    (0, 6, 1, 7, 2, 4, 3, 5),
    (6, 0, 7, 1, 4, 2, 5, 3),
    (2, 4, 3, 5, 0, 6, 1, 7),
    (4, 2, 5, 3, 6, 0, 7, 1),
)
# Planned region from each depth (um) up to the next, per shank.
PLAN = {
    0: "0 TH 85 root 350 TH 950 root 1090 HPF 2395 root 2560 Isocortex 3505 void",
    1: "0 TH 115 root 125 TH 140 root 475 TH 1055 root 1165 HPF 2420 root "
    "2635 Isocortex 3580 void",
    2: "0 TH 325 root 340 TH 1185 root 1205 TH 1215 root 1295 HPF 2355 root "
    "2740 Isocortex 3655 void",
    3: "0 TH 1240 root 1475 HPF 2370 root 2390 HPF 2395 root 2840 Isocortex 3705 void",
}
SEGMENTS = ("TH", "HPF", "Isocortex", "void")  # from the tip up
BORDERS = ("hippocampus-thalamus", "cortex-hippocampus", "brain surface")
SIDE_UM = 500
MIN_CHANNELS = 20
CSD_OFFSET_UM = 650
FLASH_BAND_UM = {"GRB061": (3100, 3960), "GRB068": (2760, 3720)}
OUTSIDE_UM = {"GRB061": 4200, "GRB068": 4600}
INSIDE_UM = 3500
# Lowest and highest site of the task sessions, per shank.
TASK_SPAN_UM = {
    "GRB061": ((3240, 3945), (3180, 3885), (3240, 3945), (3180, 3885)),
    "GRB068": ((2985, 3690), (3120, 3825), (2985, 3690), (3120, 3825)),
}
IBL_PID = "0851db85-2889-4070-ac18-a40e8ebd96ba"
IBL_SPAN_UM = (2220, 2920)
IBL_FIRST_SITE_UM = 20  # IBL depths start at 20 um; z = axial_um - 20


class Snippets(BaseFeatureCalculator):
    """Features of one shank from a function that reads (raw AP, raw LF) in volts."""

    def __init__(self, name, read, geometry, fs_ap, fs_lf, version):
        super().__init__(name=name, neuropixel_version=version)
        self.read, self.geometry = read, geometry
        self.fs_ap, self.fs_lf = fs_ap, fs_lf

    def load_raw_snippet(self, window):
        ap, lf = self.read(window.t_start)
        return RawSnippet(raw_ap=ap, raw_lf=lf, fs_ap=self.fs_ap, fs_lf=self.fs_lf)

    def load_geometry(self):
        # A new copy for each call: the LF destriping sets sample_shift to 0 in place.
        return {k: np.array(v) for k, v in self.geometry.items()}

    def load_channel_metadata(self):
        g = self.geometry
        return pd.DataFrame(
            {
                "channel": np.arange(len(g["x"])),
                "axial_um": g["y"].astype(float),
                "lateral_um": g["x"].astype(float),
                "shank": g["shank"].astype(float),
            }
        )

    def available_duration(self):
        return None, None


def raw_features(calculator, starts, labels, folder) -> pd.DataFrame:
    """Median of the features over the snippets, before the denoising."""
    options = FeatureComputationOptions(
        output_dir=folder / "snippets",
        scratch_dir=folder / "scratch",
        channel_labels=labels,
        include_trajectory=False,
    )
    records = [
        calculator.compute_snippet(
            SnippetWindow(float(t), SNIPPET_S, SNIPPET_S), options
        ).manifest_record
        for t in starts
    ]
    return get_aggregated_raw_features(pd.DataFrame(records))


def survey_blocks(folder: Path, mouse: str) -> list[tuple[int, int, int, int]]:
    """Shank, bank, first and last sample of each block, without the switches."""
    meta = (folder / f"{mouse}.ap.meta").read_text()
    switches = [
        [float(v) for v in entry.split()]
        for entry in re.findall(
            r"\(([\d. ]+)\)", re.search(r"svySBTT=(.*)", meta).group(1)
        )
    ]
    n_samples = (folder / f"{mouse}.ap.bin").stat().st_size // (2 * 385)
    ends = [int(s[2]) for s in switches[1:]] + [n_samples]
    return [
        (int(s[0]), int(s[1]), int(s[3]), end)
        for s, end in zip(switches, ends, strict=True)
    ]


def survey_features(folder: Path, mouse: str, block) -> None:
    shank, bank, first, last = block
    name = f"{mouse}_{shank}_{bank}"
    converter = neuropixel.NP2Converter(folder / f"{mouse}.ap.bin", compress=False)
    reader, ratio = converter.sr, converter.ratio
    fs = float(reader.fs)
    channel = np.arange(384)
    site = 384 * bank + 48 * np.array(BLOCK[shank])[channel // 48] + channel % 48
    order = np.lexsort((-(site % 2), site // 2))  # rows up, IBL column order
    site = site[order]
    geometry = {
        "x": 27.0 + 32 * (site % 2),
        "y": 15.0 * (site // 2) + IBL_FIRST_SITE_UM,
        "col": site % 2,
        "row": site // 2,
        "shank": np.zeros(384),
        "sample_shift": neuropixel.adc_shifts(version=2)[0][order],
    }

    def read(t):
        start = int(t * fs)
        n_ap, n_lf = int(SNIPPET_S * fs), int(SNIPPET_S * fs / ratio)
        margin = 2 * converter.samples_taper
        # extract_lfp tapers its input in place, so the AP band is read separately.
        wide = reader[start - margin : start + n_lf * ratio + margin, :384].T
        lf = converter.extract_lfp(wide)[order]
        ap = reader[start : start + n_ap, :384].T[order]
        return (
            ap.astype(np.float32),
            lf[:, margin // ratio : margin // ratio + n_lf].astype(np.float32),
        )

    counts = np.memmap(folder / f"{mouse}.ap.bin", np.int16, "r").reshape(-1, 385)
    limit = np.abs(counts[first:last:300, :384]).max() - 3
    seconds = np.arange(int(np.ceil(first / fs)) + SETTLE_S, int(last / fs))
    at_limit = np.array(
        [
            np.mean(
                np.abs(counts[int(s * fs) : int(s * fs) + 30000 : 10, :384]) >= limit,
                axis=1,
            )
            for s in seconds
        ]
    )
    at_limit = (at_limit > 0.1).mean(1)
    window = np.convolve(at_limit, np.ones(SNIPPET_S) / SNIPPET_S, "valid")
    # Without the last SNIPPET_S of a bin, two snippets cannot overlap.
    bins = [
        b[: len(b) - SNIPPET_S]
        for b in np.array_split(np.arange(len(window)), N_SNIPPETS)
    ]
    picked = [b[window[b].argmin()] for b in bins]
    starts = seconds[picked]

    high_pass = signal.butter(3, 300, "high", fs=fs, output="sos")
    votes, stuck = [], []
    for t in starts:
        for part in (0, SNIPPET_S / 2):
            k = int((t + part) * fs)
            raw = reader[k : k + 10000, :384].T[order]
            votes.append(detect_bad_channels(signal.sosfiltfilt(high_pass, raw), fs)[0])
        k = int(t * fs)
        stuck.append(np.abs(counts[k : k + int(SNIPPET_S * fs) : 10, :384]) >= limit)
    labels = stats.mode(np.array(votes), axis=0).mode
    dead = np.concatenate(stuck).mean(0) > MAX_LIMIT_FRACTION
    dead[list(STUCK[mouse])] = True
    labels[dead[order]] = 1

    calculator = Snippets(name, read, geometry, fs, fs / ratio, version=2)
    table = raw_features(calculator, starts, labels, RESULTS / name)
    table.to_parquet(RESULTS / f"{name}.pqt")
    print(
        f"{name}: starts {starts.tolist()} s, "
        f"at the limit {window[picked].round(3).tolist()}, "
        f"dead {(labels == 1).sum()}, noisy {(labels == 2).sum()}, "
        f"outside {(labels == 3).sum()}",
        flush=True,
    )


def ibl_features() -> None:
    """The same features for one public IBL insertion, with its histology."""
    from brainbox.io.one import SpikeSortingLoader
    from iblatlas.regions import BrainRegions
    from one.api import ONE

    one = ONE(
        base_url="https://openalyx.internationalbrainlab.org",
        password="international",
        silent=True,
        cache_dir=RESULTS / "one",
    )
    loader = SpikeSortingLoader(pid=IBL_PID, one=one)
    readers = {
        band: loader.raw_electrophysiology(band=band, stream=True)
        for band in ("ap", "lf")
    }
    fs_ap, fs_lf = float(readers["ap"].fs), float(readers["lf"].fs)
    geometry = {
        k: np.asarray(readers["ap"].geometry[k])
        for k in ("x", "y", "col", "row", "shank", "sample_shift")
    }
    duration = readers["ap"].ns / fs_ap
    starts = np.linspace(300, duration - 300 - SNIPPET_S, N_SNIPPETS).astype(int)
    snippets = {
        int(t): tuple(
            readers[band][int(t * fs) : int(t * fs) + int(SNIPPET_S * fs), :384].T
            for band, fs in (("ap", fs_ap), ("lf", fs_lf))
        )
        for t in starts
    }
    labels = stats.mode(
        [
            detect_bad_channels(ap[:, k : k + 10000], fs_ap)[0]
            for ap, _ in snippets.values()
            for k in (0, int(SNIPPET_S / 2 * fs_ap))
        ],
        axis=0,
    ).mode

    def read(t):
        return snippets[int(t)]

    calculator = Snippets("ibl", read, geometry, fs_ap, fs_lf, version=1)
    table = raw_features(calculator, starts, labels, RESULTS / "ibl")
    channels = loader.load_channels()
    regions = BrainRegions()
    cosmos = regions.id2acronym(
        regions.remap(np.abs(channels["atlas_id"]), "Allen", "Cosmos")
    )
    place = np.round(channels["axial_um"]) * 100 + np.round(channels["lateral_um"])
    truth = dict(zip(place, cosmos, strict=True))
    place = np.round(table["axial_um"]) * 100 + np.round(table["lateral_um"])
    table["histology"] = [truth[k] for k in place]
    table.to_parquet(RESULTS / "ibl.pqt")
    print(
        "ibl: starts", starts.tolist(), "labels", np.unique(labels, return_counts=True)
    )


def denoised(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    """The table that the decoders read, with all rows of `raw` as one probe."""
    raw = raw.sort_values(["axial_um", "lateral_um"]).copy()
    raw.index = pd.MultiIndex.from_product(
        [[name], np.arange(len(raw))], names=["pid", "channel"]
    )
    table = apply_waveform_remap(denoise_raw_features_data(raw, n_jobs=1, verbose=0))
    table["outside"] = table["channel_labels"] == 3
    return table


def predict(models: dict, tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Region and probability of both decoders, one row per channel, by depth."""
    rows = []
    for table in tables:
        out = pd.DataFrame(
            {
                "z": table["axial_um"] - IBL_FIRST_SITE_UM,
                "outside_label": table["outside"],
            }
        )
        for kind, model in models.items():
            p = model.predict(table)
            agreement = "seed_agreement" if kind == "transformer" else "fold_agreement"
            out[kind] = p["predicted_acronym"].replace("void_fluid", "void")
            out[f"{kind}_probability"] = p["prediction_probability"]
            out[f"{kind}_agreement"] = p[agreement]
        rows.append(out)
    # A channel that the transformer drops (a feature that is not finite) is "none".
    return (
        pd.concat(rows)
        .fillna({"transformer": "none"})
        .sort_values("z", kind="stable")
        .reset_index(drop=True)
    )


def planned(shank: int, z: np.ndarray) -> np.ndarray:
    words = PLAN[shank].split()
    starts, names = np.array(words[::2], int), np.array(words[1::2])
    return names[np.searchsorted(starts, z, side="right") - 1]


def find_borders(z, region) -> dict[str, float]:
    """Depth of the three borders from noisy labels (see the docstring)."""
    z, region = np.asarray(z, float), np.asarray(region)
    # Channels with the class of each segment below each possible cut 0..n.
    below = [np.r_[0, np.cumsum(region == name)] for name in SEGMENTS]
    gain = [below[i] - below[i + 1] for i in range(3)]
    total = (
        np.maximum.accumulate(gain[0])
        + gain[1]
        + np.maximum.accumulate(gain[2][::-1])[::-1]
    )

    def middle(values, offset=0):
        best = np.flatnonzero(values == values.max()) + offset
        return (best[0] + best[-1]) // 2

    cut = middle(total)
    cuts = (middle(gain[0][: cut + 1]), cut, middle(gain[2][cut:], cut))
    edges = np.r_[z[0], (z[1:] + z[:-1]) / 2, z[-1]]
    out = {}
    for i, name in enumerate(BORDERS):
        depth = edges[cuts[i]]
        good = True
        for side, expected in (
            ((z < depth) & (z >= depth - SIDE_UM), SEGMENTS[i]),
            ((z > depth) & (z <= depth + SIDE_UM), SEGMENTS[i + 1]),
        ):
            here = region[side & (region != "root")]
            n = np.sum(here == expected)
            good &= n >= MIN_CHANNELS and n >= len(here) / 2
        out[name] = depth if good else np.nan
    return out


def check_borders() -> None:
    """The border function returns known borders, with 20 % wrong labels too."""
    z = np.repeat(np.arange(384) * 15.0, 2)
    region = planned(0, z)
    clean = find_borders(z, region)
    np.testing.assert_allclose(list(clean.values()), [1020, 2477, 3505], atol=15)
    rng = np.random.default_rng(0)
    noisy = np.where(rng.random(len(z)) < 0.2, rng.choice(SEGMENTS, len(z)), region)
    np.testing.assert_allclose(
        list(find_borders(z, noisy).values()), list(clean.values()), atol=120
    )
    assert np.isnan(list(find_borders(z, np.full(len(z), "MB")).values())).all()


def outside_range(table: pd.DataFrame, models: dict) -> pd.Series:
    """Fraction of channels outside the 1-99 % range of the training data."""
    example = models["xgboost"].path_model / "example" / "features_sample.parquet"
    training = pd.read_parquet(example)
    transformer = models["transformer"]
    scaler = np.load(next(transformer.path_model.rglob("feature_scaler.npz")))
    out = {}
    for i, name in enumerate(transformer.inputs["features"]):
        if name == "outside":
            continue
        if name in training:
            low, high = np.nanpercentile(training[name], [1, 99])
        else:
            low, high = scaler["mean"][i] + np.array([-2.33, 2.33]) * scaler["std"][i]
        out[name] = float(((table[name] < low) | (table[name] > high)).mean())
    return pd.Series(out)


def predict_all() -> None:
    check_borders()
    models = {
        kind: load_pretrained(
            f"int-brain-lab/ea-decoder-channel-{kind}", revision="1.0.0"
        )
        for kind in ("transformer", "xgboost")
    }
    summary = {"selftest": {k: bool(m.selftest()) for k, m in models.items()}}
    channels, borders, ranges = [], [], {}

    def add_borders(subject, shank, z, reference, versions):
        want = find_borders(z, reference)
        for version, region in versions.items():
            for name, depth in find_borders(z, region).items():
                borders.append(
                    {
                        "subject": subject,
                        "shank": shank,
                        "version": version,
                        "border": name,
                        "reference_um": want[name],
                        "predicted_um": depth,
                        "offset_um": depth - want[name],
                    }
                )

    def isocortex(raw, span):
        z = raw["axial_um"] - IBL_FIRST_SITE_UM
        part = predict(models, [denoised(raw[z.between(*span)], "span")])
        return {
            "fraction_isocortex": float((part["transformer"] == "Isocortex").mean()),
            "regions": part["transformer"].value_counts().to_dict(),
            "median_probability": float(part["transformer_probability"].median()),
        }

    for subject in MICE:
        info = summary[subject] = {"short_span": [], "flash_band_isocortex": []}
        inside = []
        for shank in range(4):
            raw = [
                pd.read_parquet(RESULTS / f"{subject}_{shank}_{bank}.pqt")
                for bank in (0, 1)
            ]
            tables = [denoised(t, f"{subject}_{shank}_{b}") for b, t in enumerate(raw)]
            inside += [t[t["axial_um"] - IBL_FIRST_SITE_UM < INSIDE_UM] for t in tables]
            out = predict(models, tables)
            whole = pd.concat(raw)
            stitched = predict(models, [denoised(whole, f"{subject}_{shank}")])
            out["stitched"] = stitched["transformer"]
            out["plan"] = planned(shank, out["z"])
            versions = {k: out[k] for k in ("transformer", "xgboost", "stitched")}
            add_borders(subject, shank, out["z"], out["plan"], versions)
            band = out[out["z"].between(*FLASH_BAND_UM[subject])]
            info["flash_band_isocortex"].append(
                float((band["transformer"] == "Isocortex").mean())
            )
            info["short_span"].append(isocortex(whole, TASK_SPAN_UM[subject][shank]))
            channels.append(out.assign(subject=subject, shank=shank))
        mouse = pd.concat(channels[-4:])
        above = mouse[mouse["z"] >= OUTSIDE_UM[subject]]
        info["void_above"] = {
            k: (above[k] == "void").groupby(above["shank"]).mean().tolist()
            for k in models
        }
        lowest = mouse[mouse["outside_label"]].groupby("shank")["z"].min()
        info["lowest_outside_label_um"] = lowest.to_dict()
        info["decoder_agreement"] = float(
            (mouse["transformer"] == mouse["xgboost"]).mean()
        )
        for what in ("probability", "agreement"):
            info[f"median_{what}"] = {
                k: float(mouse[f"{k}_{what}"].median()) for k in models
            }
        ranges[subject] = outside_range(pd.concat(inside), models)

    raw = pd.read_parquet(RESULTS / "ibl.pqt").sort_values(["axial_um", "lateral_um"])
    truth = raw.pop("histology").to_numpy()
    table = denoised(raw, "ibl")
    out = predict(models, [table])
    out["plan"] = truth
    add_borders("IBL", 0, out["z"], truth, {k: out[k] for k in models})
    summary["IBL"] = {
        "accuracy": {k: float((out[k] == truth).mean()) for k in models},
        "median_probability": {
            k: float(out[f"{k}_probability"].median()) for k in models
        },
        "short_span": isocortex(raw, IBL_SPAN_UM),
    }
    channels.append(out.assign(subject="IBL", shank=0))
    ranges["IBL"] = outside_range(table, models)

    borders = pd.DataFrame(borders)
    for (subject, version), part in borders.dropna().groupby(["subject", "version"]):
        by_shank = part.groupby("shank")["offset_um"].median()
        result = summary[subject][version] = {
            "found": len(part),
            "median_offset_um": float(part["offset_um"].median()),
            "range_over_shanks_um": float(by_shank.max() - by_shank.min()),
        }
        if subject == "GRB061":
            near = abs(result["median_offset_um"] - CSD_OFFSET_UM) <= 200
            agrees = near and result["range_over_shanks_um"] < 300
            unclear = len(part) < 6 or len(by_shank) < 3
            result["verdict"] = (
                "unclear" if unclear else "agrees" if agrees else "does not agree"
            )

    channels, ranges = pd.concat(channels, ignore_index=True), pd.DataFrame(ranges)
    channels.to_csv(RESULTS / "channels.csv", index=False)
    borders.to_csv(RESULTS / "borders.csv", index=False)
    ranges.to_csv(RESULTS / "outside_training_range.csv")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(borders.to_string())
    print(ranges.round(2).to_string())
    plot(channels, borders)


def plot(channels: pd.DataFrame, borders: pd.DataFrame) -> None:
    """One row per mouse: regions against depth for each shank, then the offsets."""
    borders = borders[borders["version"] == "transformer"]
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(
            2,
            5,
            figsize=(11, 8),
            width_ratios=[1, 1, 1, 1, 1.5],
            layout="constrained",
        )
        for row, subject in enumerate(MICE):
            for shank, axis in enumerate(axes[row, :4]):
                part = channels[
                    (channels["subject"] == subject) & (channels["shank"] == shank)
                ]
                for x, kind in ((0, "plan"), (1.5, "transformer"), (2.6, "xgboost")):
                    color = [
                        to_rgb(REGION_COLORS.get(r, REGION_COLORS["other"]))
                        for r in part[kind]
                    ]
                    # The two sites of a row side by side.
                    axis.imshow(
                        np.reshape(color, (-1, 2, 3)),
                        extent=(x, x + 1, -7.5, 5752.5),
                        origin="lower",
                        aspect="auto",
                        interpolation="nearest",
                    )
                probability = part.groupby("z")["transformer_probability"].mean()
                axis.plot(3.9 + probability, probability.index, color="black", lw=0.7)
                for x in (3.9, 4.9):
                    axis.axvline(x, color=REFERENCE_COLOR, lw=0.6)
                axis.plot([5.2, 5.2], FLASH_BAND_UM[subject], color="black", lw=2.5)
                axis.set_xlim(-0.1, 5.7)
                axis.set_ylim(0, 5760)
                axis.set_title(f"shank {shank}", fontsize=8)
                axis.set_xticks(
                    [0.5, 2, 3.1, 4.4],
                    [
                        "plan",
                        "predicted:\nwhole probe",
                        "predicted:\nsingle channel",
                        "probability\n(0 to 1)",
                    ],
                    rotation=90,
                )
                axis.set_yticks(
                    [0, 1000, 2000, 2872, 4000, 5000],
                    ["0", "1000", "2000", "banks\njoin", "4000", "5000"]
                    if shank == 0
                    else [],
                )
            axes[row, 0].text(
                5.5,
                np.mean(FLASH_BAND_UM[subject]),
                "flash response",
                rotation=90,
                va="center",
                ha="center",
                fontsize=7,
            )
            axes[row, 0].set_ylabel(f"{subject}: distance from tip (µm)")

            axis = axes[row, 4]
            for i, name in enumerate(BORDERS):
                values = borders[
                    (borders["subject"] == subject) & (borders["border"] == name)
                ]
                axis.plot(
                    i + (values["shank"] - 1.5) * 0.12,
                    values["offset_um"],
                    mouse_marker(subject),
                    color="black",
                    ms=5,
                )
                axis.text(
                    i,
                    0.01,
                    f"{values['offset_um'].notna().sum()} of 4 found",
                    transform=axis.get_xaxis_transform(),
                    ha="center",
                    fontsize=7,
                )
            axis.axhline(0, color=REFERENCE_COLOR, lw=0.8, ls="--")
            axis.text(2.45, 0, "plan", color="0.4", va="bottom", ha="right")
            if subject == "GRB061":
                low, high = CSD_OFFSET_UM - 200, CSD_OFFSET_UM + 200
                axis.axhspan(low, high, color="0.9", zorder=0)
                axis.text(
                    2.45,
                    high,
                    "flash CSD ± 200 µm",
                    color="0.4",
                    va="bottom",
                    ha="right",
                )
            axis.set_xlim(-0.5, 2.5)
            axis.set_xticks(range(3), [b.replace("-", "-\n") for b in BORDERS])
            axis.set_ylabel("predicted − planned border (µm)")
        limits = np.array([axis.get_ylim() for axis in axes[:, 4]])
        low, high = limits[:, 0].min(), limits[:, 1].max()
        for axis in axes[:, 4]:
            axis.set_ylim(low - 0.1 * (high - low), high)
        for shank, region, z, text in (
            (0, "void", 4600, "outside the brain"),
            (0, "Isocortex", 3030, "cortex"),
            (0, "HPF", 1740, "hippocampus"),
            (0, "TH", 500, "thalamus"),
            (2, "root", 2550, "fibers"),
            (3, "other", 1400, "other region"),
        ):
            axes[0, shank].text(
                1.25,
                z,
                text,
                color=REGION_COLORS[region],
                rotation=90,
                va="center",
                ha="center",
                fontsize=7,
            )
        label_panels([axes[0, 0], axes[0, 4], axes[1, 0], axes[1, 4]])
        print("figure", save_figure(figure, FIGURE))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    features = steps.add_parser("features")
    features.add_argument("survey", type=Path)
    features.add_argument("--jobs", type=int, default=1)
    steps.add_parser("control")
    steps.add_parser("predict")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.step == "features":
        Parallel(n_jobs=args.jobs)(
            delayed(survey_features)(args.survey, mouse, block)
            for mouse in MICE
            for block in survey_blocks(args.survey, mouse)
        )
    elif args.step == "control":
        ibl_features()
    else:
        predict_all()


if __name__ == "__main__":
    main()
