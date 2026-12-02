"""Data preparation for BCI2a, BCI2b and OpenBMI SD/SI experiments."""

from __future__ import annotations
import os, json, hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedKFold, train_test_split
from augmentation import (
    subject_augmentation_seeds, _sha256_array, segment_and_recombine_augmented_only,
    boundary_smoothing, _apply_global_scaling, sj_sr,
    combine_original_and_augmented, segment_recombine,
)

OFFICIAL_ROOT = Path("data/BCI2a")
CLASS_NAMES = ("left_hand", "right_hand")


def _load_official_session(subject: int, session: str) -> tuple[np.ndarray, np.ndarray]:
    """Read one official GDF session and extract cue-relative [0, 4) seconds.

    Training GDF files expose cue annotations 769..772. Evaluation files hide
    the cue identity as event 783 but retain its exact cue timestamp; their
    ordered class labels are supplied by the competition's true-label MAT file.
    """
    import mne

    gdf_path = OFFICIAL_ROOT / "gdf" / f"A{subject:02d}{session}.gdf"
    label_path = OFFICIAL_ROOT / "true_labels" / f"A{subject:02d}{session}.mat"
    if not gdf_path.exists() or not label_path.exists():
        raise FileNotFoundError(
            f"Missing official BCICIV2a files: {gdf_path} or {label_path}"
        )
    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose="ERROR")
    if raw.info["sfreq"] != 250:
        raise ValueError(f"Unexpected sampling rate in {gdf_path}: {raw.info['sfreq']}")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    if session == "T":
        cue_ids = {event_id[str(code)]: code - 769 for code in range(769, 773)}
        cue_events = events[np.isin(events[:, -1], list(cue_ids))]
        labels = np.asarray(
            [cue_ids[int(code)] for code in cue_events[:, -1]], dtype=np.int64
        )
    elif session == "E":
        cue_events = events[events[:, -1] == event_id["783"]]
        labels = (
            np.asarray(loadmat(label_path)["classlabel"], dtype=np.int64).reshape(-1)
            - 1
        )
    else:
        raise ValueError(session)
    if len(cue_events) != 288 or len(labels) != 288:
        raise ValueError(
            f"{gdf_path.name}: expected 288 cues/labels, got {len(cue_events)}/{len(labels)}"
        )

    # First 22 channels are EEG; last three are EOG and must not be classified.
    eeg = raw.get_data(picks=np.arange(22))
    trials = np.empty((len(cue_events), 22, 1000), dtype=np.float64)
    for index, sample in enumerate(cue_events[:, 0]):
        start = int(sample)
        stop = start + 1000
        segment = eeg[:, start:stop]
        if segment.shape != (22, 1000):
            raise ValueError(f"{gdf_path.name} trial {index}: got {segment.shape}")
        trials[index] = segment * 1e6  # volts -> microvolts
    del raw, eeg
    return trials, labels


def load_bciciv2a(
    subjects: list[int],
) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load official BCI2a training and evaluation sessions."""
    loaded: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for subject in subjects:
        print(f"Reading official GDF files for subject {subject} ...")
        loaded[subject] = {
            "train": _load_official_session(subject, "T"),
            "test": _load_official_session(subject, "E"),
        }
    return loaded


def validate_raw_shapes(
    data: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]
) -> None:
    for subject, sessions in data.items():
        for session_name, (x, y) in sessions.items():
            if x.ndim != 3 or x.shape[1:] != (22, 1000):
                raise ValueError(
                    f"Subject {subject} {session_name}: expected (N,22,1000), got {x.shape}. "
                    "The cue-relative [0,4) s epoch extraction is not compatible."
                )
            if len(x) != len(y):
                raise ValueError(
                    f"Subject {subject} {session_name}: X/y length mismatch"
                )
            unique, counts = np.unique(y, return_counts=True)
            if not np.array_equal(unique, np.arange(4)):
                raise ValueError(f"Subject {subject} {session_name}: labels={unique}")
            if counts.min() <= 0:
                raise ValueError(f"Subject {subject} {session_name}: empty class")


def zscore_from_train(
    train_x: np.ndarray, test_x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    # Fit one scalar mean and standard deviation to the training array.
    mean = float(np.mean(train_x, dtype=np.float64))
    std = float(np.std(train_x, dtype=np.float64))
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid training standard deviation: {std}")
    train_x = ((train_x - mean) / std).astype(np.float32, copy=False)
    test_x = ((test_x - mean) / std).astype(np.float32, copy=False)
    return train_x, test_x, mean, std


CHANNELS = [
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
]
POLICY = "OpenBMI_author_full200_20ch_resample_epoch_butter5_4_30_no_zscore"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_openbmi_subject(root, subject):
    path = Path(root) / f"subject{subject:02d}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if (
        meta["policy"] != POLICY
        or meta["subject"] != subject
        or meta["npz_sha256"] != file_sha256(path)
    ):
        raise ValueError("Author input mismatch")
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    for name in ("train", "test"):
        x, y = data[name + "_x"], data[name + "_y"]
        if (
            x.shape != (200, 20, 1000)
            or not np.isfinite(x).all()
            or not np.array_equal(np.bincount(y, minlength=2), [100, 100])
        ):
            raise ValueError("Author session validation failed")
        if not np.array_equal(np.bincount(data[name + "_blocks"]), [100, 100]):
            raise ValueError("Missing offline/online block")
    return data, meta


def split_openbmi_sessions(data, protocol, seed=42):
    if protocol == "sd":
        dev, test = train_test_split(
            np.arange(200), test_size=0.25, random_state=seed, stratify=data["train_y"]
        )
        return (
            data["train_x"][dev],
            data["train_y"][dev],
            data["train_x"][test],
            data["train_y"][test],
            dict(
                development_original_indices=dev.tolist(),
                test_original_indices=test.tolist(),
                test_blocks=data["train_blocks"][test].tolist(),
                test_session=1,
            ),
        )
    if protocol != "si":
        raise ValueError(protocol)
    return (
        data["train_x"],
        data["train_y"],
        data["test_x"],
        data["test_y"],
        dict(
            development_original_indices=list(range(200)),
            test_original_indices=list(range(200)),
            test_blocks=data["test_blocks"].tolist(),
            test_session=2,
        ),
    )


def _extract_bci2b_run(raw: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    import mne

    if float(raw.info["sfreq"]) != 250.0:
        raise ValueError(f"BCI2b sampling rate must be 250 Hz, got {raw.info['sfreq']}")
    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False, exclude=[])
    if len(eeg_picks) != 3:
        raise ValueError(f"BCI2b must expose 3 EEG channels, got {len(eeg_picks)}")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    missing = [name for name in CLASS_NAMES if name not in event_id]
    if missing:
        raise ValueError(
            f"BCI2b annotations are missing {missing}; available={event_id}"
        )
    code_to_label = {event_id[name]: label for label, name in enumerate(CLASS_NAMES)}
    cues = events[np.isin(events[:, -1], list(code_to_label))]
    continuous = raw.get_data(picks=eeg_picks)
    trials = np.empty((len(cues), 3, 1000), dtype=np.float64)
    labels = np.empty(len(cues), dtype=np.int64)
    for index, event in enumerate(cues):
        start = int(event[0] - raw.first_samp)
        segment = continuous[:, start : start + 1000]
        if segment.shape != (3, 1000):
            raise ValueError(f"BCI2b truncated trial {index}: {segment.shape}")
        trials[index] = segment * 1e6
        labels[index] = code_to_label[int(event[-1])]
    return trials, labels


def fold_indices(labels, seed=42):
    return list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(
            np.zeros(len(labels)), labels
        )
    )


def prepare_bci2a(sessions, protocol, subject, seed=42):
    tx, ty = sessions["train"]
    if protocol == "sd":
        development, test_indices = train_test_split(
            np.arange(len(ty)),
            test_size=0.25,
            random_state=seed,
            shuffle=True,
            stratify=ty,
        )
        dx, dy, ex, ey = (
            tx[development],
            ty[development],
            tx[test_indices],
            ty[test_indices],
        )
        test_session = "T"
    elif protocol == "si":
        development = np.arange(len(ty))
        ex, ey = sessions["test"]
        test_indices = np.arange(len(ey))
        dx, dy = tx, ty
        test_session = "E"
    else:
        raise ValueError(protocol)
    dx, ex, mean, std = zscore_from_train(dx, ex)
    ax, ay, permutation, aug_meta = sj_sr(dx, dy, subject, seed)
    dx, dy = combine_original_and_augmented(dx, dy, ax, ay, permutation)
    meta = dict(
        protocol=protocol,
        subject=subject,
        augmentation="e6",
        development_original_indices=development.tolist(),
        test_original_indices=test_indices.tolist(),
        test_session=test_session,
        development_trials=len(dx),
        test_trials=len(ex),
        mean=mean,
        std=std,
        augmentation_metadata=aug_meta,
        development_sha256=_sha256_array(dx),
        development_labels_sha256=_sha256_array(dy),
        test_sha256=_sha256_array(ex),
        test_labels_sha256=_sha256_array(ey),
        preprocessing="cue[0,4)s250Hz;22channels;no added bandpass;development scalar normalization;offline augmentation before fivefold",
    )
    return dx, dy, ex, ey, meta


def load_bci2b(protocol):
    from moabb.datasets import BNCI2014_004

    source = BNCI2014_004().get_data(subjects=list(range(1, 10)))
    raw = {}
    records = {}
    for subject, sessions in source.items():
        names = sorted(sessions)
        if len(names) != 5:
            raise ValueError("Expected5 official sessions")
        selected = [names[1]] if protocol == "sd" else names
        parts = {"train": [], "test": []}
        for name in selected:
            split = "train" if protocol == "sd" or name.endswith("train") else "test"
            parts[split] += [
                _extract_bci2b_run(sessions[name][run])
                for run in sorted(sessions[name])
            ]
        raw[subject] = {
            k: (
                np.concatenate([x for x, y in rows]),
                np.concatenate([y for x, y in rows]),
            )
            for k, rows in parts.items()
            if rows
        }
        records[subject] = dict(
            selected_sessions=selected,
            author_session_id=(
                "session_1" if protocol == "sd" else "all official sessions"
            ),
            chronological_session=2 if protocol == "sd" else None,
            trial_window="annotation cue0-4s;modernMOABB annotation already includes3s task offset",
            raw_hashes={
                k: [_sha256_array(x), _sha256_array(y)]
                for k, (x, y) in raw[subject].items()
            },
        )
    return raw, records


def prepare_subject_data(
    dataset, protocol, subject, sessions, rng, noaug=False, seed=42
):
    if dataset == "BCI2a" and not noaug:
        dx, dy, ex, ey, meta = prepare_bci2a(sessions, protocol, subject, seed=seed)
        return (dx, dy, ex, ey), meta, fold_indices(dy, seed)
    if dataset == "OpenBMI":
        dx, dy, ex, ey, meta = split_openbmi_sessions(sessions, protocol, seed=seed)
    else:
        tx, ty = sessions["train"]
        if protocol == "sd":
            dev, test = train_test_split(
                np.arange(len(ty)), test_size=0.25, random_state=seed, stratify=ty
            )
            dx, dy, ex, ey = tx[dev], ty[dev], tx[test], ty[test]
        else:
            dev = np.arange(len(ty))
            test = np.arange(len(sessions["test"][1]))
            dx, dy = tx, ty
            ex, ey = sessions["test"]
        dx, ex, mean, std = zscore_from_train(dx, ex)
        meta = dict(
            development_original_indices=dev.tolist(),
            test_original_indices=test.tolist(),
            mean=mean,
            std=std,
        )
    if not noaug:
        dx, dy = segment_recombine(dx, dy, rng)
    meta.update(
        subject=subject,
        protocol=protocol,
        development_trials=len(dy),
        test_trials=len(ey),
        augmentation="none" if noaug else "e0_author_sr",
    )
    return (dx, dy, ex, ey), meta, fold_indices(dy, seed)


def iter_subject_data(dataset, protocol, subjects, data_root, noaug=False, seed=42):
    global OFFICIAL_ROOT
    if dataset not in ("BCI2a", "BCI2b", "OpenBMI") or protocol not in ("sd", "si"):
        raise ValueError("Expected a supported dataset and SD/SI")
    subjects = sorted(subjects)
    maximum = 54 if dataset == "OpenBMI" else 9
    if (
        not subjects
        or len(set(subjects)) != len(subjects)
        or min(subjects) < 1
        or max(subjects) > maximum
    ):
        raise ValueError("Invalid subjects")
    root = Path(data_root)
    rng = np.random.RandomState(seed)
    if dataset == "BCI2a":
        OFFICIAL_ROOT = root / "BCI2a"
        raw = load_bciciv2a(subjects)
        validate_raw_shapes(raw)
        pool = subjects
    elif dataset == "BCI2b":
        os.environ["MNE_DATA"] = str(root / "mne")
        os.environ["MNE_DATASETS_BNCI_PATH"] = str(root / "mne")
        raw, _ = load_bci2b(protocol)
        pool = range(1, max(subjects) + 1)
    else:
        raw = {}
        pool = range(1, max(subjects) + 1)
    for subject in pool:
        sessions = (
            load_openbmi_subject(root / "OpenBMI", subject)[0]
            if dataset == "OpenBMI"
            else raw[subject]
        )
        arrays, meta, splits = prepare_subject_data(
            dataset, protocol, subject, sessions, rng, noaug, seed=seed
        )
        if subject in subjects:
            yield subject, arrays, meta, splits
