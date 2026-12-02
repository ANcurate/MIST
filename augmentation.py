"""Segmentation, recombination and SJ-SR augmentation."""
from __future__ import annotations
import hashlib
import numpy as np


def subject_augmentation_seeds(subject: int, base_seed: int = 42) -> dict[str, int]:
    subject_seed = 10_000 + base_seed + subject * 100
    return {
        "augmentation_subject_seed": subject_seed,
        "sr_seed": subject_seed,
        "scaling_seed": subject_seed + 1,
    }

def _sha256_array(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()

def segment_and_recombine_augmented_only(
    data: np.ndarray,
    labels: np.ndarray,
    rng: np.random.RandomState,
    segments: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate exactly N class-conditional S&R trials and the combined-pool permutation."""
    if data.ndim != 3 or len(data) != len(labels):
        raise ValueError("Expected data (N,C,T) with one label per trial")
    if segments < 2 or data.shape[-1] % segments:
        raise ValueError("The time dimension must be evenly divisible by segments")
    segment_length = data.shape[-1] // segments
    generated_parts: list[np.ndarray] = []
    generated_labels: list[np.ndarray] = []
    for label in np.unique(labels):
        original = data[labels == label]
        generated = np.empty_like(original)
        for trial_index in range(len(original)):
            source_indices = rng.randint(0, len(original), size=segments)
            for segment_index, source_index in enumerate(source_indices):
                start = segment_index * segment_length
                end = start + segment_length
                generated[trial_index, ..., start:end] = original[
                    source_index, ..., start:end
                ]
        generated_parts.append(generated)
        generated_labels.append(np.full(len(generated), label, dtype=np.int64))
    augmented = np.concatenate(generated_parts).astype(np.float32, copy=False)
    augmented_labels = np.concatenate(generated_labels)
    combined_permutation = rng.permutation(len(data) + len(augmented))
    return augmented, augmented_labels, combined_permutation

def boundary_smoothing(
    data: np.ndarray, segments: int = 8, half_window: int = 4
) -> np.ndarray:
    """Smooth each join over four samples on either side without changing length."""
    if half_window < 1:
        raise ValueError("half_window must be positive")
    if data.shape[-1] % segments:
        raise ValueError("The time dimension must be evenly divisible by segments")
    segment_length = data.shape[-1] // segments
    if half_window * 2 > segment_length:
        raise ValueError("Smoothing window is larger than a segment")
    smoothed = data.copy()
    ramp = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, half_window)))).astype(
        data.dtype
    )
    left_ramp = ramp.reshape((1,) * (data.ndim - 1) + (half_window,))
    right_ramp = ramp[::-1].copy().reshape((1,) * (data.ndim - 1) + (half_window,))
    for segment_index in range(1, segments):
        boundary = segment_index * segment_length
        jump = data[..., boundary] - data[..., boundary - 1]
        correction = (0.5 * jump)[..., None]
        smoothed[..., boundary - half_window : boundary] += correction * left_ramp
        smoothed[..., boundary : boundary + half_window] -= correction * right_ramp
    return smoothed

def _apply_global_scaling(
    data: np.ndarray, rng: np.random.RandomState
) -> tuple[np.ndarray, int]:
    scaled = data.copy()
    selected = rng.random_sample(len(data)) < 0.5
    factors = np.ones(len(data), dtype=np.float32)
    factors[selected] = rng.uniform(0.95, 1.05, int(selected.sum())).astype(np.float32)
    scaled *= factors[:, None, None]
    return scaled, int(selected.sum())

def sj_sr(data: np.ndarray, labels: np.ndarray, subject: int, seed: int = 42):
    """SJ-SR: eight-segment recombination, join smoothing and trial scaling."""
    seeds = subject_augmentation_seeds(subject, seed)
    augmented, augmented_labels, permutation = segment_and_recombine_augmented_only(
        data, labels, np.random.RandomState(seeds["sr_seed"]), segments=8
    )
    augmented = boundary_smoothing(augmented, segments=8, half_window=4)
    augmented, scaled_trials = _apply_global_scaling(
        augmented, np.random.RandomState(seeds["scaling_seed"])
    )
    metadata = {
        "subject": subject,
        "base_seed": seed,
        **seeds,
        "augmentation_method": "e6",
        "augmentation_config": dict(
            method="e6",
            segments=8,
            boundary_smoothing=True,
            boundary_half_window=4,
            scaling=True,
            scaling_probability=0.5,
            scaling_low=0.95,
            scaling_high=1.05,
        ),
        "original_trials": int(len(data)),
        "generated_trials": int(len(augmented)),
        "final_training_trials": int(len(data) + len(augmented)),
        "scaled_trials": scaled_trials,
        "source_sha256": _sha256_array(data),
        "augmented_sha256": _sha256_array(augmented),
    }
    return augmented, augmented_labels, permutation, metadata

def combine_original_and_augmented(
    original: np.ndarray,
    original_labels: np.ndarray,
    augmented: np.ndarray,
    augmented_labels: np.ndarray,
    permutation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    data_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    for label in np.unique(original_labels):
        generated = augmented[augmented_labels == label]
        real = original[original_labels == label]
        data_parts.extend((generated, real))
        label_parts.extend(
            (
                np.full(len(generated), label, dtype=np.int64),
                original_labels[original_labels == label],
            )
        )
    combined_data = np.concatenate(data_parts)
    combined_labels = np.concatenate(label_parts)
    if len(permutation) != len(combined_data):
        raise ValueError("Cached combined permutation has the wrong length")
    return combined_data[permutation], combined_labels[permutation]

def segment_recombine(x, y, rng):
    """S&R with the original per-segment random draw order."""
    parts = x.shape[-1] // 125
    xx = []
    yy = []
    for label in np.unique(y):
        original = x[y == label]
        generated = np.empty(original.shape, dtype=np.float64)
        for i in range(len(original)):
            for j in range(parts):
                indices = rng.randint(0, len(original), parts)
                generated[i, ..., j * 125 : (j + 1) * 125] = original[
                    indices[j], ..., j * 125 : (j + 1) * 125
                ]
        xx.extend((generated, original))
        yy.extend((np.full(len(original), label, dtype=np.int64), y[y == label]))
    xx = np.concatenate(xx)
    yy = np.concatenate(yy)
    order = rng.permutation(len(yy))
    return xx[order].astype(np.float32), yy[order]
