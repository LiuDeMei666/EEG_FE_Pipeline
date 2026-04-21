"""Utilities for Physionet Motor Imagery (EEGMMIDB)."""

from pathlib import Path

import mne
import numpy as np

_HAND_RUNS = [4, 8, 12]
_FEET_RUNS = [6, 10, 14]
_LABEL_MAP_HAND = {
    'T0': 5,  # rest
    'T1': 1,  # left_hand
    'T2': 2,  # right_hand
}
_LABEL_MAP_FEET = {
    'T0': 5,  # rest
    'T1': 4,  # hands
    'T2': 3,  # feet
}
_DEFAULT_CACHE_DIRNAME = 'processed_physionetmi_v1_160hz_3s'


def _subject_dir(raw_root, subject):
    return Path(raw_root) / f'S{int(subject):03d}'


def _rename_channels(raw):
    raw.rename_channels(lambda x: x.strip('.'))
    raw.rename_channels(lambda x: x.upper())
    renames = {
        'AFZ': 'AFz', 'PZ': 'Pz', 'FPZ': 'Fpz', 'FCZ': 'FCz', 'FP1': 'Fp1', 'CZ': 'Cz',
        'OZ': 'Oz', 'POZ': 'POz', 'IZ': 'Iz', 'CPZ': 'CPz', 'FP2': 'Fp2', 'FZ': 'Fz',
    }
    existing = {k: v for k, v in renames.items() if k in raw.ch_names}
    if existing:
        raw.rename_channels(existing)
    return raw


def _epoch_run(edf_path, label_map, tmin=0.0, tmax=3.0):
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose='ERROR')
    raw.pick_types(eeg=True)
    raw = _rename_channels(raw)
    event_id = {'T0': 1, 'T1': 2, 'T2': 3}
    events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose='ERROR')
    sfreq = float(raw.info['sfreq'])
    effective_tmax = float(tmax) - (1.0 / sfreq)
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=float(tmin),
        tmax=effective_tmax,
        baseline=None,
        preload=True,
        proj=False,
        reject_by_annotation=False,
        verbose='ERROR',
    )
    X = epochs.get_data(copy=False).astype(np.float32)
    code_to_desc = {1: 'T0', 2: 'T1', 3: 'T2'}
    y = np.asarray([label_map[code_to_desc[int(code)]] for code in epochs.events[:, -1]], dtype=np.int64).reshape(-1, 1)
    return X, y, epochs.ch_names, float(epochs.info['sfreq'])


def _get_cache_path(raw_root, subject, cache_dir=None):
    cache_root = Path(cache_dir) if cache_dir else Path(raw_root) / _DEFAULT_CACHE_DIRNAME
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root / f'PMI{int(subject):03d}.npz'


def build_subject_cache(raw_root, subject, cache_dir=None):
    cache_path = _get_cache_path(raw_root, subject, cache_dir=cache_dir)
    if cache_path.exists():
        return str(cache_path)

    subj_dir = _subject_dir(raw_root, subject)
    if not subj_dir.exists():
        raise FileNotFoundError(f'PhysionetMI subject directory not found: {subj_dir}')

    data_parts = []
    label_parts = []
    ch_names_ref = None
    sfreq_ref = None

    for run in _HAND_RUNS:
        edf_path = subj_dir / f'S{int(subject):03d}R{int(run):02d}.edf'
        X, y, ch_names, sfreq = _epoch_run(edf_path, _LABEL_MAP_HAND)
        data_parts.append(X)
        label_parts.append(y)
        ch_names_ref = ch_names if ch_names_ref is None else ch_names_ref
        sfreq_ref = sfreq if sfreq_ref is None else sfreq_ref

    for run in _FEET_RUNS:
        edf_path = subj_dir / f'S{int(subject):03d}R{int(run):02d}.edf'
        X, y, ch_names, sfreq = _epoch_run(edf_path, _LABEL_MAP_FEET)
        data_parts.append(X)
        label_parts.append(y)
        ch_names_ref = ch_names if ch_names_ref is None else ch_names_ref
        sfreq_ref = sfreq if sfreq_ref is None else sfreq_ref

    X_all = np.concatenate(data_parts, axis=0).astype(np.float32)
    y_all = np.concatenate(label_parts, axis=0).astype(np.int64)
    np.savez_compressed(
        cache_path,
        data=X_all,
        label=y_all,
        sfreq=np.asarray([sfreq_ref], dtype=np.float32),
        channels=np.asarray(ch_names_ref, dtype=object),
    )
    return str(cache_path)


def load_subject_trials(raw_root, subject, cache_dir=None):
    cache_path = build_subject_cache(raw_root, subject, cache_dir=cache_dir)
    with np.load(cache_path, allow_pickle=True) as npz:
        data = npz['data'].astype(np.float32)
        label = npz['label'].astype(np.int64)
    return data, label
