"""Utilities for the High-Gamma Dataset (Schirrmeister2017 / HGD).

This module converts raw EDF files into cached trial tensors with the same
shape convention used by the existing pipeline: [trials, channels, time].
It preserves the official train/test split (11 runs train, 2 runs test)
provided by the dataset.
"""

import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import mne
from moabb.datasets import Schirrmeister2017
from moabb.datasets.schirrmeister2017 import GIN_URL

_LABEL_MAP = {
    'left_hand': 1,
    'right_hand': 2,
    'feet': 3,
    'rest': 4,
}
_DEFAULT_CACHE_DIRNAME = 'processed_hgd_v1_250hz_4s'
_DEFAULT_MOABB_ROOT = '/home/quanyj/LIUDEMEI/data/moabb_data'


def _direct_download_edf(split, subject, target_path):
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + '.download')
    url = f"{GIN_URL}/{split}/{int(subject)}.edf"
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp_path, 'wb') as fout:
        shutil.copyfileobj(response, fout)
    tmp_path.replace(target_path)
    return str(target_path)


def _is_real_file(path):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return False
    if path.stat().st_size <= 1024:
        try:
            txt = path.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            return False
        if 'annex/objects' in txt:
            return False
    return True


def _resolve_edf_paths(raw_root, subject, moabb_root=None):
    raw_root_p = Path(raw_root)
    train_local = raw_root_p / 'data' / 'train' / f'{subject}.edf'
    test_local = raw_root_p / 'data' / 'test' / f'{subject}.edf'
    if _is_real_file(train_local) and _is_real_file(test_local):
        return str(train_local), str(test_local)

    try:
        if not _is_real_file(train_local):
            _direct_download_edf('train', subject, train_local)
        if not _is_real_file(test_local):
            _direct_download_edf('test', subject, test_local)
        if _is_real_file(train_local) and _is_real_file(test_local):
            return str(train_local), str(test_local)
    except Exception:
        pass

    moabb_root = moabb_root or _DEFAULT_MOABB_ROOT
    os.makedirs(moabb_root, exist_ok=True)
    ds = Schirrmeister2017()
    train_path, test_path = ds.data_path(subject, path=moabb_root)
    return train_path, test_path


def _epoch_raw_to_trials(edf_path, tmin=0.0, tmax=4.0, resample_hz=250.0):
    ds = Schirrmeister2017()
    raw = mne.io.read_raw_edf(edf_path, infer_types=True, preload=True, verbose='ERROR')
    raw.pick_types(eeg=True)

    event_id = ds.event_id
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
    if resample_hz is not None and abs(float(epochs.info['sfreq']) - float(resample_hz)) > 1e-6:
        epochs = epochs.copy().resample(float(resample_hz), verbose='ERROR')

    X = epochs.get_data(copy=False).astype(np.float32)
    code_to_name = {int(v): k for k, v in event_id.items()}
    y = np.asarray([_LABEL_MAP[code_to_name[int(code)]] for code in epochs.events[:, -1]], dtype=np.int64)
    y = y.reshape(-1, 1)
    return X, y, epochs.ch_names, float(epochs.info['sfreq'])


def _get_cache_paths(raw_root, subject, cache_dir=None):
    cache_root = Path(cache_dir) if cache_dir else Path(raw_root) / _DEFAULT_CACHE_DIRNAME
    cache_root.mkdir(parents=True, exist_ok=True)
    train_cache = cache_root / f'HGD{subject:02d}T.npz'
    test_cache = cache_root / f'HGD{subject:02d}E.npz'
    return train_cache, test_cache


def build_subject_cache(raw_root, subject, cache_dir=None, moabb_root=None):
    train_cache, test_cache = _get_cache_paths(raw_root, subject, cache_dir=cache_dir)
    if train_cache.exists() and test_cache.exists():
        return str(train_cache), str(test_cache)

    train_edf, test_edf = _resolve_edf_paths(raw_root, subject, moabb_root=moabb_root)
    X_train, y_train, ch_names, sfreq = _epoch_raw_to_trials(train_edf)
    np.savez_compressed(train_cache, data=X_train.astype(np.float32), label=y_train.astype(np.int64), sfreq=np.asarray([sfreq]), channels=np.asarray(ch_names, dtype=object))

    X_test, y_test, ch_names_test, sfreq_test = _epoch_raw_to_trials(test_edf)
    np.savez_compressed(test_cache, data=X_test.astype(np.float32), label=y_test.astype(np.int64), sfreq=np.asarray([sfreq_test]), channels=np.asarray(ch_names_test, dtype=object))
    return str(train_cache), str(test_cache)


def load_subject_split(raw_root, subject, mode='train', cache_dir=None, moabb_root=None):
    train_cache, test_cache = build_subject_cache(raw_root, subject, cache_dir=cache_dir, moabb_root=moabb_root)
    cache_path = train_cache if mode == 'train' else test_cache
    with np.load(cache_path, allow_pickle=True) as npz:
        data = npz['data'].astype(np.float32)
        label = npz['label'].astype(np.int64)
    return data, label
