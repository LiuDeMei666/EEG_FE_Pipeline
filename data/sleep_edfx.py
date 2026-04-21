"""Utilities for Sleep-EDF Expanded sleep staging datasets."""

from pathlib import Path

import mne
import numpy as np

_EVENT_ID = {
    'Sleep stage W': 1,
    'Sleep stage 1': 2,
    'Sleep stage 2': 3,
    'Sleep stage 3': 4,
    'Sleep stage 4': 5,
    'Sleep stage R': 6,
}

_LABEL_MAP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 5}
_DEFAULT_CACHE_DIRNAME = 'processed_sleepedfx_v1_fpzcz_30s_100hz_5cls'
_TARGET_CHANNEL = 'EEG Fpz-Cz'


def list_sleepedfx_subject_codes(raw_root, cache_dir=None):
    cache_root = Path(cache_dir) if cache_dir else Path(raw_root) / _DEFAULT_CACHE_DIRNAME
    if cache_root.exists():
        codes = sorted(
            p.stem.replace('SEDFX_', '')
            for p in cache_root.glob('SEDFX_SC*.npz')
        )
        if codes:
            return codes

    root = Path(raw_root) / 'sleep-cassette'
    psg_files = sorted(root.glob('SC4*-PSG.edf'))
    codes = sorted({p.name.split('-')[0][:5] for p in psg_files})
    if not codes:
        raise FileNotFoundError(f'No Sleep-EDF PSG files found under {root}')
    return codes


def get_sleepedfx_subject_code(n_sub, raw_root, cache_dir=None):
    codes = list_sleepedfx_subject_codes(raw_root, cache_dir=cache_dir)
    idx = int(n_sub) - 1
    if idx < 0 or idx >= len(codes):
        raise ValueError(f'SleepEDFx subject index out of range: {n_sub}')
    return codes[idx]


def _pair_recordings(raw_root, subject_code):
    root = Path(raw_root) / 'sleep-cassette'
    psg_files = sorted(root.glob(f'{subject_code}*-PSG.edf'))
    hyp_files = sorted(root.glob(f'{subject_code}*-Hypnogram.edf'))
    hyp_by_night = {p.name.split('-')[0][:6]: p for p in hyp_files}
    pairs = []
    for psg_path in psg_files:
        night_id = psg_path.name.split('-')[0][:6]
        hyp_path = hyp_by_night.get(night_id)
        if hyp_path is None:
            raise FileNotFoundError(f'Missing hypnogram for {psg_path.name}')
        pairs.append((psg_path, hyp_path))
    if not pairs:
        raise FileNotFoundError(f'No PSG/Hypnogram pairs found for {subject_code}')
    return pairs


def _pick_fpzcz(raw):
    if _TARGET_CHANNEL in raw.ch_names:
        raw.pick([_TARGET_CHANNEL])
        return raw
    for ch_name in raw.ch_names:
        if ch_name.strip().lower() == _TARGET_CHANNEL.lower():
            raw.pick([ch_name])
            return raw
    raise ValueError(f'{_TARGET_CHANNEL} not found. Available channels: {raw.ch_names}')


def _epoch_pair(psg_path, hyp_path, epoch_seconds=30.0):
    raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose='ERROR')
    raw = _pick_fpzcz(raw)
    annotations = mne.read_annotations(str(hyp_path))
    raw.set_annotations(annotations, emit_warning=False)
    events, _ = mne.events_from_annotations(
        raw,
        event_id=_EVENT_ID,
        chunk_duration=float(epoch_seconds),
        verbose='ERROR',
    )
    sfreq = float(raw.info['sfreq'])
    effective_tmax = float(epoch_seconds) - (1.0 / sfreq)
    epochs = mne.Epochs(
        raw,
        events,
        event_id=None,
        tmin=0.0,
        tmax=effective_tmax,
        baseline=None,
        preload=True,
        proj=False,
        reject_by_annotation=False,
        verbose='ERROR',
    )
    x = epochs.get_data(copy=False).astype(np.float32)
    y = np.asarray([_LABEL_MAP[int(code)] for code in epochs.events[:, -1]], dtype=np.int64).reshape(-1, 1)
    return x, y, float(epochs.info['sfreq']), epochs.ch_names


def _get_cache_path(raw_root, subject_code, cache_dir=None):
    cache_root = Path(cache_dir) if cache_dir else Path(raw_root) / _DEFAULT_CACHE_DIRNAME
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root / f'SEDFX_{subject_code}.npz'


def build_subject_cache(raw_root, subject_code, cache_dir=None):
    cache_path = _get_cache_path(raw_root, subject_code, cache_dir=cache_dir)
    if cache_path.exists():
        return str(cache_path)

    data_parts = []
    label_parts = []
    sfreq_ref = None
    ch_names_ref = None
    night_ids = []
    for psg_path, hyp_path in _pair_recordings(raw_root, subject_code):
        x, y, sfreq, ch_names = _epoch_pair(psg_path, hyp_path)
        data_parts.append(x)
        label_parts.append(y)
        sfreq_ref = sfreq if sfreq_ref is None else sfreq_ref
        ch_names_ref = ch_names if ch_names_ref is None else ch_names_ref
        night_ids.append(psg_path.name.split('-')[0][:6])

    x_all = np.concatenate(data_parts, axis=0).astype(np.float32)
    y_all = np.concatenate(label_parts, axis=0).astype(np.int64)
    np.savez_compressed(
        cache_path,
        data=x_all,
        label=y_all,
        sfreq=np.asarray([sfreq_ref], dtype=np.float32),
        channels=np.asarray(ch_names_ref, dtype=object),
        subject_code=np.asarray([subject_code], dtype=object),
        night_ids=np.asarray(night_ids, dtype=object),
    )
    return str(cache_path)


def load_sleepedfx_subject_trials(raw_root, subject_code, cache_dir=None):
    cache_path = build_subject_cache(raw_root, subject_code, cache_dir=cache_dir)
    with np.load(cache_path, allow_pickle=True) as npz:
        data = npz['data'].astype(np.float32)
        label = npz['label'].astype(np.int64)
    return data, label
