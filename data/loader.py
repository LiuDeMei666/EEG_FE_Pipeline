"""Data loading utilities for BCI Competition IV-2a and IV-2b datasets."""
import math
import os

import numpy as np
import scipy.io
import scipy.signal
import torch
from sklearn.model_selection import KFold, StratifiedKFold

from data.ea import apply_ea, compute_mean_cov
from data.ra import apply_ra, compute_mean_riemann_cov
from data.high_gamma import load_subject_split as load_high_gamma_subject_split
from data.physionet_mi import load_subject_trials as load_physionetmi_subject_trials
from data.sleep_edfx import get_sleepedfx_subject_code
from data.sleep_edfx import list_sleepedfx_subject_codes
from data.sleep_edfx import load_sleepedfx_subject_trials


_LOSO_PREFIX = "LOSO"
_EA_CACHE_ROOT = "ea_cache"
_EA_CACHE_VERSION = "subjectwise_v3"
_RA_CACHE_ROOT = "ra_cache"
_RA_CACHE_VERSION = "subjectwise_v1"


def _get_default_sampling_rate(dataset_type):
    if dataset_type == 'A':
        return 250.0
    if dataset_type == 'B':
        return 250.0
    if dataset_type == 'HGD':
        return 250.0
    if dataset_type == 'PhysionetMI':
        return 160.0
    if dataset_type == 'SleepEDFx':
        return 100.0
    raise ValueError(f"Unknown dataset type for sampling rate: {dataset_type}")


def apply_bandpass_filter_trials(data, low_hz, high_hz, sampling_rate, order=5,
                                filter_type='butter', filt_mode='filtfilt', filt_allowance=2.0):
    if low_hz is None or high_hz is None:
        return data.astype(np.float32)
    low_hz = float(low_hz)
    high_hz = float(high_hz)
    sampling_rate = float(sampling_rate)
    filt_allowance = float(filt_allowance)
    if not (0 < low_hz < high_hz < sampling_rate / 2.0):
        raise ValueError(
            f"Invalid bandpass range [{low_hz}, {high_hz}] for sampling rate {sampling_rate}."
        )

    filter_type = str(filter_type).lower()
    filt_mode = str(filt_mode).lower()
    if filter_type == 'butter':
        sos = scipy.signal.butter(order, [low_hz, high_hz], btype='bandpass', fs=sampling_rate, output='sos')
    elif filter_type == 'cheby2':
        nyquist = sampling_rate / 2.0
        f_pass = [low_hz / nyquist, high_hz / nyquist]
        f_stop = [(low_hz - filt_allowance) / nyquist, (high_hz + filt_allowance) / nyquist]
        if f_stop[0] <= 0 or f_stop[1] >= 1:
            raise ValueError(
                f"Invalid Chebyshev stopband {f_stop} for band [{low_hz}, {high_hz}] Hz and fs={sampling_rate}."
            )
        a_stop = 30
        a_pass = 3
        cheby_order, wn = scipy.signal.cheb2ord(f_pass, f_stop, a_pass, a_stop)
        sos = scipy.signal.cheby2(cheby_order, a_stop, wn, btype='bandpass', output='sos')
    else:
        raise ValueError(f"Unsupported bandpass filter_type: {filter_type}")

    if filt_mode == 'filtfilt':
        filtered = scipy.signal.sosfiltfilt(sos, data, axis=-1)
    elif filt_mode == 'filter':
        filtered = scipy.signal.sosfilt(sos, data, axis=-1)
    else:
        raise ValueError(f"Unsupported filt_mode: {filt_mode}")
    return filtered.astype(np.float32)


def load_data(dir_path, dataset_type, n_sub, mode='train'):
    """Load a single subject split and return (data, label)."""
    if dataset_type == 'HGD':
        return load_high_gamma_subject_split(dir_path, n_sub, mode=mode)
    if dataset_type == 'PhysionetMI':
        return load_physionetmi_subject_trials(dir_path, n_sub)
    if dataset_type == 'SleepEDFx':
        subject_code = get_sleepedfx_subject_code(n_sub, dir_path)
        return load_sleepedfx_subject_trials(dir_path, subject_code)
    mode_s = 'T' if mode == 'train' else 'E'
    mat_path = os.path.join(dir_path, '{}{:02d}{}.mat'.format(dataset_type, n_sub, mode_s))
    data_mat = scipy.io.loadmat(mat_path)
    data = data_mat['data'].astype(np.float32)
    label = data_mat['label']
    return data, label


def load_subject_merged(dir_path, dataset_type, n_sub):
    """Load and merge the train/test sessions for one subject."""
    if dataset_type == 'SleepEDFx':
        return load_data(dir_path, dataset_type, n_sub)
    train_data, train_label = load_data(dir_path, dataset_type, n_sub, mode='train')
    test_data, test_label = load_data(dir_path, dataset_type, n_sub, mode='test')
    data = np.concatenate((train_data, test_data), axis=0).astype(np.float32)
    label = np.concatenate((train_label, test_label), axis=0)
    return data, label


def load_data_subject_dependent(dir_path, dataset_type, n_sub):
    """Load train/test data for subject-specific evaluation."""
    train_data, train_label = load_data(dir_path, dataset_type, n_sub, mode='train')
    test_data, test_label = load_data(dir_path, dataset_type, n_sub, mode='test')
    return train_data, train_label, test_data, test_label


def load_data_LOSO_subjects(dir_path, dataset_type, subject, n_total=9):
    """Return LOSO source subjects separately so subject-wise EA can be applied correctly."""
    source_subjects = []
    X_test, y_test = None, None

    for n_sub in range(1, n_total + 1):
        X, y = load_subject_merged(dir_path, dataset_type, n_sub)
        if n_sub == subject:
            X_test = X
            y_test = y
        else:
            source_subjects.append((n_sub, X, y))

    if X_test is None or y_test is None:
        raise ValueError(f"Target subject {subject} was not found in LOSO loading.")

    return source_subjects, X_test, y_test


def concatenate_source_subjects(source_subjects):
    """Concatenate subject-wise source data after optional preprocessing."""
    train_data = np.concatenate([subject_data for _, subject_data, _ in source_subjects], axis=0).astype(np.float32)
    train_label = np.concatenate([subject_label for _, _, subject_label in source_subjects], axis=0)
    return train_data, train_label


def concatenate_source_subjects_with_domains(source_subjects):
    """Concatenate source subjects and keep a per-trial subject/domain id."""
    train_data_list = []
    train_label_list = []
    train_domain_list = []
    for subject_id, subject_data, subject_label in source_subjects:
        train_data_list.append(subject_data)
        train_label_list.append(subject_label)
        domain_ids = np.full((subject_data.shape[0],), int(subject_id), dtype=np.int64)
        train_domain_list.append(domain_ids)
    train_data = np.concatenate(train_data_list, axis=0).astype(np.float32)
    train_label = np.concatenate(train_label_list, axis=0)
    train_domain_ids = np.concatenate(train_domain_list, axis=0)
    return train_data, train_label, train_domain_ids


def load_data_LOSO(dir_path, dataset_type, subject, n_total=9):
    """Leave-One-Subject-Out: use all other subjects for training, target subject for testing."""
    source_subjects, X_test, y_test = load_data_LOSO_subjects(dir_path, dataset_type, subject, n_total=n_total)
    X_train, y_train = concatenate_source_subjects(source_subjects)
    return X_train, y_train, X_test, y_test


def apply_ea_subjectwise(source_subjects, X_test):
    """Apply EA per source subject, then merge aligned subjects for LOSO training."""
    train_data_list = []
    train_label_list = []
    source_ref_covs = []
    source_subject_ids = []

    for subject_id, subject_data, subject_label in source_subjects:
        subject_ref_cov = compute_mean_cov(subject_data)
        train_data_list.append(apply_ea(subject_data, subject_ref_cov))
        train_label_list.append(subject_label)
        source_ref_covs.append(subject_ref_cov)
        source_subject_ids.append(subject_id)

    target_ref_cov = compute_mean_cov(X_test)
    X_test_ea = apply_ea(X_test, target_ref_cov)

    X_train_ea = np.concatenate(train_data_list, axis=0).astype(np.float32)
    y_train = np.concatenate(train_label_list, axis=0)
    source_ref_covs = np.stack(source_ref_covs, axis=0).astype(np.float32)
    source_subject_ids = np.asarray(source_subject_ids, dtype=np.int32)
    return X_train_ea, y_train, X_test_ea, source_ref_covs, target_ref_cov, source_subject_ids


def apply_ea_subject_dependent(train_data, test_data):
    """Apply EA independently to the train and test sessions for subject-dependent runs."""
    train_ref_cov = compute_mean_cov(train_data)
    test_ref_cov = compute_mean_cov(test_data)
    train_data_ea = apply_ea(train_data, train_ref_cov)
    test_data_ea = apply_ea(test_data, test_ref_cov)
    return train_data_ea, test_data_ea, train_ref_cov, test_ref_cov


def get_default_ea_cache_dir(dir_path, dataset_type, ea_mode='per_fold'):
    dataset_name = os.path.basename(os.path.normpath(dir_path))
    dataset_cache_name = f"{dataset_type}_{dataset_name}_{ea_mode}_{_EA_CACHE_VERSION}"
    return os.path.join(os.path.dirname(dir_path), _EA_CACHE_ROOT, dataset_cache_name)


def get_ea_cache_path(dir_path, dataset_type, n_sub, ea_mode='per_fold', ea_cache_dir=None):
    cache_dir = ea_cache_dir or get_default_ea_cache_dir(dir_path, dataset_type, ea_mode=ea_mode)
    return os.path.join(cache_dir, f"subject_{n_sub:02d}_ea.npz")


def save_ea_cache(cache_path, X_train, y_train, X_test, y_test, source_ref_covs, target_ref_cov, source_subject_ids):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_train=X_train.astype(np.float32),
        y_train=y_train,
        X_test=X_test.astype(np.float32),
        y_test=y_test,
        source_ref_covs=source_ref_covs.astype(np.float32),
        target_ref_cov=target_ref_cov.astype(np.float32),
        source_subject_ids=source_subject_ids.astype(np.int32),
    )


def load_ea_cache(cache_path):
    with np.load(cache_path) as cache:
        return (
            cache['X_train'].astype(np.float32),
            cache['y_train'],
            cache['X_test'].astype(np.float32),
            cache['y_test'],
            cache['source_ref_covs'].astype(np.float32),
            cache['target_ref_cov'].astype(np.float32),
            cache['source_subject_ids'].astype(np.int32),
        )


def build_ea_cache_for_subject(dir_path, dataset_type, n_sub, n_total=9, ea_mode='per_fold', ea_cache_dir=None):
    source_subjects, X_test, y_test = load_data_LOSO_subjects(dir_path, dataset_type, n_sub, n_total=n_total)
    X_train_ea, y_train, X_test_ea, source_ref_covs, target_ref_cov, source_subject_ids = apply_ea_subjectwise(
        source_subjects,
        X_test,
    )
    cache_path = get_ea_cache_path(dir_path, dataset_type, n_sub, ea_mode=ea_mode, ea_cache_dir=ea_cache_dir)
    save_ea_cache(
        cache_path,
        X_train_ea,
        y_train,
        X_test_ea,
        y_test,
        source_ref_covs,
        target_ref_cov,
        source_subject_ids,
    )
    return cache_path

def apply_ra_subjectwise(source_subjects, X_test, max_iter=50, tol=1e-6):
    """Apply RA per source subject, then merge aligned subjects for LOSO training."""
    train_data_list = []
    train_label_list = []
    source_ref_covs = []
    source_subject_ids = []

    for subject_id, subject_data, subject_label in source_subjects:
        subject_ref_cov = compute_mean_riemann_cov(subject_data, max_iter=max_iter, tol=tol)
        train_data_list.append(apply_ra(subject_data, subject_ref_cov))
        train_label_list.append(subject_label)
        source_ref_covs.append(subject_ref_cov)
        source_subject_ids.append(subject_id)

    target_ref_cov = compute_mean_riemann_cov(X_test, max_iter=max_iter, tol=tol)
    X_test_ra = apply_ra(X_test, target_ref_cov)

    X_train_ra = np.concatenate(train_data_list, axis=0).astype(np.float32)
    y_train = np.concatenate(train_label_list, axis=0)
    source_ref_covs = np.stack(source_ref_covs, axis=0).astype(np.float32)
    source_subject_ids = np.asarray(source_subject_ids, dtype=np.int32)
    return X_train_ra, y_train, X_test_ra, source_ref_covs, target_ref_cov, source_subject_ids


def apply_ra_subject_dependent(train_data, test_data, max_iter=50, tol=1e-6):
    """Apply RA independently to the train and test sessions for subject-dependent runs."""
    train_ref_cov = compute_mean_riemann_cov(train_data, max_iter=max_iter, tol=tol)
    test_ref_cov = compute_mean_riemann_cov(test_data, max_iter=max_iter, tol=tol)
    train_data_ra = apply_ra(train_data, train_ref_cov)
    test_data_ra = apply_ra(test_data, test_ref_cov)
    return train_data_ra, test_data_ra, train_ref_cov, test_ref_cov


def get_default_ra_cache_dir(dir_path, dataset_type, ra_mode='per_fold'):
    dataset_name = os.path.basename(os.path.normpath(dir_path))
    dataset_cache_name = f"{dataset_type}_{dataset_name}_{ra_mode}_{_RA_CACHE_VERSION}"
    return os.path.join(os.path.dirname(dir_path), _RA_CACHE_ROOT, dataset_cache_name)


def get_ra_cache_path(dir_path, dataset_type, n_sub, ra_mode='per_fold', ra_cache_dir=None):
    cache_dir = ra_cache_dir or get_default_ra_cache_dir(dir_path, dataset_type, ra_mode=ra_mode)
    return os.path.join(cache_dir, f"subject_{n_sub:02d}_ra.npz")


def save_ra_cache(cache_path, X_train, y_train, X_test, y_test, source_ref_covs, target_ref_cov, source_subject_ids):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_train=X_train.astype(np.float32),
        y_train=y_train,
        X_test=X_test.astype(np.float32),
        y_test=y_test,
        source_ref_covs=source_ref_covs.astype(np.float32),
        target_ref_cov=target_ref_cov.astype(np.float32),
        source_subject_ids=source_subject_ids.astype(np.int32),
    )


def load_ra_cache(cache_path):
    with np.load(cache_path) as cache:
        return (
            cache['X_train'].astype(np.float32),
            cache['y_train'],
            cache['X_test'].astype(np.float32),
            cache['y_test'],
            cache['source_ref_covs'].astype(np.float32),
            cache['target_ref_cov'].astype(np.float32),
            cache['source_subject_ids'].astype(np.int32),
        )


def build_ra_cache_for_subject(dir_path, dataset_type, n_sub, n_total=9, ra_mode='per_fold', ra_cache_dir=None, ra_max_iter=50, ra_tol=1e-6):
    source_subjects, X_test, y_test = load_data_LOSO_subjects(dir_path, dataset_type, n_sub, n_total=n_total)
    X_train_ra, y_train, X_test_ra, source_ref_covs, target_ref_cov, source_subject_ids = apply_ra_subjectwise(
        source_subjects,
        X_test,
        max_iter=ra_max_iter,
        tol=ra_tol,
    )
    cache_path = get_ra_cache_path(dir_path, dataset_type, n_sub, ra_mode=ra_mode, ra_cache_dir=ra_cache_dir)
    save_ra_cache(
        cache_path,
        X_train_ra,
        y_train,
        X_test_ra,
        y_test,
        source_ref_covs,
        target_ref_cov,
        source_subject_ids,
    )
    return cache_path


def load_data_evaluate(dir_path, dataset_type, n_sub, mode_evaluate="LOSO", n_total=9,
                       use_ea=False, ea_mode="per_fold", use_ea_cache=True, ea_cache_dir=None,
                       use_ra=False, ra_mode="per_fold", use_ra_cache=True, ra_cache_dir=None, ra_max_iter=50, ra_tol=1e-6,
                       use_bandpass_filter=False, bandpass_low_hz=4.0, bandpass_high_hz=40.0,
                       sampling_rate=None, bandpass_order=5, bandpass_filter_type='butter',
                       bandpass_filt_mode='filtfilt', bandpass_filt_allowance=2.0, return_info=False):
    """Dispatcher: choose data loading strategy by evaluation mode, with optional EA."""
    evaluate_mode = str(mode_evaluate)
    is_loso = evaluate_mode.upper().startswith(_LOSO_PREFIX)
    if use_ea and use_ra:
        raise ValueError('use_ea and use_ra are mutually exclusive.')

    info = {
        'loaded_from_ea_cache': False,
        'ea_cache_path': None,
        'loaded_from_ra_cache': False,
        'ra_cache_path': None,
        'alignment_method': 'none',
        'loaded_from_ra_cache': False,
        'ra_cache_path': None,
        'alignment_method': 'none',
        'source_shape_before_ea': None,
        'target_shape_before_ea': None,
        'source_shape_after_ea': None,
        'target_shape_after_ea': None,
        'bandpass_applied': False,
        'bandpass_range_hz': None,
        'bandpass_filter_type': None,
        'bandpass_filt_mode': None,
    }

    source_subjects = None
    if is_loso:
        source_subjects, test_data, test_label = load_data_LOSO_subjects(
            dir_path,
            dataset_type,
            n_sub,
            n_total=n_total,
        )
        train_data, train_label = concatenate_source_subjects(source_subjects)
    else:
        train_data, train_label, test_data, test_label = load_data_subject_dependent(
            dir_path,
            dataset_type,
            n_sub,
        )

    if use_bandpass_filter:
        sampling_rate = sampling_rate or _get_default_sampling_rate(dataset_type)
        train_data = apply_bandpass_filter_trials(
            train_data, bandpass_low_hz, bandpass_high_hz, sampling_rate, order=bandpass_order,
            filter_type=bandpass_filter_type, filt_mode=bandpass_filt_mode, filt_allowance=bandpass_filt_allowance,
        )
        test_data = apply_bandpass_filter_trials(
            test_data, bandpass_low_hz, bandpass_high_hz, sampling_rate, order=bandpass_order,
            filter_type=bandpass_filter_type, filt_mode=bandpass_filt_mode, filt_allowance=bandpass_filt_allowance,
        )
        info['bandpass_applied'] = True
        info['bandpass_range_hz'] = (float(bandpass_low_hz), float(bandpass_high_hz))
        info['bandpass_filter_type'] = str(bandpass_filter_type)
        info['bandpass_filt_mode'] = str(bandpass_filt_mode)

    info['source_shape_before_ea'] = tuple(train_data.shape)
    info['target_shape_before_ea'] = tuple(test_data.shape)

    if use_ea:
        info['alignment_method'] = 'ea'
        if ea_mode != "per_fold":
            raise ValueError(f"Unsupported ea_mode: {ea_mode}")

        if is_loso:
            cache_path = get_ea_cache_path(
                dir_path,
                dataset_type,
                n_sub,
                ea_mode=ea_mode,
                ea_cache_dir=ea_cache_dir,
            )
            info['ea_cache_path'] = cache_path

            if use_ea_cache and os.path.exists(cache_path):
                train_data, train_label, test_data, test_label, _, _, _ = load_ea_cache(cache_path)
                info['loaded_from_ea_cache'] = True
            else:
                train_data, train_label, test_data, _, _, _ = apply_ea_subjectwise(source_subjects, test_data)
        else:
            train_data, test_data, _, _ = apply_ea_subject_dependent(train_data, test_data)
    elif use_ra:
        info['alignment_method'] = 'ra'
        if ra_mode != "per_fold":
            raise ValueError(f"Unsupported ra_mode: {ra_mode}")

        if is_loso:
            cache_path = get_ra_cache_path(
                dir_path,
                dataset_type,
                n_sub,
                ra_mode=ra_mode,
                ra_cache_dir=ra_cache_dir,
            )
            info['ra_cache_path'] = cache_path

            if use_ra_cache and os.path.exists(cache_path):
                train_data, train_label, test_data, test_label, _, _, _ = load_ra_cache(cache_path)
                info['loaded_from_ra_cache'] = True
            else:
                train_data, train_label, test_data, _, _, _ = apply_ra_subjectwise(
                    source_subjects,
                    test_data,
                    max_iter=ra_max_iter,
                    tol=ra_tol,
                )
        else:
            train_data, test_data, _, _ = apply_ra_subject_dependent(
                train_data,
                test_data,
                max_iter=ra_max_iter,
                tol=ra_tol,
            )

    info['source_shape_after_ea'] = tuple(train_data.shape)
    info['target_shape_after_ea'] = tuple(test_data.shape)

    if return_info:
        return train_data, train_label, test_data, test_label, info
    return train_data, train_label, test_data, test_label



def _build_within_session_split(full_data, full_label, n_splits=5, fold_id=0, shuffle=True, random_state=42):
    labels_1d = np.asarray(full_label).reshape(-1)
    splitter = StratifiedKFold(n_splits=int(n_splits), shuffle=bool(shuffle), random_state=int(random_state) if shuffle else None)
    splits = list(splitter.split(full_data, labels_1d))
    if int(fold_id) < 0 or int(fold_id) >= len(splits):
        raise ValueError(f'within_session_fold_id={fold_id} is out of range for n_splits={n_splits}')
    train_idx, test_idx = splits[int(fold_id)]
    return full_data[train_idx], full_label[train_idx], full_data[test_idx], full_label[test_idx]


def _build_sleepedfx_subjectwise_split(dir_path, fold_id=0, n_splits=10, shuffle=True, random_state=42, val_subjects=7, cache_dir=None, subject_codes=None):
    codes = list(subject_codes) if subject_codes else list_sleepedfx_subject_codes(dir_path, cache_dir=cache_dir)
    if len(codes) != 78:
        raise ValueError(f'SleepEDFx expected 78 subject caches, found {len(codes)}')

    indices = np.arange(len(codes))
    splitter = KFold(n_splits=int(n_splits), shuffle=bool(shuffle), random_state=int(random_state) if shuffle else None)
    splits = list(splitter.split(indices))
    fold_id = int(fold_id)
    if fold_id < 0 or fold_id >= len(splits):
        raise ValueError(f'subjectwise_cv_fold_id={fold_id} is out of range for n_splits={n_splits}')

    train_pool_idx, test_idx = splits[fold_id]
    if int(val_subjects) <= 0 or int(val_subjects) >= len(train_pool_idx):
        raise ValueError(f'Invalid val_subjects={val_subjects} for train_pool size {len(train_pool_idx)}')

    rng = np.random.RandomState(int(random_state) + fold_id)
    shuffled_train_pool = np.asarray(train_pool_idx).copy()
    rng.shuffle(shuffled_train_pool)
    val_idx = shuffled_train_pool[:int(val_subjects)]
    train_idx = shuffled_train_pool[int(val_subjects):]

    def _load_many(selected_idx):
        data_list = []
        label_list = []
        selected_codes = []
        for idx in selected_idx:
            code = codes[int(idx)]
            x, y = load_sleepedfx_subject_trials(dir_path, code, cache_dir=cache_dir)
            data_list.append(x)
            label_list.append(y)
            selected_codes.append(code)
        return np.concatenate(data_list, axis=0).astype(np.float32), np.concatenate(label_list, axis=0), selected_codes

    train_data, train_label, train_codes = _load_many(train_idx)
    val_data, val_label, val_codes = _load_many(val_idx)
    test_data, test_label, test_codes = _load_many(test_idx)

    split_info = {
        'train_subject_codes': train_codes,
        'val_subject_codes': val_codes,
        'test_subject_codes': test_codes,
    }
    return train_data, train_label, val_data, val_label, test_data, test_label, split_info


def _normalize_with_source_stats(source_data, arrays_to_normalize):
    source_mean = np.mean(source_data)
    source_std = np.std(source_data)
    if source_std == 0:
        source_std = 1.0

    normalized = []
    for arr in arrays_to_normalize:
        normalized.append((arr - source_mean) / source_std)
    return normalized, source_mean, source_std


def _split_source_train_val(source_data, source_label, validate_ratio):
    n_total = source_data.shape[0]
    n_validate = int(validate_ratio * n_total)
    n_validate = min(max(1, n_validate), n_total - 1)
    split_idx = n_total - n_validate
    return (
        source_data[:split_idx],
        source_label[:split_idx],
        source_data[split_idx:],
        source_label[split_idx:],
    )


class BalancedDomainClassBatchSampler(torch.utils.data.Sampler):
    """Approximate per-batch balancing over (domain, class) groups with replacement."""

    def __init__(self, labels, domain_ids, batch_size, drop_last=False):
        self.labels = np.asarray(labels).reshape(-1)
        self.domain_ids = np.asarray(domain_ids).reshape(-1)
        if self.labels.shape[0] != self.domain_ids.shape[0]:
            raise ValueError(
                f'BalancedDomainClassBatchSampler expects aligned labels/domain_ids, got '
                f'{self.labels.shape[0]} and {self.domain_ids.shape[0]}'
            )
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.group_to_indices = {}
        for idx, (domain_id, label) in enumerate(zip(self.domain_ids.tolist(), self.labels.tolist())):
            key = (int(domain_id), int(label))
            self.group_to_indices.setdefault(key, []).append(int(idx))
        self.groups = [key for key, indices in self.group_to_indices.items() if len(indices) > 0]
        total = int(self.labels.shape[0])
        self.num_batches = total // self.batch_size if self.drop_last else max(1, math.ceil(total / float(self.batch_size)))

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        if not self.groups:
            return
        group_order = np.arange(len(self.groups))
        for _ in range(self.num_batches):
            np.random.shuffle(group_order)
            batch = []
            cursor = 0
            while len(batch) < self.batch_size:
                if cursor >= len(group_order):
                    np.random.shuffle(group_order)
                    cursor = 0
                group_key = self.groups[int(group_order[cursor])]
                cursor += 1
                indices = self.group_to_indices[group_key]
                batch.append(int(indices[np.random.randint(0, len(indices))]))
            if batch and (len(batch) == self.batch_size or not self.drop_last):
                yield batch


def build_fold_dataloaders(dir_path, dataset_type, n_sub, mode_evaluate="LOSO", n_total=9,
                           batch_size=72, validate_ratio=0.3, target_batch_size=None,
                           within_session_n_splits=5, within_session_fold_id=0, within_session_shuffle=True, within_session_random_state=42,
                           subjectwise_cv_n_splits=10, subjectwise_cv_shuffle=True, subjectwise_cv_random_state=42,
                           subjectwise_cv_val_subjects=7, subjectwise_cv_cache_dir=None, subjectwise_cv_subject_codes=None,
                           use_ea=False, ea_mode="per_fold", use_ea_cache=True, ea_cache_dir=None,
                           use_ra=False, ra_mode="per_fold", use_ra_cache=True, ra_cache_dir=None, ra_max_iter=50, ra_tol=1e-6,
                           use_bandpass_filter=False, bandpass_low_hz=4.0, bandpass_high_hz=40.0,
                           sampling_rate=None, bandpass_order=5, bandpass_filter_type='butter',
                           bandpass_filt_mode='filtfilt', bandpass_filt_allowance=2.0,
                           use_coral=False, coral_mode='target_unlabeled',
                           use_dann=False, dann_mode='source_source',
                           need_domain_ids=False, use_balanced_domain_class_sampler=False, return_info=False):
    """Build train/val/test loaders and optional target-unlabeled loader for one fold."""
    evaluate_mode = str(mode_evaluate)
    is_loso = evaluate_mode.upper().startswith(_LOSO_PREFIX)
    coral_mode = str(coral_mode)
    if use_ea and use_ra:
        raise ValueError('use_ea and use_ra are mutually exclusive.')
    if use_coral and use_dann:
        valid_combo = str(coral_mode) == 'target_unlabeled' and str(dann_mode) in {'target_unlabeled', 'source_target'}
        if not valid_combo:
            raise ValueError('Combined CORAL + DANN v1 only supports target_unlabeled/source_target DANN with target_unlabeled CORAL.')
    if use_coral and not is_loso:
        raise ValueError("Deep CORAL currently supports LOSO only.")
    if use_dann and not is_loso:
        raise ValueError("DANN currently supports LOSO only.")
    valid_dann_modes = {'source_source', 'source_source_pairwise', 'pairwise_source_source', 'target_unlabeled', 'source_target'}
    if use_dann and str(dann_mode) not in valid_dann_modes:
        raise ValueError(f"Unsupported dann_mode: {dann_mode}")
    if use_coral and use_ra:
        raise ValueError('RA + CORAL is not supported in v1.')

    info = {
        'loaded_from_ea_cache': False,
        'ea_cache_path': None,
        'loaded_from_ra_cache': False,
        'ra_cache_path': None,
        'alignment_method': 'none',
        'loaded_from_ra_cache': False,
        'ra_cache_path': None,
        'alignment_method': 'none',
        'source_shape_before_ea': None,
        'target_shape_before_ea': None,
        'source_shape_after_ea': None,
        'target_shape_after_ea': None,
        'target_unlabeled_shape': None,
        'bandpass_applied': False,
        'bandpass_range_hz': None,
        'bandpass_filter_type': None,
        'bandpass_filt_mode': None,
        'coral_mode': coral_mode,
        'dann_mode': str(dann_mode),
        'need_domain_ids': bool(need_domain_ids),
        'synthetic_domain_ids': False,
        'using_balanced_domain_class_sampler': False,
        'balanced_group_count': 0,
    }

    target_batch_size = target_batch_size or batch_size
    target_unlabeled_data = None
    source_domain_ids = None

    is_within_session = str(evaluate_mode).lower() == 'withinsession'
    is_subjectwise_cv = str(evaluate_mode).lower() == 'subjectwisecv'
    if is_within_session:
        if use_ea or use_ra or use_coral or use_dann:
            raise ValueError('WithinSession v1 currently supports classification-only legacy CORAL/DANN runs.')
        if dataset_type != 'PhysionetMI':
            raise ValueError(f'WithinSession v1 currently supports PhysionetMI only, got {dataset_type}.')
        full_data, full_label = load_physionetmi_subject_trials(dir_path, n_sub)
        data_cfg = {}
        try:
            import yaml as _yaml  # noop to avoid lint complaints in static patch context
        except Exception:
            pass
        source_data, source_label, test_data, test_label = _build_within_session_split(
            full_data,
            full_label,
            n_splits=int(within_session_n_splits),
            fold_id=int(within_session_fold_id),
            shuffle=bool(within_session_shuffle),
            random_state=int(within_session_random_state),
        )
        info['source_shape_before_ea'] = tuple(source_data.shape)
        info['target_shape_before_ea'] = tuple(test_data.shape)
        info['alignment_method'] = 'none'
        info['source_shape_after_ea'] = tuple(source_data.shape)
        info['target_shape_after_ea'] = tuple(test_data.shape)
    elif is_subjectwise_cv:
        if use_ea or use_ra or use_coral or use_dann:
            raise ValueError('SubjectWiseCV v1 currently supports classification-only legacy CORAL/DANN runs.')
        if dataset_type != 'SleepEDFx':
            raise ValueError(f'SubjectWiseCV v1 currently supports SleepEDFx only, got {dataset_type}.')
        source_data, source_label, val_data, val_label, test_data, test_label, split_info = _build_sleepedfx_subjectwise_split(
            dir_path,
            fold_id=int(n_sub) - 1,
            n_splits=int(subjectwise_cv_n_splits),
            shuffle=bool(subjectwise_cv_shuffle),
            random_state=int(subjectwise_cv_random_state),
            val_subjects=int(subjectwise_cv_val_subjects),
            cache_dir=subjectwise_cv_cache_dir,
            subject_codes=subjectwise_cv_subject_codes,
        )
        info['source_shape_before_ea'] = tuple(source_data.shape)
        info['target_shape_before_ea'] = tuple(test_data.shape)
        info['alignment_method'] = 'none'
        info['source_shape_after_ea'] = tuple(source_data.shape)
        info['target_shape_after_ea'] = tuple(test_data.shape)
        info['subjectwise_split'] = split_info
    elif use_coral or (use_dann and str(dann_mode) in {'target_unlabeled', 'source_target'}):
        source_subjects, _, _ = load_data_LOSO_subjects(dir_path, dataset_type, n_sub, n_total=n_total)
        if need_domain_ids or (use_coral and coral_mode == 'source_source'):
            source_data, source_label, source_domain_ids = concatenate_source_subjects_with_domains(source_subjects)
        else:
            source_data, source_label = concatenate_source_subjects(source_subjects)
        if use_coral:
            if coral_mode == 'target_unlabeled':
                target_unlabeled_data, target_unlabeled_label = load_data(dir_path, dataset_type, n_sub, mode='test')
                test_data = target_unlabeled_data.copy()
                test_label = target_unlabeled_label.copy()
            elif coral_mode == 'source_source':
                test_data, test_label = load_subject_merged(dir_path, dataset_type, n_sub)
            else:
                raise ValueError(f"Unsupported coral_mode: {coral_mode}")
        else:
            target_unlabeled_data, target_unlabeled_label = load_data(dir_path, dataset_type, n_sub, mode='test')
            test_data = target_unlabeled_data.copy()
            test_label = target_unlabeled_label.copy()

        if use_bandpass_filter:
            sampling_rate = sampling_rate or _get_default_sampling_rate(dataset_type)
            source_data = apply_bandpass_filter_trials(
                source_data, bandpass_low_hz, bandpass_high_hz, sampling_rate, order=bandpass_order,
                filter_type=bandpass_filter_type, filt_mode=bandpass_filt_mode, filt_allowance=bandpass_filt_allowance,
            )
            target_unlabeled_data = apply_bandpass_filter_trials(
                target_unlabeled_data, bandpass_low_hz, bandpass_high_hz, sampling_rate, order=bandpass_order,
                filter_type=bandpass_filter_type, filt_mode=bandpass_filt_mode, filt_allowance=bandpass_filt_allowance,
            )
            test_data = target_unlabeled_data.copy()
            info['bandpass_applied'] = True
            info['bandpass_range_hz'] = (float(bandpass_low_hz), float(bandpass_high_hz))
            info['bandpass_filter_type'] = str(bandpass_filter_type)
            info['bandpass_filt_mode'] = str(bandpass_filt_mode)

        info['source_shape_before_ea'] = tuple(source_data.shape)
        info['target_shape_before_ea'] = tuple(test_data.shape)

        if use_ea:
            info['alignment_method'] = 'ea'
            if ea_mode != "per_fold":
                raise ValueError(f"Unsupported ea_mode: {ea_mode}")
            source_data, source_label, target_unlabeled_data, _, _, _ = apply_ea_subjectwise(
                source_subjects,
                target_unlabeled_data,
            )
            test_data = target_unlabeled_data.copy()

        info['source_shape_after_ea'] = tuple(source_data.shape)
        info['target_shape_after_ea'] = tuple(test_data.shape)
        if target_unlabeled_data is not None:
            info['target_unlabeled_shape'] = tuple(target_unlabeled_data.shape)
    else:
        source_data, source_label, test_data, test_label, info = load_data_evaluate(
            dir_path,
            dataset_type,
            n_sub,
            mode_evaluate=mode_evaluate,
            n_total=n_total,
            use_ea=use_ea,
            ea_mode=ea_mode,
            use_ea_cache=use_ea_cache,
            ea_cache_dir=ea_cache_dir,
            use_ra=use_ra,
            ra_mode=ra_mode,
            use_ra_cache=use_ra_cache,
            ra_cache_dir=ra_cache_dir,
            ra_max_iter=ra_max_iter,
            ra_tol=ra_tol,
            use_bandpass_filter=use_bandpass_filter,
            bandpass_low_hz=bandpass_low_hz,
            bandpass_high_hz=bandpass_high_hz,
            sampling_rate=sampling_rate,
            bandpass_order=bandpass_order,
            bandpass_filter_type=bandpass_filter_type,
            bandpass_filt_mode=bandpass_filt_mode,
            bandpass_filt_allowance=bandpass_filt_allowance,
            return_info=True,
        )
        if (use_dann or need_domain_ids) and is_loso:
            source_subjects_dann, _, _ = load_data_LOSO_subjects(
                dir_path,
                dataset_type,
                n_sub,
                n_total=n_total,
            )
            _, _, source_domain_ids = concatenate_source_subjects_with_domains(source_subjects_dann)

    info.setdefault('need_domain_ids', bool(need_domain_ids))
    info.setdefault('synthetic_domain_ids', False)
    info.setdefault('using_balanced_domain_class_sampler', False)
    info.setdefault('balanced_group_count', 0)

    source_label = np.transpose(source_label)[0]
    test_label = np.transpose(test_label)[0]
    if is_subjectwise_cv:
        val_label = np.transpose(val_label)[0]
    if source_domain_ids is not None:
        source_domain_ids = source_domain_ids.astype(np.int64)
    elif need_domain_ids:
        source_domain_ids = np.zeros((source_label.shape[0],), dtype=np.int64)
        info['synthetic_domain_ids'] = True

    source_data = np.expand_dims(source_data, axis=1).astype(np.float32)
    test_data = np.expand_dims(test_data, axis=1).astype(np.float32)
    arrays = [source_data, test_data]

    if is_subjectwise_cv:
        val_data = np.expand_dims(val_data, axis=1).astype(np.float32)
        arrays = [source_data, val_data, test_data]

    if target_unlabeled_data is not None:
        target_unlabeled_data = np.expand_dims(target_unlabeled_data, axis=1).astype(np.float32)
        arrays.append(target_unlabeled_data)

    normalized_arrays, source_mean, source_std = _normalize_with_source_stats(source_data, arrays)
    source_data = normalized_arrays[0].astype(np.float32)
    if is_subjectwise_cv:
        val_data = normalized_arrays[1].astype(np.float32)
        test_data = normalized_arrays[2].astype(np.float32)
        target_norm_offset = 3
    else:
        test_data = normalized_arrays[1].astype(np.float32)
        target_norm_offset = 2
    if target_unlabeled_data is not None:
        target_unlabeled_data = normalized_arrays[target_norm_offset].astype(np.float32)

    shuffle_num = np.random.permutation(len(source_data))
    source_data = source_data[shuffle_num, :, :, :]
    source_label = source_label[shuffle_num]
    if source_domain_ids is not None:
        source_domain_ids = source_domain_ids[shuffle_num]

    train_domain_ids = None
    full_trainval_data = None
    full_trainval_label = None
    full_trainval_domain_ids = None
    if is_subjectwise_cv:
        train_data, train_label = source_data, source_label
        if source_domain_ids is not None:
            train_domain_ids = source_domain_ids
        full_trainval_data = np.concatenate((train_data, val_data), axis=0).astype(np.float32)
        full_trainval_label = np.concatenate((train_label, val_label), axis=0).astype(np.int64)
        if need_domain_ids:
            if source_domain_ids is not None:
                val_domain_ids = np.zeros((val_label.shape[0],), dtype=np.int64)
                full_trainval_domain_ids = np.concatenate((source_domain_ids, val_domain_ids), axis=0)
            else:
                full_trainval_domain_ids = np.zeros((full_trainval_label.shape[0],), dtype=np.int64)
    else:
        train_data, train_label, val_data, val_label = _split_source_train_val(
            source_data,
            source_label,
            validate_ratio,
        )
        if source_domain_ids is not None:
            train_domain_ids = source_domain_ids[:len(train_data)]
            full_trainval_domain_ids = source_domain_ids.astype(np.int64)
        elif need_domain_ids:
            full_trainval_domain_ids = np.zeros((source_label.shape[0],), dtype=np.int64)
        full_trainval_data = source_data.astype(np.float32)
        full_trainval_label = source_label.astype(np.int64)

    if train_domain_ids is not None:
        train_dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(train_data),
            torch.from_numpy(train_label - 1),
            torch.from_numpy(train_domain_ids),
        )
    else:
        train_dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(train_data),
            torch.from_numpy(train_label - 1),
        )

    train_batch_sampler = None
    if use_balanced_domain_class_sampler and train_domain_ids is not None:
        group_keys = {(int(domain_id), int(label)) for domain_id, label in zip(train_domain_ids.tolist(), (train_label - 1).tolist())}
        info['balanced_group_count'] = len(group_keys)
        if len(group_keys) >= 2:
            train_batch_sampler = BalancedDomainClassBatchSampler(
                train_label - 1,
                train_domain_ids,
                batch_size=batch_size,
                drop_last=False,
            )
            info['using_balanced_domain_class_sampler'] = True

    if train_batch_sampler is not None:
        train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset,
            batch_sampler=train_batch_sampler,
        )
    else:
        train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )
    val_loader = torch.utils.data.DataLoader(
        dataset=torch.utils.data.TensorDataset(
            torch.from_numpy(val_data),
            torch.from_numpy(val_label - 1),
        ),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=torch.utils.data.TensorDataset(
            torch.from_numpy(test_data),
            torch.from_numpy(test_label - 1),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    target_unlabeled_loader = None
    if target_unlabeled_data is not None:
        target_unlabeled_loader = torch.utils.data.DataLoader(
            dataset=torch.utils.data.TensorDataset(torch.from_numpy(target_unlabeled_data)),
            batch_size=target_batch_size,
            shuffle=True,
            drop_last=True,
        )

    bundle = {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'target_unlabeled_loader': target_unlabeled_loader,
        'aug_train_data': source_data.astype(np.float32),
        'aug_train_label': source_label.astype(np.int64),
        'test_label_tensor': torch.from_numpy(test_label - 1),
        'info': info,
        'source_mean': source_mean,
        'source_std': source_std,
        'train_domain_ids': torch.from_numpy(train_domain_ids) if train_domain_ids is not None else None,
        'full_trainval_data': full_trainval_data.astype(np.float32),
        'full_trainval_label': full_trainval_label.astype(np.int64),
        'full_trainval_domain_ids': (
            torch.from_numpy(full_trainval_domain_ids.astype(np.int64))
            if full_trainval_domain_ids is not None
            else None
        ),
    }
    if return_info:
        return bundle
    return bundle
