import argparse
import sys
import time
from pathlib import Path

import numpy as np

from data.high_gamma import build_subject_cache, load_subject_split


def _parse_subjects(subjects_arg, n_subjects=14):
    if not subjects_arg or subjects_arg.lower() == 'all':
        return list(range(1, n_subjects + 1))
    values = []
    for part in subjects_arg.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            start_s, end_s = part.split('-', 1)
            start_i = int(start_s)
            end_i = int(end_s)
            step = 1 if end_i >= start_i else -1
            values.extend(list(range(start_i, end_i + step, step)))
        else:
            values.append(int(part))
    if not values:
        raise ValueError('No valid subjects parsed from --subjects')
    return values


def main():
    parser = argparse.ArgumentParser(description='Download and cache HGD EDF files into NPZ splits.')
    parser.add_argument('--raw_root', default='/home/quanyj/LIUDEMEI/data/raw/high-gamma-dataset')
    parser.add_argument('--subjects', default='all', help='Comma-separated subject ids or ranges, e.g. 1,2,5-8')
    parser.add_argument('--moabb_root', default='/home/quanyj/LIUDEMEI/data/moabb_data')
    parser.add_argument('--n_subjects', type=int, default=14)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    subjects = _parse_subjects(args.subjects, n_subjects=args.n_subjects)

    print(f'HGD prepare start | raw_root={raw_root} | subjects={subjects} | moabb_root={args.moabb_root}', flush=True)
    all_ok = True
    for subject in subjects:
        t0 = time.time()
        print(f'=== Subject {subject:02d} ===', flush=True)
        try:
            train_cache, test_cache = build_subject_cache(str(raw_root), subject, moabb_root=args.moabb_root)
            Xtr, ytr = load_subject_split(str(raw_root), subject, mode='train', moabb_root=args.moabb_root)
            Xte, yte = load_subject_split(str(raw_root), subject, mode='test', moabb_root=args.moabb_root)
            elapsed = time.time() - t0
            print(
                f'Subject {subject:02d} done | train={Xtr.shape} test={Xte.shape} '
                f'labels_train={sorted(np.unique(ytr.reshape(-1)).tolist())} '
                f'labels_test={sorted(np.unique(yte.reshape(-1)).tolist())} '
                f'elapsed_sec={elapsed:.1f}',
                flush=True,
            )
            print(f'  train_cache={train_cache}', flush=True)
            print(f'  test_cache={test_cache}', flush=True)
        except Exception as exc:
            all_ok = False
            print(f'Subject {subject:02d} FAILED: {exc}', file=sys.stderr, flush=True)
            import traceback
            traceback.print_exc()
    if not all_ok:
        raise SystemExit(1)
    print('HGD prepare finished successfully.', flush=True)


if __name__ == '__main__':
    main()
