"""Precompute per-fold EA cache files for LOSO training."""
import argparse
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data.loader import build_ea_cache_for_subject, get_default_ea_cache_dir


def main():
    parser = argparse.ArgumentParser(description="Precompute EA cache for LOSO folds.")
    parser.add_argument('--dataset_type', type=str, required=True, choices=['A', 'B'])
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--n_subject', type=int, default=9)
    parser.add_argument('--cache_dir', type=str, default='')
    parser.add_argument('--ea_mode', type=str, default='per_fold')
    args = parser.parse_args()

    cache_dir = args.cache_dir or get_default_ea_cache_dir(
        args.data_dir,
        args.dataset_type,
        ea_mode=args.ea_mode,
    )
    os.makedirs(cache_dir, exist_ok=True)

    print(f"dataset_type: {args.dataset_type}")
    print(f"data_dir: {args.data_dir}")
    print(f"ea_mode: {args.ea_mode}")
    print(f"cache_dir: {cache_dir}")

    for n_sub in range(1, args.n_subject + 1):
        cache_path = build_ea_cache_for_subject(
            args.data_dir,
            args.dataset_type,
            n_sub,
            n_total=args.n_subject,
            ea_mode=args.ea_mode,
            ea_cache_dir=cache_dir,
        )
        print(f"saved fold {n_sub}: {cache_path}")

    print("EA cache preprocessing finished.")


if __name__ == '__main__':
    main()
