"""
train.py - single-subject baseline training entry point.

Main branch policy:
- baseline CE training only
- experimental losses / domain methods live on codex/archive-experimental-stack
"""
import argparse
import datetime
import os
import random

import numpy as np
import pandas as pd
import torch
import yaml
from torch.backends import cudnn

from trainer import ExP
from utils import cal_metrics


def ensure_result_structure(out_dir):
    paths = {
        'root': out_dir,
        'logs': os.path.join(out_dir, 'logs'),
        'models': os.path.join(out_dir, 'models'),
        'predictions': os.path.join(out_dir, 'predictions'),
        'curves': os.path.join(out_dir, 'curves'),
        'metrics': os.path.join(out_dir, 'metrics'),
        'summary': os.path.join(out_dir, 'summary'),
        'meta': os.path.join(out_dir, 'meta'),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    return paths


def validate_mainline_config(cfg):
    method_name = str(cfg.get('method', 'baseline')).strip().lower()
    if method_name not in {'', 'baseline', 'none'}:
        raise ValueError(
            f"Main branch only supports baseline training, got method={method_name!r}. "
            "Use branch codex/archive-experimental-stack for experimental losses."
        )
    if bool(cfg.get('use_coral', False)) or bool(cfg.get('use_dann', False)):
        raise ValueError(
            'Main branch does not support legacy CORAL/DANN. '
            'Use branch codex/archive-experimental-stack for those methods.'
        )
    if bool(cfg.get('two_stage_refit', {}).get('enabled', False)):
        raise ValueError(
            'Main branch does not support two-stage refit. '
            'Use branch codex/archive-experimental-stack for that training policy.'
        )


def main():
    parser = argparse.ArgumentParser(description='CTNet Pipeline single-subject baseline training.')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--subject', type=int, required=True, help='Subject index (0-indexed, 0..8)')
    parser.add_argument('--gpu', type=str, default='0', help='GPU index to use')
    parser.add_argument('--model', type=str, default='', help='Override model_name in config')
    parser.add_argument('--out_dir', type=str, default='', help='Output directory (auto-generated if empty)')
    parser.add_argument('--epochs_override', type=int, default=0, help='Deprecated; config training.epochs has priority and this flag is ignored')
    args = parser.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    cudnn.benchmark = False
    cudnn.deterministic = True

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    if args.model:
        cfg['model_name'] = args.model
    if args.epochs_override > 0:
        print(
            f"epochs_override={args.epochs_override} was provided but is ignored; "
            f"using config training.epochs={cfg['training']['epochs']}"
        )

    validate_mainline_config(cfg)

    dataset_type = cfg['data']['dataset_type']
    data_dir = cfg['data']['dir']

    if args.out_dir:
        out_dir = args.out_dir
    else:
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        model_name = cfg.get('model_name', 'UnknownModel')
        evaluate_mode = cfg['data'].get('evaluate_mode', 'UnknownMode')
        out_dir = os.path.join('results', dataset_type, model_name, evaluate_mode, timestamp)

    artifact_dirs = ensure_result_structure(out_dir)
    config_snapshot_path = os.path.join(artifact_dirs['meta'], 'config_used.yaml')
    if not os.path.exists(config_snapshot_path):
        with open(config_snapshot_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    i = args.subject
    nsub = i + 1

    training_cfg = cfg.get('training', {})
    seed_mode = str(training_cfg.get('random_seed_mode', 'fixed')).strip().lower()
    subject_seeds = training_cfg.get('subject_seeds', None)

    if seed_mode == 'random':
        sysrand = random.SystemRandom()
        base_seed = None
        seed_offset = None
        seed_jitter_enabled = False
        seed_jitter_range = 0
        seed_n = sysrand.randint(0, 2**31 - 1)
    else:
        if isinstance(subject_seeds, (list, tuple)) and len(subject_seeds) > i:
            base_seed = int(subject_seeds[i])
        else:
            base_seed = int(training_cfg.get('random_seed', 966))

        seed_jitter_enabled = bool(training_cfg.get('seed_jitter_enabled', False))
        seed_jitter_range = int(training_cfg.get('seed_jitter_range', 0))
        seed_offset = 0
        if seed_jitter_enabled and seed_jitter_range > 0:
            sysrand = random.SystemRandom()
            seed_offset = sysrand.randint(-seed_jitter_range, seed_jitter_range)

        seed_n = max(0, base_seed + seed_offset)

    if seed_mode == 'random':
        print(f'seed is {seed_n} (mode=random)')
    else:
        print(
            f'seed is {seed_n} (mode=fixed, base={base_seed}, offset={seed_offset}, '
            f'jitter_enabled={seed_jitter_enabled}, jitter_range={seed_jitter_range})'
        )

    random.seed(seed_n)
    np.random.seed(seed_n)
    torch.manual_seed(seed_n)
    torch.cuda.manual_seed(seed_n)
    torch.cuda.manual_seed_all(seed_n)

    preprocessing_cfg = cfg.get('preprocessing', {})
    print(f'Subject {nsub}')
    print(
        'Config summary | '
        f"model: {cfg.get('model_name', 'CTNetTSA2AxisAsym')} | "
        f"evaluate_mode: {cfg['data'].get('evaluate_mode', 'unknown')} | "
        f"epochs: {cfg['training']['epochs']} | batch_size: {cfg['training']['batch_size']} | "
        f"lr: {cfg['training']['learning_rate']} | n_aug: {cfg['training'].get('n_aug', 0)} | "
        f"n_seg: {cfg['training'].get('n_seg', 1)} | "
        f"use_ea: {preprocessing_cfg.get('use_ea', False)} | use_ra: {preprocessing_cfg.get('use_ra', False)} | "
        f"bandpass: {preprocessing_cfg.get('use_bandpass_filter', False)} | "
        f"use_unet_frontend: {bool(cfg.get('use_unet_frontend', False))}"
    )

    exp = ExP(nsub, data_dir, out_dir, cfg)
    start_time = datetime.datetime.now()
    test_acc, y_true, y_pred, df_process, best_epoch, train_meta = exp.train()
    end_time = datetime.datetime.now()

    true_cpu = y_true.cpu().numpy().astype(int)
    pred_cpu = y_pred.cpu().numpy().astype(int)

    df_pred_true = pd.DataFrame({'pred': pred_cpu, 'true': true_cpu})
    df_pred_true.to_csv(os.path.join(artifact_dirs['predictions'], f'pred_true_subject_{i}.csv'), index=False)
    df_process.to_csv(os.path.join(artifact_dirs['curves'], f'process_train_subject_{i}.csv'), index=False)

    accuracy, precision, recall, f1, kappa = cal_metrics(true_cpu, pred_cpu)
    subject_result = {
        'subject_id': nsub,
        'accuracy': accuracy * 100,
        'precision': precision * 100,
        'recall': recall * 100,
        'f1': f1 * 100,
        'kappa': kappa * 100,
        'best_epoch': best_epoch,
        'best_epoch_stage1': train_meta.get('best_epoch_stage1', best_epoch),
        'final_model_stage': train_meta.get('final_model_stage', 'stage1_best'),
        'two_stage_refit_enabled': False,
        'refit_epochs': 0,
        'refit_lr': 0.0,
        'gpu': args.gpu,
        'config': args.config,
        'out_dir': out_dir,
        'started_at': start_time.strftime('%Y-%m-%d %H:%M:%S'),
        'finished_at': end_time.strftime('%Y-%m-%d %H:%M:%S'),
        'duration_seconds': (end_time - start_time).total_seconds(),
        'seed': seed_n,
    }
    pd.DataFrame([subject_result]).to_csv(
        os.path.join(artifact_dirs['metrics'], f'result_metric_subject_{i}.csv'),
        index=False,
    )

    print('-' * 60)
    print(
        f"Subject {nsub} done | acc: {subject_result['accuracy']:.2f}% | "
        f"kappa: {subject_result['kappa']:.2f}% | best_epoch: {best_epoch}"
    )
    print(f"Artifacts saved to: {out_dir}")


if __name__ == '__main__':
    main()
