"""
train.py — Single-subject training entry point.

Usage:
    python train.py --config configs/dataset_A.yaml --subject 0 --gpu 0
    python train.py --config configs/dataset_A.yaml --subject 0 --gpu 0 --out_dir results/A/20260329_120000
    python train.py --config configs/dataset_A.yaml --subject 0 --gpu 0 --epochs_override 5
"""
import os
import argparse
import yaml
import numpy as np
import random
import datetime
import torch
import pandas as pd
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


def main():
    parser = argparse.ArgumentParser(description="CTNet Pipeline single-subject training.")
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--subject', type=int, required=True, help='Subject index (0-indexed, 0..8)')
    parser.add_argument('--gpu', type=str, default='0', help='GPU index to use')
    parser.add_argument('--model', type=str, default='', help='Override model_name in config (e.g. CTNet, MSCFormer, TCANet)')
    parser.add_argument('--out_dir', type=str, default='', help='Output directory (auto-generated if empty)')
    parser.add_argument('--epochs_override', type=int, default=0, help='Deprecated; config training.epochs now has priority and this flag is ignored')
    args = parser.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    cudnn.benchmark = False
    cudnn.deterministic = True

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    if args.model:
        cfg['model_name'] = args.model
    if args.epochs_override > 0:
        print(
            f"epochs_override={args.epochs_override} was provided but is ignored; "
            f"using config training.epochs={cfg['training']['epochs']}"
        )

    dataset_type = cfg['data']['dataset_type']
    data_dir = cfg['data']['dir']

    preprocessing_cfg = cfg.get('preprocessing', {})
    use_ea = preprocessing_cfg.get('use_ea', cfg.get('use_ea', False))
    use_ra = preprocessing_cfg.get('use_ra', cfg.get('use_ra', False))
    ra_mode = preprocessing_cfg.get('ra_mode', cfg.get('ra_mode', 'per_fold'))
    use_ra_cache = preprocessing_cfg.get('use_ra_cache', True)
    ra_cache_dir = preprocessing_cfg.get('ra_cache_dir', '') or None
    ra_max_iter = int(preprocessing_cfg.get('ra_max_iter', 50))
    ra_tol = float(preprocessing_cfg.get('ra_tol', 1e-6))
    use_bandpass_filter = bool(preprocessing_cfg.get('use_bandpass_filter', False))
    bandpass_low_hz = float(preprocessing_cfg.get('bandpass_low_hz', 4.0))
    bandpass_high_hz = float(preprocessing_cfg.get('bandpass_high_hz', 40.0))
    bandpass_filter_type = str(preprocessing_cfg.get('bandpass_filter_type', 'butter'))
    bandpass_filt_mode = str(preprocessing_cfg.get('bandpass_filt_mode', 'filtfilt'))
    use_coral = bool(cfg.get('use_coral', False))
    coral_mode = str(cfg.get('coral_mode', 'target_unlabeled'))
    coral_num_domains = int(cfg.get('coral_num_domains', 0) or 0)
    coral_lambda = float(cfg.get('coral_lambda', 0.05))
    coral_warmup_epochs = int(cfg.get('coral_warmup_epochs', 0))
    use_dann = bool(cfg.get('use_dann', False))
    dann_mode = str(cfg.get('dann_mode', 'source_source'))
    dann_num_domains = int(cfg.get('dann_num_domains', 0) or 0)
    dann_lambda = float(cfg.get('dann_lambda', 0.05))
    dann_warmup_epochs = int(cfg.get('dann_warmup_epochs', 0))
    method_name = str(cfg.get('method', 'baseline')).strip().lower()
    use_proto_coral_dg = method_name == 'proto_coral_dg'
    proto_cfg = cfg.get('proto_coral_dg', {})
    two_stage_cfg = cfg.get('two_stage_refit', {})
    two_stage_refit_enabled = bool(two_stage_cfg.get('enabled', False))
    refit_epochs = int(two_stage_cfg.get('refit_epochs', 50))
    refit_lr = float(two_stage_cfg.get('refit_lr', 3e-4))

    use_unet_frontend = bool(cfg.get('use_unet_frontend', False))
    unet_checkpoint = cfg.get('unet_checkpoint', None)
    freeze_unet = bool(cfg.get('freeze_unet', True))
    unet_pretrain_first = bool(cfg.get('unet_pretrain_first', True))

    if use_ea and use_ra:
        raise ValueError('use_ea and use_ra are mutually exclusive.')

    if use_coral and use_dann:
        valid_combo = coral_mode == 'target_unlabeled' and dann_mode in ('target_unlabeled', 'source_target')
        if not valid_combo:
            raise ValueError('Combined CORAL + DANN v1 only supports target_unlabeled/source_target DANN with target_unlabeled CORAL.')

    if use_coral and not str(cfg['data'].get('evaluate_mode', '')).upper().startswith('LOSO'):
        raise ValueError('Deep CORAL currently requires LOSO evaluation mode.')
    if use_dann and not str(cfg['data'].get('evaluate_mode', '')).upper().startswith('LOSO'):
        raise ValueError('DANN currently requires LOSO evaluation mode.')
    if use_proto_coral_dg and (use_coral or use_dann):
        raise ValueError('ProtoCORAL-DG should use the proto_coral_dg config block instead of legacy use_coral/use_dann flags.')
    if use_unet_frontend and freeze_unet and not unet_checkpoint:
        raise ValueError('freeze_unet=True requires a valid unet_checkpoint.')
    if use_unet_frontend and unet_pretrain_first and not unet_checkpoint:
        raise ValueError('unet_pretrain_first=True requires a pretrained unet_checkpoint.')
    if use_unet_frontend and unet_checkpoint and not os.path.exists(unet_checkpoint):
        raise FileNotFoundError(f'U-Net checkpoint not found: {unet_checkpoint}')

    if args.out_dir:
        out_dir = args.out_dir
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = cfg.get('model_name', 'UnknownModel')
        evaluate_mode = cfg['data'].get('evaluate_mode', 'UnknownMode')
        out_dir = os.path.join("results", dataset_type, model_name, evaluate_mode, timestamp)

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
        print(f'seed is {seed_n} (mode=fixed, base={base_seed}, offset={seed_offset}, jitter_enabled={seed_jitter_enabled}, jitter_range={seed_jitter_range})')
    random.seed(seed_n)
    np.random.seed(seed_n)
    torch.manual_seed(seed_n)
    torch.cuda.manual_seed(seed_n)
    torch.cuda.manual_seed_all(seed_n)

    print(f'Subject {nsub}')
    print(
        f"Config summary | use_ea: {use_ea} | use_ra: {use_ra} | ra_mode: {ra_mode} | use_ra_cache: {use_ra_cache} | "
        f"bandpass: [{bandpass_low_hz}, {bandpass_high_hz}] Hz | "
        f"ra_max_iter: {ra_max_iter} | ra_tol: {ra_tol} | filter_type: {bandpass_filter_type} | filt_mode: {bandpass_filt_mode} | use_coral: {use_coral} | "
        f"coral_mode: {coral_mode} | coral_num_domains: {coral_num_domains} | "
        f"coral_lambda: {coral_lambda} | coral_warmup_epochs: {coral_warmup_epochs} | use_dann: {use_dann} | "
        f"dann_mode: {dann_mode} | dann_num_domains: {dann_num_domains} | "
        f"dann_lambda: {dann_lambda} | dann_warmup_epochs: {dann_warmup_epochs} | "
        f"method: {method_name} | use_proto_coral_dg: {use_proto_coral_dg} | "
        f"proto_warmup_epochs: {proto_cfg.get('warmup_epochs', 10)} | "
        f"proto_lambda_coral: {proto_cfg.get('lambda_coral', 1e-2)} | "
        f"proto_lambda_cpt: {proto_cfg.get('lambda_cpt', 1.0)} | "
        f"proto_lambda_sep: {proto_cfg.get('lambda_sep', 0.1)} | "
        f"proto_lambda_ef: {proto_cfg.get('lambda_ef', 1e-4)} | "
        f"two_stage_refit_enabled: {two_stage_refit_enabled} | refit_epochs: {refit_epochs} | refit_lr: {refit_lr} | "
        f"use_unet_frontend: {use_unet_frontend} | freeze_unet: {freeze_unet} | "
        f"unet_pretrain_first: {unet_pretrain_first} | unet_checkpoint: {unet_checkpoint}"
    )

    exp = ExP(nsub, data_dir, out_dir, cfg)

    start_time = datetime.datetime.now()
    test_acc, Y_true, Y_pred, df_process, best_epoch, train_meta = exp.train()
    end_time = datetime.datetime.now()

    true_cpu = Y_true.cpu().numpy().astype(int)
    pred_cpu = Y_pred.cpu().numpy().astype(int)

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
        'use_ea': use_ea,
        'use_ra': use_ra,
        'use_coral': use_coral,
        'coral_mode': coral_mode,
        'coral_num_domains': coral_num_domains,
        'coral_lambda': coral_lambda,
        'use_dann': use_dann,
        'dann_mode': dann_mode,
        'dann_num_domains': dann_num_domains,
        'dann_lambda': dann_lambda,
        'use_unet_frontend': use_unet_frontend,
        'freeze_unet': freeze_unet,
        'unet_checkpoint': unet_checkpoint,
        'fold_id': nsub,
        'best_epoch_stage1': train_meta.get('best_epoch_stage1', best_epoch),
        'final_model_stage': train_meta.get('final_model_stage', 'stage1_best'),
        'two_stage_refit_enabled': train_meta.get('two_stage_refit_enabled', False),
        'refit_epochs': train_meta.get('refit_epochs', 0),
        'refit_lr': train_meta.get('refit_lr', refit_lr),
    }
    df_result = pd.DataFrame([subject_result])
    df_result.to_csv(os.path.join(artifact_dirs['metrics'], f'result_metric_subject_{i}.csv'), index=False)

    with open(os.path.join(artifact_dirs['meta'], f'subject_{i}_runtime.txt'), 'w', encoding='utf-8') as f:
        f.write(f'start_time: {start_time.isoformat()}\n')
        f.write(f'end_time: {end_time.isoformat()}\n')
        f.write(f'duration: {end_time - start_time}\n')
        f.write(f'seed: {seed_n}\n')

    print(f' THE BEST ACCURACY IS {test_acc}\tkappa is {kappa}')
    print(f'subject {nsub} duration: {end_time - start_time}')


if __name__ == '__main__':
    main()
