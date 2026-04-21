import argparse
import datetime
import os
import random

import numpy as np
import pandas as pd
import torch
import yaml
from torch.backends import cudnn

from data.loader import build_fold_dataloaders
from models.ctnet import number_class_channel
from models.eeg_unet import EEGUNet
from preprocessing.eeg_corruptions import corrupt_eeg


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


def resolve_subject_seed(cfg, subject_idx):
    training_cfg = cfg.get('training', {})
    subject_seeds = training_cfg.get('subject_seeds', None)
    if isinstance(subject_seeds, (list, tuple)) and len(subject_seeds) > subject_idx:
        return int(subject_seeds[subject_idx])
    return int(training_cfg.get('random_seed', 966))


def main():
    parser = argparse.ArgumentParser(description='Self-supervised EEG U-Net pretraining.')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--subject', type=int, required=True)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--out_dir', type=str, default='')
    parser.add_argument('--epochs_override', type=int, default=0)
    args = parser.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    cudnn.benchmark = False
    cudnn.deterministic = True

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    if args.epochs_override > 0:
        cfg['unet_pretrain_epochs'] = int(args.epochs_override)

    subject_idx = args.subject
    nsub = subject_idx + 1
    seed_n = resolve_subject_seed(cfg, subject_idx)
    print(f'seed is {seed_n}')
    random.seed(seed_n)
    np.random.seed(seed_n)
    torch.manual_seed(seed_n)
    torch.cuda.manual_seed(seed_n)
    torch.cuda.manual_seed_all(seed_n)

    if args.out_dir:
        out_dir = args.out_dir
    else:
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        dataset_type = cfg['data']['dataset_type']
        evaluate_mode = cfg['data'].get('evaluate_mode', 'UnknownMode')
        out_dir = os.path.join('results', dataset_type, 'EEGUNetPretrain', evaluate_mode, timestamp)

    artifact_dirs = ensure_result_structure(out_dir)
    with open(os.path.join(artifact_dirs['meta'], 'config_used.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    include_target_unlabeled = bool(cfg.get('unet_pretrain_use_target_unlabeled', False))
    evaluate_mode = str(cfg['data'].get('evaluate_mode', 'LOSO'))
    request_target_loader = include_target_unlabeled and evaluate_mode.upper().startswith('LOSO')

    bundle = build_fold_dataloaders(
        cfg['data']['dir'],
        cfg['data']['dataset_type'],
        nsub,
        mode_evaluate=evaluate_mode,
        n_total=cfg['data'].get('n_subject', 9),
        batch_size=int(cfg.get('unet_batch_size', 64)),
        validate_ratio=cfg['training']['validate_ratio'],
        target_batch_size=int(cfg.get('unet_batch_size', 64)),
        use_ea=False,
        use_ra=False,
        use_bandpass_filter=bool(cfg.get('preprocessing', {}).get('use_bandpass_filter', False)),
        bandpass_low_hz=float(cfg.get('preprocessing', {}).get('bandpass_low_hz', 4.0)),
        bandpass_high_hz=float(cfg.get('preprocessing', {}).get('bandpass_high_hz', 40.0)),
        sampling_rate=cfg.get('preprocessing', {}).get('sampling_rate', None),
        bandpass_order=int(cfg.get('preprocessing', {}).get('bandpass_order', 5)),
        bandpass_filter_type=str(cfg.get('preprocessing', {}).get('bandpass_filter_type', 'butter')),
        bandpass_filt_mode=str(cfg.get('preprocessing', {}).get('bandpass_filt_mode', 'filtfilt')),
        bandpass_filt_allowance=float(cfg.get('preprocessing', {}).get('bandpass_filt_allowance', 2.0)),
        use_coral=request_target_loader,
        coral_mode='target_unlabeled',
        return_info=True,
    )

    train_x = bundle['train_loader'].dataset.tensors[0]
    val_x = bundle['val_loader'].dataset.tensors[0]
    if include_target_unlabeled:
        if bundle['target_unlabeled_loader'] is not None:
            target_x = bundle['target_unlabeled_loader'].dataset.tensors[0]
        else:
            target_x = bundle['test_loader'].dataset.tensors[0]
        train_x = torch.cat([train_x, target_x], dim=0)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x),
        batch_size=int(cfg.get('unet_batch_size', 64)),
        shuffle=True,
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(val_x),
        batch_size=int(cfg.get('unet_batch_size', 64)),
        shuffle=False,
    )

    n_channels = number_class_channel(cfg['data']['dataset_type'])[1]
    model = EEGUNet(in_channels=n_channels).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get('unet_lr', 1e-3)))
    criterion = torch.nn.MSELoss()

    best_val_mse = float('inf')
    best_path = os.path.join(artifact_dirs['models'], 'best_unet.pth')
    root_best_path = os.path.join(artifact_dirs['root'], 'best_unet.pth')
    loss_rows = []

    for epoch in range(int(cfg.get('unet_pretrain_epochs', 30))):
        model.train()
        train_loss_sum = 0.0
        train_steps = 0
        for (clean_batch,) in train_loader:
            clean = clean_batch.cuda().squeeze(1)
            noisy = corrupt_eeg(clean, cfg)
            clean_hat = model(noisy)
            loss = criterion(clean_hat, clean)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_steps += 1

        model.eval()
        val_loss_sum = 0.0
        val_steps = 0
        with torch.no_grad():
            for (clean_batch,) in val_loader:
                clean = clean_batch.cuda().squeeze(1)
                noisy = corrupt_eeg(clean, cfg)
                clean_hat = model(noisy)
                loss = criterion(clean_hat, clean)
                val_loss_sum += float(loss.item())
                val_steps += 1

        train_mse = train_loss_sum / max(train_steps, 1)
        val_mse = val_loss_sum / max(val_steps, 1)
        loss_rows.append({'epoch': epoch, 'train_mse': train_mse, 'val_mse': val_mse})
        print(f'{nsub}_{epoch} train_mse: {train_mse:.6f} val_mse: {val_mse:.6f}')

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            payload = {
                'state_dict': model.state_dict(),
                'dataset_type': cfg['data']['dataset_type'],
                'n_channels': n_channels,
                'best_val_mse': best_val_mse,
                'subject': nsub,
            }
            torch.save(payload, best_path)
            torch.save(payload, root_best_path)

    pd.DataFrame(loss_rows).to_csv(os.path.join(artifact_dirs['curves'], 'unet_pretrain_loss.csv'), index=False)
    with open(os.path.join(artifact_dirs['meta'], f'subject_{subject_idx}_runtime.txt'), 'w', encoding='utf-8') as f:
        f.write(f'seed: {seed_n}\n')
        f.write(f'best_val_mse: {best_val_mse}\n')
        f.write(f'include_target_unlabeled: {include_target_unlabeled}\n')

    print(f'best_unet saved to: {best_path}')
    print(f'best_val_mse: {best_val_mse:.6f}')


if __name__ == '__main__':
    main()
