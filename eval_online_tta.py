"""Online test-time adaptation evaluation for CTNet_Pipeline."""
import argparse
import datetime
import os

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score

from data.loader import build_fold_dataloaders
from tta import configure_bn_adapt, setup_tent, softmax_entropy


def extract_logits(model_output):
    if isinstance(model_output, dict):
        return model_output['logits']
    if isinstance(model_output, tuple):
        return model_output[-1]
    return model_output


def resolve_model_path(model_dir, nsub):
    for name in (f'model_{nsub}.pth', f'model_nsub_{nsub}.pth'):
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f'No model checkpoint found for subject {nsub} in {model_dir}')


def run_subject_online_eval(nsub, cfg, model_dir, device):
    preprocessing_cfg = cfg.get('preprocessing', {})
    tta_cfg = cfg.get('tta', {})
    batch_size = int(tta_cfg.get('batch_size', cfg['training']['batch_size']))
    bundle = build_fold_dataloaders(
        cfg['data']['dir'],
        cfg['data']['dataset_type'],
        nsub,
        mode_evaluate=cfg['data'].get('evaluate_mode', 'LOSO'),
        n_total=cfg['data'].get('n_subject', 9),
        batch_size=batch_size,
        validate_ratio=cfg['training'].get('validate_ratio', 0.3),
        target_batch_size=batch_size,
        use_ea=preprocessing_cfg.get('use_ea', cfg.get('use_ea', False)),
        ea_mode=preprocessing_cfg.get('ea_mode', cfg.get('ea_mode', 'per_fold')),
        use_ea_cache=preprocessing_cfg.get('use_ea_cache', True),
        ea_cache_dir=preprocessing_cfg.get('ea_cache_dir', '') or None,
        use_ra=preprocessing_cfg.get('use_ra', cfg.get('use_ra', False)),
        ra_mode=preprocessing_cfg.get('ra_mode', cfg.get('ra_mode', 'per_fold')),
        use_ra_cache=preprocessing_cfg.get('use_ra_cache', True),
        ra_cache_dir=preprocessing_cfg.get('ra_cache_dir', '') or None,
        ra_max_iter=preprocessing_cfg.get('ra_max_iter', 50),
        ra_tol=preprocessing_cfg.get('ra_tol', 1e-6),
        use_bandpass_filter=preprocessing_cfg.get('use_bandpass_filter', False),
        bandpass_low_hz=preprocessing_cfg.get('bandpass_low_hz', 4.0),
        bandpass_high_hz=preprocessing_cfg.get('bandpass_high_hz', 40.0),
        sampling_rate=preprocessing_cfg.get('sampling_rate', 0) or None,
        bandpass_order=preprocessing_cfg.get('bandpass_order', 5),
        bandpass_filter_type=preprocessing_cfg.get('bandpass_filter_type', 'butter'),
        bandpass_filt_mode=preprocessing_cfg.get('bandpass_filt_mode', 'filtfilt'),
        bandpass_filt_allowance=preprocessing_cfg.get('bandpass_filt_allowance', 2.0),
        use_coral=False,
        return_info=True,
    )

    model_path = resolve_model_path(model_dir, nsub)
    model = torch.load(model_path, map_location=device).to(device)

    tta_enabled = bool(tta_cfg.get('enabled', False))
    tta_method = str(tta_cfg.get('method', 'none')).lower()
    steps_per_batch = int(tta_cfg.get('steps_per_batch', 1))
    lr = float(tta_cfg.get('lr', 1e-4))
    update_scope = str(tta_cfg.get('update_scope', 'bn_affine_only'))

    optimizer = None
    tent_param_names = []
    if tta_enabled and tta_method == 'bn_adapt':
        model = configure_bn_adapt(model)
    elif tta_enabled and tta_method == 'tent':
        model, optimizer, tent_param_names = setup_tent(model, lr=lr, update_scope=update_scope)
    else:
        model.eval()

    pred_rows = []
    batch_rows = []
    all_true = []
    all_pred = []
    running_correct = 0
    running_total = 0

    for batch_idx, (x_batch, y_batch) in enumerate(bundle['test_loader']):
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        adapt_loss_value = None

        if tta_enabled and tta_method == 'tent':
            for _ in range(steps_per_batch):
                optimizer.zero_grad()
                logits_step = extract_logits(model(x_batch))
                loss = softmax_entropy(logits_step).mean()
                loss.backward()
                optimizer.step()
                adapt_loss_value = float(loss.item())
            with torch.no_grad():
                logits = extract_logits(model(x_batch))
        elif tta_enabled and tta_method == 'bn_adapt':
            with torch.no_grad():
                logits = extract_logits(model(x_batch))
        else:
            with torch.no_grad():
                logits = extract_logits(model(x_batch))

        preds = torch.argmax(logits, dim=1)
        y_true = y_batch.cpu().numpy()
        y_pred = preds.cpu().numpy()
        batch_acc = float((y_pred == y_true).mean())
        running_correct += int((y_pred == y_true).sum())
        running_total += int(len(y_true))
        running_acc = running_correct / max(running_total, 1)

        for local_idx, (pred_val, true_val) in enumerate(zip(y_pred, y_true)):
            pred_rows.append({
                'subject_id': nsub,
                'batch_idx': batch_idx,
                'sample_idx_in_batch': local_idx,
                'pred': int(pred_val),
                'true': int(true_val),
            })

        batch_rows.append({
            'subject_id': nsub,
            'batch_idx': batch_idx,
            'batch_size': int(len(y_true)),
            'batch_acc': batch_acc,
            'running_acc': running_acc,
            'adapt_loss': adapt_loss_value if adapt_loss_value is not None else np.nan,
        })
        all_true.extend(y_true.tolist())
        all_pred.extend(y_pred.tolist())

    metrics = {
        'accuracy': accuracy_score(all_true, all_pred) * 100,
        'precision': precision_score(all_true, all_pred, average='macro') * 100,
        'recall': recall_score(all_true, all_pred, average='macro') * 100,
        'f1': f1_score(all_true, all_pred, average='macro'),
        'kappa': cohen_kappa_score(all_true, all_pred),
        'tta_enabled': tta_enabled,
        'tta_method': tta_method,
        'tta_steps_per_batch': steps_per_batch,
        'tta_lr': lr,
        'tta_update_scope': update_scope,
        'tent_param_count': len(tent_param_names),
    }
    return metrics, pd.DataFrame(pred_rows), pd.DataFrame(batch_rows)


def main():
    parser = argparse.ArgumentParser(description='Online test-time adaptation evaluation.')
    parser.add_argument('--config', type=str, required=True, help='YAML config file')
    parser.add_argument('--model_dir', type=str, required=True, help='Directory with model_nsub_*.pth files')
    parser.add_argument('--gpu', type=str, default='0', help='GPU index')
    parser.add_argument('--out_dir', type=str, default='', help='Output directory')
    args = parser.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = 'cuda'

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    tta_cfg = cfg.get('tta', {})
    tta_method = str(tta_cfg.get('method', 'none')).lower()
    tta_enabled = bool(tta_cfg.get('enabled', False))
    mode_name = tta_method if tta_enabled else 'static'

    if args.out_dir:
        out_dir = args.out_dir
    else:
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.join(args.model_dir, f'online_{mode_name}_{timestamp}')
    os.makedirs(out_dir, exist_ok=True)

    records = []
    batch_frames = []
    n_subject = cfg['data'].get('n_subject', 9)
    for nsub in range(1, n_subject + 1):
        print(f'===== Subject {nsub} | mode={mode_name} =====')
        metrics, df_pred, df_batch = run_subject_online_eval(nsub, cfg, args.model_dir, device)
        df_pred.to_csv(os.path.join(out_dir, f'pred_true_subject_{nsub - 1}.csv'), index=False)
        df_batch.to_csv(os.path.join(out_dir, f'batchwise_metrics_subject_{nsub - 1}.csv'), index=False)
        batch_frames.append(df_batch)

        records.append({
            'subject_id': nsub,
            'accuracy_mean': metrics['accuracy'],
            'accuracy_std': 0.0,
            'kappa_mean': metrics['kappa'],
            'kappa_std': 0.0,
            'f1_score_mean': metrics['f1'],
            'f1_score_std': 0.0,
            'precision_mean': metrics['precision'],
            'precision_std': 0.0,
            'recall_mean': metrics['recall'],
            'recall_std': 0.0,
            'tta_enabled': metrics['tta_enabled'],
            'tta_method': metrics['tta_method'],
            'tta_steps_per_batch': metrics['tta_steps_per_batch'],
            'tta_lr': metrics['tta_lr'],
            'tta_update_scope': metrics['tta_update_scope'],
            'tent_param_count': metrics['tent_param_count'],
        })
        print(f"Accuracy: {metrics['accuracy']:.2f}% | Kappa: {metrics['kappa']:.4f}")

    df_all = pd.DataFrame(records)
    df_all.set_index('subject_id', inplace=True)
    numeric_cols = df_all.select_dtypes(include=[np.number]).columns
    mean_row = df_all[numeric_cols].mean(axis=0)
    mean_row.name = 'MEAN'
    df_all = pd.concat([df_all, pd.DataFrame(mean_row).T])
    df_all.to_csv(os.path.join(out_dir, 'subject_summary_stats.csv'), index=True)

    if batch_frames:
        pd.concat(batch_frames, ignore_index=True).to_csv(os.path.join(out_dir, 'batchwise_metrics.csv'), index=False)

    print(f'MEAN Accuracy: {df_all.loc["MEAN", "accuracy_mean"]:.2f}%')
    print(f'MEAN Kappa: {df_all.loc["MEAN", "kappa_mean"]:.4f}')
    print(f'Output dir: {out_dir}')


if __name__ == '__main__':
    main()
