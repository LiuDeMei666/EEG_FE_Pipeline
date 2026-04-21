"""
eval.py — Evaluate pretrained models and generate summary CSV.

Usage:
    python eval.py --config configs/dataset_A.yaml --model_dir models/2a/ --gpu 0
"""
import os
import argparse
import yaml
import numpy as np
import pandas as pd
import torch
import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score

from data.loader import load_data
from models.ctnet import number_class_channel
from models.eeg_unet import EEGUNet


def extract_logits(model_output):
    if isinstance(model_output, dict):
        return model_output['logits']
    if isinstance(model_output, tuple):
        return model_output[-1]
    return model_output



def load_unet_state(unet, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, torch.nn.Module):
        state_dict = checkpoint.state_dict()
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    unet.load_state_dict(state_dict, strict=True)


def resolve_unet_checkpoint(model_dir, subject_id, cfg):
    per_subject = os.path.join(model_dir, f'unet_nsub_{subject_id}.pth')
    if os.path.exists(per_subject):
        return per_subject
    return cfg.get('unet_checkpoint', None)

def main():
    parser = argparse.ArgumentParser(description="Evaluate pretrained CTNet models.")
    parser.add_argument('--config', type=str, required=True, help='YAML config file')
    parser.add_argument('--model_dir', type=str, required=True, help='Directory with model_N.pth files')
    parser.add_argument('--gpu', type=str, default='0', help='GPU index')
    args = parser.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    data_dir = cfg['data']['dir']
    dataset_type = cfg['data']['dataset_type']
    n_subject = cfg['data']['n_subject']
    use_unet_frontend = bool(cfg.get('use_unet_frontend', False))

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(args.model_dir, f'eval_{timestamp}')
    os.makedirs(out_dir, exist_ok=True)

    records = []
    for nsub in range(1, n_subject + 1):
        model_path = os.path.join(args.model_dir, f'model_{nsub}.pth')
        if not os.path.exists(model_path):
            model_path = os.path.join(args.model_dir, f'model_nsub_{nsub}.pth')
        print(f'\n===== Subject {nsub} =====')

        test_data, test_label = load_data(data_dir, dataset_type, nsub, mode='test')
        test_data = np.expand_dims(test_data, axis=1)
        test_label_arr = np.transpose(test_label)[0]

        target_mean = np.mean(test_data)
        target_std = np.std(test_data)
        test_data_norm = (test_data - target_mean) / target_std

        test_tensor = torch.from_numpy(test_data_norm).float().cuda()
        test_label_tensor = torch.from_numpy(test_label_arr - 1).long().cuda()

        model = torch.load(model_path, map_location='cuda')
        model.eval()

        unet = None
        if use_unet_frontend:
            unet_path = resolve_unet_checkpoint(args.model_dir, nsub, cfg)
            if not unet_path or not os.path.exists(unet_path):
                raise FileNotFoundError(f'U-Net checkpoint not found for subject {nsub}: {unet_path}')
            n_channels = number_class_channel(dataset_type)[1]
            unet = EEGUNet(in_channels=n_channels).cuda()
            load_unet_state(unet, unet_path)
            unet.eval()

        outputs_list = []
        batch_size = 72
        with torch.no_grad():
            for start in range(0, test_tensor.shape[0], batch_size):
                batch = test_tensor[start:start + batch_size]
                if unet is not None:
                    batch = unet(batch)
                outputs = extract_logits(model(batch))
                outputs_list.append(outputs)

        all_outputs = torch.cat(outputs_list)
        y_pred = torch.max(all_outputs, 1)[1].cpu().numpy()
        y_true = test_label_tensor.cpu().numpy()

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro')
        recall = recall_score(y_true, y_pred, average='macro')
        f1 = f1_score(y_true, y_pred, average='macro')
        kappa = cohen_kappa_score(y_true, y_pred)

        print(f'  Accuracy: {accuracy * 100:.2f}%  Kappa: {kappa:.4f}  F1: {f1:.4f}')

        df_pred_true = pd.DataFrame({'pred': y_pred, 'true': y_true})
        df_pred_true.to_csv(os.path.join(out_dir, f'pred_true_subject_{nsub - 1}.csv'), index=False)

        records.append({
            'subject_id': nsub,
            'accuracy_mean': accuracy * 100,
            'accuracy_std': 0.0,
            'kappa_mean': kappa,
            'kappa_std': 0.0,
            'f1_score_mean': f1,
            'f1_score_std': 0.0,
            'precision_mean': precision * 100,
            'precision_std': 0.0,
            'recall_mean': recall * 100,
            'recall_std': 0.0
        })

    df_all = pd.DataFrame(records)
    df_all.set_index('subject_id', inplace=True)
    mean_row = df_all.mean(axis=0)
    mean_row.name = 'MEAN'
    df_all = pd.concat([df_all, pd.DataFrame(mean_row).T])
    csv_path = os.path.join(out_dir, 'subject_summary_stats.csv')
    df_all.to_csv(csv_path, index=True)

    print(f'\n{"=" * 50}')
    print(f'MEAN Accuracy: {df_all.loc["MEAN", "accuracy_mean"]:.2f}%')
    print(f'MEAN Kappa:    {df_all.loc["MEAN", "kappa_mean"]:.4f}')
    print(f'MEAN F1:       {df_all.loc["MEAN", "f1_score_mean"]:.4f}')
    print(f'\nSummary saved to: {csv_path}')


if __name__ == '__main__':
    main()
