"""
ExP (Experiment) class: encapsulates the full training pipeline for a single subject.
Handles data loading, S&R augmentation, training loop, validation, and testing.
"""
import os
from itertools import cycle

import numpy as np
import torch
import pandas as pd
from torch.autograd import Variable

from losses import (
    class_conditional_coral_loss,
    compactness_loss,
    coral_loss,
    pairwise_source_coral_loss,
    prototype_expansion_loss,
    separation_margin_loss,
)
from losses.dann import DomainClassifier, GradientReversalLayer
from models import build_model
from models.eeg_unet import EEGUNet
from models.ctnet import number_class_channel
from data.loader import build_fold_dataloaders


class ExP:
    def __init__(self, nsub, data_dir, result_name, cfg):
        self.nSub = nsub
        self.root = data_dir
        self.result_name = result_name
        self.cfg = cfg

        d = cfg['data']
        self.dataset_type = d['dataset_type']
        self.evaluate_mode = d['evaluate_mode']
        self.n_subject = d.get('n_subject', 9)

        p = cfg.get('preprocessing', {})
        self.use_ea = p.get('use_ea', cfg.get('use_ea', False))
        self.use_ra = p.get('use_ra', cfg.get('use_ra', False))
        self.ea_mode = p.get('ea_mode', cfg.get('ea_mode', 'per_fold'))
        self.use_ea_cache = p.get('use_ea_cache', True)
        self.ea_cache_dir = p.get('ea_cache_dir', '') or None
        self.ra_mode = p.get('ra_mode', cfg.get('ra_mode', 'per_fold'))
        self.use_ra_cache = p.get('use_ra_cache', True)
        self.ra_cache_dir = p.get('ra_cache_dir', '') or None
        self.ra_max_iter = int(p.get('ra_max_iter', 50))
        self.ra_tol = float(p.get('ra_tol', 1e-6))
        self.use_bandpass_filter = bool(p.get('use_bandpass_filter', False))
        self.bandpass_low_hz = float(p.get('bandpass_low_hz', 4.0))
        self.bandpass_high_hz = float(p.get('bandpass_high_hz', 40.0))
        self.sampling_rate = float(p.get('sampling_rate', 0) or 0) or None
        self.bandpass_order = int(p.get('bandpass_order', 5))
        self.bandpass_filter_type = str(p.get('bandpass_filter_type', 'butter'))
        self.bandpass_filt_mode = str(p.get('bandpass_filt_mode', 'filtfilt'))
        self.bandpass_filt_allowance = float(p.get('bandpass_filt_allowance', 2.0))

        self.use_coral = bool(cfg.get('use_coral', False))
        self.coral_lambda = float(cfg.get('coral_lambda', 0.05))
        self.coral_warmup_epochs = int(cfg.get('coral_warmup_epochs', 0))
        self.target_batch_size = int(cfg.get('target_batch_size', 0) or 0)
        self.coral_feature_level = str(cfg.get('coral_feature_level', 'penultimate'))
        self.coral_mode = str(cfg.get('coral_mode', 'target_unlabeled'))
        self.coral_num_domains = int(cfg.get('coral_num_domains', 0) or 0)

        self.use_dann = bool(cfg.get('use_dann', False))
        self.dann_mode = str(cfg.get('dann_mode', 'source_source'))
        self.dann_lambda = float(cfg.get('dann_lambda', 0.05))
        self.dann_warmup_epochs = int(cfg.get('dann_warmup_epochs', 0))
        self.dann_num_domains = int(cfg.get('dann_num_domains', 0) or 0)

        self.method_name = str(cfg.get('method', 'baseline')).strip().lower()
        self.use_proto_coral_dg = self.method_name == 'proto_coral_dg'
        proto_cfg = cfg.get('proto_coral_dg', {})
        self.proto_warmup_epochs = int(proto_cfg.get('warmup_epochs', 10))
        self.proto_lambda_coral = float(proto_cfg.get('lambda_coral', 1e-2))
        self.proto_lambda_cpt = float(proto_cfg.get('lambda_cpt', 1.0))
        self.proto_lambda_sep = float(proto_cfg.get('lambda_sep', 0.1))
        self.proto_lambda_ef = float(proto_cfg.get('lambda_ef', 1e-4))
        self.proto_sep_margin = float(proto_cfg.get('sep_margin', 0.3))
        self.proto_cpt_momentum = float(proto_cfg.get('proto_cpt_momentum', 0.9))
        self.proto_use_global_coral = bool(proto_cfg.get('use_global_coral', False))
        self.proto_use_ccoral = bool(proto_cfg.get('use_ccoral', True))
        self.proto_use_dpl = bool(proto_cfg.get('use_dpl', True))
        self.proto_use_sep_loss = bool(proto_cfg.get('use_sep_loss', True))
        self.proto_use_ef_loss = bool(proto_cfg.get('use_ef_loss', True))
        self.proto_use_balanced_domain_class_sampler = bool(
            proto_cfg.get('use_balanced_domain_class_sampler', False)
        )

        t = cfg['training']
        self.n_epochs = t['epochs']
        self.batch_size = t['batch_size']
        self.lr = t['learning_rate']
        self.validate_ratio = t['validate_ratio']
        self.number_augmentation = t['n_aug']
        self.number_seg = t['n_seg']

        refit_cfg = cfg.get('two_stage_refit', {})
        self.use_two_stage_refit = bool(refit_cfg.get('enabled', False))
        self.refit_epochs = int(refit_cfg.get('refit_epochs', 50))
        self.refit_lr = float(refit_cfg.get('refit_lr', 3e-4))

        self.b1 = 0.5
        self.b2 = 0.999

        self.Tensor = torch.cuda.FloatTensor
        self.LongTensor = torch.cuda.LongTensor
        self.criterion_cls = torch.nn.CrossEntropyLoss().cuda()
        self.criterion_domain = torch.nn.CrossEntropyLoss().cuda()

        self.number_class, self.number_channel = number_class_channel(self.dataset_type)

        self.model_name = cfg.get('model_name', 'CTNet')
        self.model_cfg = cfg.get('model', {})
        self.model = build_model(self.model_name, self.dataset_type, cfg).cuda()
        self.model_dir = os.path.join(self.result_name, 'models')
        os.makedirs(self.model_dir, exist_ok=True)
        self.model_filename = os.path.join(self.model_dir, f'model_nsub_{self.nSub}.pth')
        self.stage1_best_model_filename = os.path.join(self.model_dir, f'model_nsub_{self.nSub}_stage1_best.pth')

        self.use_unet_frontend = bool(cfg.get('use_unet_frontend', False))
        self.unet_checkpoint = cfg.get('unet_checkpoint', None)
        self.freeze_unet = bool(cfg.get('freeze_unet', True))
        self.freeze_unet_after_epoch = int(cfg.get('freeze_unet_after_epoch', -1) or -1)
        self.unet_pretrain_first = bool(cfg.get('unet_pretrain_first', True))
        self.unet = None
        self._unet_frozen_by_schedule = self.freeze_unet
        self.unet_filename = os.path.join(self.model_dir, f'unet_nsub_{self.nSub}.pth')
        self.stage1_best_unet_filename = os.path.join(self.model_dir, f'unet_nsub_{self.nSub}_stage1_best.pth')
        if self.use_unet_frontend:
            if self.freeze_unet and not self.unet_checkpoint:
                raise ValueError('freeze_unet=True requires a pretrained U-Net checkpoint.')
            if self.unet_pretrain_first and not self.unet_checkpoint:
                raise ValueError('unet_pretrain_first=True requires a pretrained U-Net checkpoint.')
            self.unet = EEGUNet(in_channels=self.number_channel).cuda()
            if self.unet_checkpoint:
                self._load_unet_checkpoint(self.unet_checkpoint)
            if self.freeze_unet:
                for p in self.unet.parameters():
                    p.requires_grad_(False)

        self.domain_classifier = None
        self.grl = None
        self.selected_dann_domains = []
        self.domain_id_to_class = {}
        self.is_pairwise_dann = self.dann_mode in ('source_source_pairwise', 'pairwise_source_source')
        self.is_target_dann = self.dann_mode in ('target_unlabeled', 'source_target')
        self.stage1_best_dann_filename = os.path.join(self.model_dir, f'dann_nsub_{self.nSub}_stage1_best.pth')
        if self.use_proto_coral_dg and (self.use_coral or self.use_dann):
            raise ValueError(
                'ProtoCORAL-DG should use the proto_coral_dg config block instead of '
                'legacy use_coral/use_dann flags.'
            )

    def interaug(self, timg, label):
        if self.number_augmentation <= 0:
            return None, None
        aug_data = []
        aug_label = []
        n_records = self.number_augmentation * int(self.batch_size / self.number_class)
        time_len = int(timg.shape[-1])
        n_seg_points = time_len // self.number_seg
        if n_seg_points <= 0:
            raise ValueError(f'number_seg={self.number_seg} is too large for time_len={time_len}')
        for cls in range(self.number_class):
            cls_idx = np.where(label == cls + 1)
            tmp_data = timg[cls_idx]
            if tmp_data.shape[0] == 0:
                continue
            tmp_aug = np.zeros((n_records, 1, self.number_channel, time_len), dtype=np.float32)
            for ri in range(n_records):
                rand_idx = np.random.randint(0, tmp_data.shape[0], self.number_seg)
                for rj in range(self.number_seg):
                    start = rj * n_seg_points
                    end = time_len if rj == self.number_seg - 1 else (rj + 1) * n_seg_points
                    tmp_aug[ri, :, :, start:end] = tmp_data[rand_idx[rj], :, :, start:end]
            aug_data.append(tmp_aug)
            aug_label.append(np.full((n_records,), cls + 1, dtype=label.dtype))

        if not aug_data:
            return None, None
        aug_data = np.concatenate(aug_data)
        aug_label = np.concatenate(aug_label)
        shuffle = np.random.permutation(len(aug_data))
        aug_data = aug_data[shuffle, :, :]
        aug_label = aug_label[shuffle]
        aug_data = torch.from_numpy(aug_data).float().cuda()
        aug_label = torch.from_numpy(aug_label - 1).long().cuda()
        return aug_data, aug_label

    def _get_effective_coral_lambda(self, epoch_idx):
        if not self.use_coral:
            return 0.0
        if self.coral_warmup_epochs <= 0:
            return self.coral_lambda
        warmup_ratio = min(1.0, float(epoch_idx + 1) / float(self.coral_warmup_epochs))
        return self.coral_lambda * warmup_ratio

    def _get_effective_dann_lambda(self, epoch_idx):
        if not self.use_dann:
            return 0.0
        if self.dann_warmup_epochs <= 0:
            return self.dann_lambda
        warmup_ratio = min(1.0, float(epoch_idx + 1) / float(self.dann_warmup_epochs))
        return self.dann_lambda * warmup_ratio

    def _forward_model(self, x, return_features=False):
        try:
            output = self.model(x, return_features=return_features)
        except TypeError:
            output = self.model(x)

        if return_features:
            if isinstance(output, dict):
                logits = output['logits']
                features = output['features']
            elif isinstance(output, tuple) and len(output) >= 2:
                features, logits = output[0], output[1]
            else:
                raise ValueError("Model did not return features/logits in a supported format.")

            if features.ndim > 2:
                features = features.reshape(features.size(0), -1)
            return {'logits': logits, 'features': features}

        if isinstance(output, dict):
            return output['logits']
        if isinstance(output, tuple):
            return output[-1]
        return output

    def _load_unet_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(checkpoint, torch.nn.Module):
            state_dict = checkpoint.state_dict()
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        self.unet.load_state_dict(state_dict, strict=True)

    def _save_unet_checkpoint(self, checkpoint_path, best_epoch=None):
        if not self.use_unet_frontend or self.unet is None:
            return
        payload = {
            'state_dict': self.unet.state_dict(),
            'best_epoch': best_epoch,
            'freeze_unet': self.freeze_unet,
            'dataset_type': self.dataset_type,
            'n_channels': self.number_channel,
        }
        torch.save(payload, checkpoint_path)

    def _apply_unet_frontend(self, x):
        if not self.use_unet_frontend or self.unet is None:
            return x, None
        if self.freeze_unet:
            with torch.no_grad():
                x_denoised = self.unet(x)
        else:
            x_denoised = self.unet(x)
        stats = {
            'mean': float(x_denoised.detach().mean().item()),
            'std': float(x_denoised.detach().std().item()),
        }
        return x_denoised, stats

    def _extract_target_inputs(self, target_batch):
        if isinstance(target_batch, (list, tuple)):
            return target_batch[0]
        return target_batch

    def _format_metric(self, name, value, precision=6):
        return f"{name}: {value:.{precision}f}"

    def _count_loader_examples(self, loader):
        if loader is None:
            return 0
        if hasattr(loader, 'dataset') and loader.dataset is not None:
            return len(loader.dataset)
        return 0

    def _save_dann_checkpoint(self, checkpoint_path, best_epoch=None):
        if not self.use_dann or self.domain_classifier is None:
            return
        payload = {
            'domain_classifier_state_dict': self.domain_classifier.state_dict(),
            'selected_dann_domains': self.selected_dann_domains,
            'domain_id_to_class': self.domain_id_to_class,
            'best_epoch': best_epoch,
        }
        torch.save(payload, checkpoint_path)

    def _load_dann_checkpoint(self, checkpoint_path):
        if not self.use_dann or not os.path.exists(checkpoint_path):
            return
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if self.domain_classifier is None:
            self._configure_dann()
        state_dict = checkpoint.get('domain_classifier_state_dict', checkpoint)
        self.domain_classifier.load_state_dict(state_dict, strict=True)
        self.selected_dann_domains = checkpoint.get('selected_dann_domains', self.selected_dann_domains)
        self.domain_id_to_class = checkpoint.get('domain_id_to_class', self.domain_id_to_class)

    def _save_stage1_best_artifacts(self, best_epoch):
        torch.save(self.model, self.stage1_best_model_filename)
        self._save_unet_checkpoint(self.stage1_best_unet_filename, best_epoch=best_epoch)
        self._save_dann_checkpoint(self.stage1_best_dann_filename, best_epoch=best_epoch)

    def _load_stage1_best_artifacts(self):
        self.model = torch.load(self.stage1_best_model_filename).cuda()
        if self.use_unet_frontend and self.unet is not None and os.path.exists(self.stage1_best_unet_filename):
            self._load_unet_checkpoint(self.stage1_best_unet_filename)
        if self.use_dann and os.path.exists(self.stage1_best_dann_filename):
            self._load_dann_checkpoint(self.stage1_best_dann_filename)

    def _build_optimizer(self, lr):
        if self.use_dann and self.domain_classifier is not None and self.grl is not None:
            domain_parameters = list(self.domain_classifier.parameters())
        else:
            domain_parameters = self._configure_dann()
        optimizer_parameters = list(self.model.parameters()) + domain_parameters
        if self.use_unet_frontend and self.unet is not None and not self.freeze_unet and not self._unet_frozen_by_schedule:
            optimizer_parameters = list(self.unet.parameters()) + optimizer_parameters
        self.optimizer = torch.optim.Adam(optimizer_parameters, lr=lr, betas=(self.b1, self.b2))

    def _build_train_loader_from_arrays(self, train_data, train_label, domain_ids=None, use_balanced_sampler=False):
        if domain_ids is not None:
            train_dataset = torch.utils.data.TensorDataset(
                torch.from_numpy(train_data.astype(np.float32)),
                torch.from_numpy(train_label.astype(np.int64) - 1),
                torch.from_numpy(domain_ids.astype(np.int64)),
            )
        else:
            train_dataset = torch.utils.data.TensorDataset(
                torch.from_numpy(train_data.astype(np.float32)),
                torch.from_numpy(train_label.astype(np.int64) - 1),
            )

        train_batch_sampler = None
        if use_balanced_sampler and domain_ids is not None:
            group_keys = {(int(domain_id), int(label)) for domain_id, label in zip(domain_ids.tolist(), (train_label - 1).tolist())}
            if len(group_keys) >= 2:
                from data.loader import BalancedDomainClassBatchSampler
                train_batch_sampler = BalancedDomainClassBatchSampler(
                    train_label - 1,
                    domain_ids,
                    batch_size=self.batch_size,
                    drop_last=False,
                )

        if train_batch_sampler is not None:
            return torch.utils.data.DataLoader(dataset=train_dataset, batch_sampler=train_batch_sampler)
        return torch.utils.data.DataLoader(dataset=train_dataset, batch_size=self.batch_size, shuffle=True)

    def _build_epoch_log_message(
        self,
        epoch_idx,
        train_acc,
        val_acc,
        val_loss,
        train_total_loss,
        train_ce_loss,
        train_coral_loss,
        train_domain_loss,
        train_proto_global_coral_loss,
        train_proto_ccoral_loss,
        train_proto_cpt_loss,
        train_proto_sep_loss,
        train_proto_ef_loss,
        effective_coral_lambda,
        effective_dann_lambda,
        proto_warmup_active,
        domains_in_batch,
        coral_pairs,
        proto_domains_in_batch,
        proto_global_pairs,
        proto_ccoral_pairs,
        proto_valid_classes,
        unet_output_mean,
        unet_output_std,
    ):
        parts = [
            f"{self.nSub}_{epoch_idx}",
            self._format_metric("train_acc", train_acc, precision=4),
            self._format_metric("val_acc", val_acc, precision=6),
            self._format_metric("val_loss", val_loss.item(), precision=7),
            self._format_metric("total_loss", train_total_loss, precision=6),
            self._format_metric("ce_loss", train_ce_loss, precision=6),
        ]

        if self.use_coral:
            parts.append(self._format_metric("coral_loss", train_coral_loss, precision=6))
            parts.append(self._format_metric("coral_lambda", effective_coral_lambda, precision=6))
            if self.coral_mode == 'source_source':
                parts.append(f"coral_pairs: {coral_pairs}")
                parts.append(f"domains: {domains_in_batch}")

        if self.use_dann:
            parts.append(self._format_metric("domain_loss", train_domain_loss, precision=6))
            parts.append(self._format_metric("dann_lambda", effective_dann_lambda, precision=6))
            parts.append(f"domains: {domains_in_batch}")

        if self.use_proto_coral_dg:
            if proto_warmup_active:
                parts.append("proto_stage: warmup")
            else:
                parts.append("proto_stage: joint")

            if self.proto_use_dpl:
                parts.append(self._format_metric("cpt_loss", train_proto_cpt_loss, precision=6))
            if (not proto_warmup_active) and self.proto_use_global_coral:
                parts.append(self._format_metric("global_coral_loss", train_proto_global_coral_loss, precision=6))
                parts.append(f"global_pairs: {proto_global_pairs}")
            if (not proto_warmup_active) and self.proto_use_ccoral:
                parts.append(self._format_metric("ccoral_loss", train_proto_ccoral_loss, precision=6))
                parts.append(f"ccoral_pairs: {proto_ccoral_pairs}")
                parts.append(f"valid_classes: {proto_valid_classes}")
            if (not proto_warmup_active) and self.proto_use_sep_loss:
                parts.append(self._format_metric("sep_loss", train_proto_sep_loss, precision=6))
            if (not proto_warmup_active) and self.proto_use_ef_loss:
                parts.append(self._format_metric("ef_loss", train_proto_ef_loss, precision=6))
            if self.proto_use_global_coral or self.proto_use_ccoral:
                parts.append(f"domains: {proto_domains_in_batch}")

        if self.use_unet_frontend:
            parts.append(self._format_metric("unet_mean", unet_output_mean, precision=6))
            parts.append(self._format_metric("unet_std", unet_output_std, precision=6))

        return " | ".join(parts)

    def _configure_dann(self):
        if not self.use_dann:
            self.domain_classifier = None
            self.grl = None
            self.selected_dann_domains = []
            self.domain_id_to_class = {}
            return []

        if self.model_name != 'CTNet':
            raise ValueError('DANN v1 currently supports CTNet only.')

        feature_dim = int(self.model_cfg.get('flatten_eegnet1', 0) or 0)
        if feature_dim <= 0:
            raise ValueError('DANN requires model.flatten_eegnet1 > 0 to size the domain head.')

        if self.is_target_dann:
            self.selected_dann_domains = []
            self.domain_id_to_class = {}
            num_domains = 2
        else:
            if self.train_domain_ids is None:
                raise ValueError('source-source DANN requires domain ids in the training loader.')
            unique_domains = sorted({int(x) for x in self.train_domain_ids.cpu().numpy().tolist()})
            if self.dann_num_domains > 0:
                unique_domains = unique_domains[:self.dann_num_domains]
            if len(unique_domains) < 2:
                raise ValueError('DANN requires at least two source domains.')
            self.selected_dann_domains = unique_domains
            if self.is_pairwise_dann:
                self.domain_id_to_class = {}
                num_domains = 2
            else:
                self.domain_id_to_class = {domain_id: idx for idx, domain_id in enumerate(unique_domains)}
                num_domains = len(unique_domains)

        self.grl = GradientReversalLayer(1.0).cuda()
        self.domain_classifier = DomainClassifier(feature_dim, num_domains).cuda()
        return list(self.domain_classifier.parameters())

    def _compute_dann_loss(self, features, domain_ids=None, target_features=None):
        if not self.use_dann:
            return features.new_zeros(()), 0
        if self.domain_classifier is None or self.grl is None:
            raise ValueError('DANN components were not initialized.')

        if self.is_target_dann:
            if target_features is None:
                raise ValueError('target-aware DANN requires target features.')
            if features.size(0) < 1 or target_features.size(0) < 1:
                return features.new_zeros(()), 0
            domain_inputs = torch.cat((features, target_features), dim=0)
            domain_labels = torch.cat(
                (
                    torch.zeros(features.size(0), dtype=torch.long, device=features.device),
                    torch.ones(target_features.size(0), dtype=torch.long, device=features.device),
                ),
                dim=0,
            )
            domain_logits = self.domain_classifier(self.grl(domain_inputs))
            domain_loss = self.criterion_domain(domain_logits, domain_labels)
            return domain_loss, 2

        if domain_ids is None:
            raise ValueError('source-source DANN requires source domain ids in each training batch.')

        if self.is_pairwise_dann:
            batch_domains = [int(x) for x in torch.unique(domain_ids).detach().cpu().numpy().tolist()]
            allowed_domains = [d for d in batch_domains if d in self.selected_dann_domains]
            if len(allowed_domains) < 2:
                return features.new_zeros(()), len(allowed_domains)
            selected_pair = np.random.choice(allowed_domains, size=2, replace=False)
            selected_pair = [int(selected_pair[0]), int(selected_pair[1])]
            mask = (domain_ids == selected_pair[0]) | (domain_ids == selected_pair[1])
            if int(mask.sum().item()) < 2:
                return features.new_zeros(()), 0
            feats = features[mask]
            mapped = torch.where(
                domain_ids[mask] == selected_pair[0],
                torch.zeros_like(domain_ids[mask]),
                torch.ones_like(domain_ids[mask]),
            )
            if int(torch.unique(mapped).numel()) < 2:
                return features.new_zeros(()), 1
            domain_logits = self.domain_classifier(self.grl(feats))
            domain_loss = self.criterion_domain(domain_logits, mapped)
            return domain_loss, 2

        mapped = torch.full(domain_ids.shape, -1, dtype=torch.long, device=domain_ids.device)
        for domain_id, class_idx in self.domain_id_to_class.items():
            mapped = torch.where(domain_ids == int(domain_id), torch.full_like(mapped, int(class_idx)), mapped)

        valid_mask = mapped >= 0
        if int(valid_mask.sum().item()) < 2:
            return features.new_zeros(()), 0

        feats = features[valid_mask]
        mapped = mapped[valid_mask]
        domains_in_batch = int(torch.unique(mapped).numel())
        if domains_in_batch < 2:
            return features.new_zeros(()), domains_in_batch

        domain_logits = self.domain_classifier(self.grl(feats))
        domain_loss = self.criterion_domain(domain_logits, mapped)
        return domain_loss, domains_in_batch

    def get_fold_bundle(self):
        if self.use_ea and self.use_ra:
            raise ValueError('use_ea and use_ra are mutually exclusive.')
        if self.use_coral and self.use_dann:
            valid_combo = self.coral_mode == 'target_unlabeled' and self.dann_mode in ('target_unlabeled', 'source_target')
            if not valid_combo:
                raise ValueError('Combined CORAL + DANN v1 only supports target_unlabeled/source_target DANN with target_unlabeled CORAL.')

        bundle = build_fold_dataloaders(
            self.root,
            self.dataset_type,
            self.nSub,
            mode_evaluate=self.evaluate_mode,
            n_total=self.n_subject,
            batch_size=self.batch_size,
            validate_ratio=self.validate_ratio,
            target_batch_size=self.target_batch_size or self.batch_size,
            within_session_n_splits=int(self.cfg['data'].get('within_session_n_splits', 5)),
            within_session_fold_id=int(self.cfg['data'].get('within_session_fold_id', 0)),
            within_session_shuffle=bool(self.cfg['data'].get('within_session_shuffle', True)),
            within_session_random_state=int(self.cfg['data'].get('within_session_random_state', 42)),
            subjectwise_cv_n_splits=int(self.cfg['data'].get('subjectwise_cv_n_splits', 10)),
            subjectwise_cv_shuffle=bool(self.cfg['data'].get('subjectwise_cv_shuffle', True)),
            subjectwise_cv_random_state=int(self.cfg['data'].get('subjectwise_cv_random_state', 42)),
            subjectwise_cv_val_subjects=int(self.cfg['data'].get('subjectwise_cv_val_subjects', 7)),
            subjectwise_cv_cache_dir=self.cfg['data'].get('subjectwise_cv_cache_dir', None),
            subjectwise_cv_subject_codes=self.cfg['data'].get('subjectwise_cv_subject_codes', None),
            use_ea=self.use_ea,
            ea_mode=self.ea_mode,
            use_ea_cache=self.use_ea_cache,
            ea_cache_dir=self.ea_cache_dir,
            use_ra=self.use_ra,
            ra_mode=self.ra_mode,
            use_ra_cache=self.use_ra_cache,
            ra_cache_dir=self.ra_cache_dir,
            ra_max_iter=self.ra_max_iter,
            ra_tol=self.ra_tol,
            use_bandpass_filter=self.use_bandpass_filter,
            bandpass_low_hz=self.bandpass_low_hz,
            bandpass_high_hz=self.bandpass_high_hz,
            sampling_rate=self.sampling_rate,
            bandpass_order=self.bandpass_order,
            bandpass_filter_type=self.bandpass_filter_type,
            bandpass_filt_mode=self.bandpass_filt_mode,
            bandpass_filt_allowance=self.bandpass_filt_allowance,
            use_coral=self.use_coral,
            coral_mode=self.coral_mode,
            use_dann=self.use_dann,
            dann_mode=self.dann_mode,
            need_domain_ids=self.use_proto_coral_dg,
            use_balanced_domain_class_sampler=self.proto_use_balanced_domain_class_sampler,
            return_info=True,
        )

        info = bundle['info']
        print('-' * 60)
        print(f"Current fold (target subject): {self.nSub}")
        print(f"use_ea: {self.use_ea} | ea_mode: {self.ea_mode} | use_ea_cache: {self.use_ea_cache}")
        print(f"use_ra: {self.use_ra} | ra_mode: {self.ra_mode} | use_ra_cache: {self.use_ra_cache} | ra_max_iter: {self.ra_max_iter} | ra_tol: {self.ra_tol}")
        print(
            f"use_bandpass_filter: {self.use_bandpass_filter} | "
            f"bandpass: [{self.bandpass_low_hz}, {self.bandpass_high_hz}] Hz | "
            f"sampling_rate: {self.sampling_rate or 'default'} | order: {self.bandpass_order} | "
            f"filter_type: {self.bandpass_filter_type} | filt_mode: {self.bandpass_filt_mode}"
        )
        print(
            f"use_coral: {self.use_coral} | coral_mode: {self.coral_mode} | coral_lambda: {self.coral_lambda} | "
            f"coral_warmup_epochs: {self.coral_warmup_epochs} | coral_num_domains: {self.coral_num_domains}"
        )
        print(
            f"use_dann: {self.use_dann} | dann_mode: {self.dann_mode} | dann_lambda: {self.dann_lambda} | "
            f"dann_warmup_epochs: {self.dann_warmup_epochs} | dann_num_domains: {self.dann_num_domains}"
        )
        print(
            f"method: {self.method_name} | use_proto_coral_dg: {self.use_proto_coral_dg} | "
            f"proto_warmup_epochs: {self.proto_warmup_epochs} | proto_lambda_coral: {self.proto_lambda_coral} | "
            f"proto_lambda_cpt: {self.proto_lambda_cpt} | proto_lambda_sep: {self.proto_lambda_sep} | "
            f"proto_lambda_ef: {self.proto_lambda_ef} | proto_use_global_coral: {self.proto_use_global_coral} | "
            f"proto_use_ccoral: {self.proto_use_ccoral} | proto_use_dpl: {self.proto_use_dpl} | "
            f"proto_use_sep_loss: {self.proto_use_sep_loss} | proto_use_ef_loss: {self.proto_use_ef_loss} | "
            f"balanced_sampler: {self.proto_use_balanced_domain_class_sampler}"
        )
        print(
            f"two_stage_refit: {self.use_two_stage_refit} | refit_epochs: {self.refit_epochs} | "
            f"refit_lr: {self.refit_lr}"
        )
        print(f"source data shape before preprocess: {info['source_shape_before_ea']}")
        print(f"target data shape before preprocess: {info['target_shape_before_ea']}")
        print(f"EA source data shape: {info['source_shape_after_ea']}")
        print(f"EA target data shape: {info['target_shape_after_ea']}")
        if self.use_ea:
            print(f"loaded_from_ea_cache: {info['loaded_from_ea_cache']}")
            print(f"ea_cache_path: {info['ea_cache_path']}")
        if self.use_ra:
            print(f"loaded_from_ra_cache: {info['loaded_from_ra_cache']}")
            print(f"ra_cache_path: {info['ra_cache_path']}")
        if self.use_coral:
            if self.coral_mode == 'target_unlabeled':
                print(f"target unlabeled shape: {info['target_unlabeled_shape']}")
                if bundle['target_unlabeled_loader'] is None:
                    raise ValueError("use_coral=True with target_unlabeled mode but target_unlabeled_loader was not created.")
            elif self.coral_mode == 'source_source':
                print("source-source CORAL over source domains only")
            else:
                raise ValueError(f"Unsupported coral_mode: {self.coral_mode}")
        if self.use_dann:
            if self.is_target_dann:
                if bundle['target_unlabeled_loader'] is None:
                    raise ValueError('target-aware DANN requires target_unlabeled_loader.')
                print(f"DANN target unlabeled shape: {info['target_unlabeled_shape']}")
            else:
                if bundle.get('train_domain_ids') is None:
                    raise ValueError('use_dann=True but train_domain_ids were not created.')
                print(f"DANN source domains available: {sorted({int(x) for x in bundle['train_domain_ids'].cpu().numpy().tolist()})}")

        if self.use_proto_coral_dg:
            print(
                f"need_domain_ids: {info.get('need_domain_ids', self.use_proto_coral_dg)} | "
                f"synthetic_domain_ids: {info.get('synthetic_domain_ids', False)} | "
                f"balanced_sampler_active: {info.get('using_balanced_domain_class_sampler', False)} | "
                f"balanced_group_count: {info.get('balanced_group_count', 0)}"
            )
        print(
            f"train split size: {self._count_loader_examples(bundle['train_loader'])} | "
            f"val split size: {self._count_loader_examples(bundle['val_loader'])} | "
            f"full trainval size: {len(bundle['full_trainval_label'])}"
        )
        print(f"test split size: {self._count_loader_examples(bundle['test_loader'])}")
        return bundle


    def train(self):
        bundle = self.get_fold_bundle()

        self.train_loader = bundle['train_loader']
        self.val_loader = bundle['val_loader']
        self.test_dataloader = bundle['test_loader']
        self.target_unlabeled_loader = bundle['target_unlabeled_loader']
        self.allData = bundle['aug_train_data']
        self.allLabel = bundle['aug_train_label']
        self.train_domain_ids = bundle.get('train_domain_ids')
        self.full_trainval_data = bundle['full_trainval_data']
        self.full_trainval_label = bundle['full_trainval_label']
        self.full_trainval_domain_ids = bundle.get('full_trainval_domain_ids')
        test_label = Variable(bundle['test_label_tensor'].type(self.LongTensor))

        self._build_optimizer(self.lr)

        result_process = []
        best_epoch_stage1 = 0
        min_loss = float('inf')
        final_model_stage = 'stage1_best'

        def _evaluate_validation():
            self.model.eval()
            if self.use_unet_frontend and self.unet is not None:
                self.unet.eval()
            outputs_list = []
            with torch.no_grad():
                for img_v, _ in self.val_loader:
                    img_v = img_v.type(self.Tensor).cuda()
                    img_v, _ = self._apply_unet_frontend(img_v)
                    cls_out = self._forward_model(img_v, return_features=False)
                    outputs_list.append(cls_out)
                    del img_v, cls_out
                    torch.cuda.empty_cache()

            cls_all = torch.cat(outputs_list)
            val_label_cpu = self.val_loader.dataset.tensors[1]
            val_label = val_label_cpu.cuda().type(self.LongTensor)
            val_loss = self.criterion_cls(cls_all, val_label)
            val_pred = torch.max(cls_all, 1)[1]
            val_acc = float((val_pred == val_label).cpu().numpy().astype(int).sum()) / float(val_label.size(0))
            del val_label
            return val_loss, val_acc

        def _run_training_epoch(epoch_idx, training_stage, stage_epoch, train_loader, aug_data, aug_label, force_proto_joint=False):
            if (
                self.use_unet_frontend
                and self.unet is not None
                and (not self.freeze_unet)
                and self.freeze_unet_after_epoch >= 0
                and epoch_idx >= self.freeze_unet_after_epoch
                and (not self._unet_frozen_by_schedule)
            ):
                for p in self.unet.parameters():
                    p.requires_grad_(False)
                self._unet_frozen_by_schedule = True
                print(f'freeze_unet_after_epoch triggered at epoch {epoch_idx}')

            proto_warmup_active = self.use_proto_coral_dg and (not force_proto_joint) and epoch_idx < self.proto_warmup_epochs
            epoch_process = {
                'epoch': epoch_idx,
                'training_stage': training_stage,
                'stage_epoch': stage_epoch,
                'use_ea': self.use_ea,
                'use_ra': self.use_ra,
                'use_coral': self.use_coral,
                'coral_lambda': self.coral_lambda,
                'use_dann': self.use_dann,
                'dann_lambda': self.dann_lambda,
                'method': self.method_name,
                'proto_warmup_active': proto_warmup_active,
            }

            self.model.train()
            if self.use_unet_frontend and self.unet is not None:
                if self.freeze_unet or self._unet_frozen_by_schedule:
                    self.unet.eval()
                else:
                    self.unet.train()
            if self.domain_classifier is not None:
                self.domain_classifier.train()

            train_correct = 0
            train_total = 0
            ce_loss_sum = 0.0
            coral_loss_sum = 0.0
            domain_loss_sum = 0.0
            total_loss_sum = 0.0
            proto_global_coral_loss_sum = 0.0
            proto_ccoral_loss_sum = 0.0
            proto_cpt_loss_sum = 0.0
            proto_sep_loss_sum = 0.0
            proto_ef_loss_sum = 0.0
            train_steps = 0
            effective_coral_lambda = self._get_effective_coral_lambda(epoch_idx)
            effective_dann_lambda = self._get_effective_dann_lambda(epoch_idx)
            domains_in_batch = 0
            coral_pairs = 0
            proto_domains_in_batch = 0
            proto_ccoral_pairs = 0
            proto_global_pairs = 0
            proto_valid_classes = 0
            unet_mean_sum = 0.0
            unet_std_sum = 0.0
            target_iter = cycle(self.target_unlabeled_loader) if ((self.use_coral and self.coral_mode == 'target_unlabeled') or (self.use_dann and self.is_target_dann)) else None

            for batch in train_loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    img_batch, label_batch, domain_batch = batch
                else:
                    img_batch, label_batch = batch
                    domain_batch = None

                img_gpu = Variable(img_batch.type(self.Tensor))
                label_gpu = Variable(label_batch.type(self.LongTensor))
                domain_gpu = domain_batch.long().cuda() if domain_batch is not None else None

                aug_batch, aug_targets = self.interaug(aug_data, aug_label)
                if aug_batch is not None:
                    cls_input = torch.cat((img_gpu, aug_batch))
                    cls_label = torch.cat((label_gpu, aug_targets))
                else:
                    cls_input = img_gpu
                    cls_label = label_gpu

                cls_input, unet_stats = self._apply_unet_frontend(cls_input)
                if unet_stats is not None:
                    unet_mean_sum += unet_stats['mean']
                    unet_std_sum += unet_stats['std']

                need_features = self.use_coral or self.use_dann or self.use_proto_coral_dg
                out_s = self._forward_model(cls_input, return_features=need_features)
                if need_features:
                    logits_s = out_s['logits']
                    feat_all = out_s['features']
                    feat_s = feat_all[:img_gpu.size(0)]
                else:
                    logits_s = out_s
                    feat_all = None
                    feat_s = None

                ce_loss = self.criterion_cls(logits_s, cls_label)
                coral_value = ce_loss.new_zeros(())
                domain_value = ce_loss.new_zeros(())
                proto_global_coral_value = ce_loss.new_zeros(())
                proto_ccoral_value = ce_loss.new_zeros(())
                proto_cpt_value = ce_loss.new_zeros(())
                proto_sep_value = ce_loss.new_zeros(())
                proto_ef_value = ce_loss.new_zeros(())
                domains_in_batch = 0
                coral_pairs = 0
                proto_domains_in_batch = 0
                proto_ccoral_pairs = 0
                proto_global_pairs = 0
                proto_valid_classes = 0

                feat_t = None
                if (self.use_coral and self.coral_mode == 'target_unlabeled') or (self.use_dann and self.is_target_dann):
                    target_batch = next(target_iter)
                    xt = self._extract_target_inputs(target_batch)
                    xt_gpu = Variable(xt.type(self.Tensor))
                    xt_gpu, _ = self._apply_unet_frontend(xt_gpu)
                    out_t = self._forward_model(xt_gpu, return_features=True)
                    feat_t = out_t['features']

                if self.use_coral:
                    if self.coral_mode == 'target_unlabeled':
                        coral_value = coral_loss(feat_s, feat_t)
                        coral_pairs = 1 if coral_value.item() != 0 else 0
                    elif self.coral_mode == 'source_source':
                        if domain_gpu is None:
                            raise ValueError('source_source CORAL requires domain ids in train_loader batch.')
                        coral_value, domains_in_batch, coral_pairs = pairwise_source_coral_loss(
                            feat_s,
                            domain_gpu,
                            max_domains=self.coral_num_domains,
                        )
                    else:
                        raise ValueError(f"Unsupported coral_mode: {self.coral_mode}")

                if self.use_dann:
                    if self.is_target_dann:
                        domain_value, domains_in_batch = self._compute_dann_loss(feat_s, target_features=feat_t)
                    else:
                        domain_value, domains_in_batch = self._compute_dann_loss(feat_s, domain_gpu)

                if self.use_proto_coral_dg:
                    source_domain_ids = domain_gpu if domain_gpu is not None else torch.zeros(
                        img_gpu.size(0), dtype=torch.long, device=img_gpu.device
                    )
                    proto_domains_in_batch = int(torch.unique(source_domain_ids).numel())
                    if self.proto_use_dpl:
                        proto_cpt_value = compactness_loss(
                            feat_all,
                            cls_label,
                            self.model.proto_cpt,
                            initialized=self.model.proto_cpt_initialized,
                        )
                    if not proto_warmup_active:
                        if self.proto_use_global_coral:
                            proto_global_coral_value, _, proto_global_pairs = pairwise_source_coral_loss(
                                feat_s,
                                source_domain_ids,
                            )
                        if self.proto_use_ccoral:
                            proto_ccoral_value, proto_valid_classes, proto_ccoral_pairs = class_conditional_coral_loss(
                                feat_s,
                                label_gpu,
                                source_domain_ids,
                                self.model.proto_cpt,
                                self.number_class,
                                initialized=self.model.proto_cpt_initialized,
                            )
                        if self.proto_use_sep_loss:
                            proto_sep_value = separation_margin_loss(
                                feat_all,
                                cls_label,
                                self.model.proto_sep,
                                margin=self.proto_sep_margin,
                            )
                        if self.proto_use_ef_loss:
                            proto_ef_value = prototype_expansion_loss(self.model.proto_sep)

                if self.use_proto_coral_dg:
                    total_loss = ce_loss
                    if self.proto_use_dpl:
                        total_loss = total_loss + self.proto_lambda_cpt * proto_cpt_value
                    if not proto_warmup_active:
                        if self.proto_use_global_coral:
                            total_loss = total_loss + self.proto_lambda_coral * proto_global_coral_value
                        if self.proto_use_ccoral:
                            total_loss = total_loss + self.proto_lambda_coral * proto_ccoral_value
                        if self.proto_use_sep_loss:
                            total_loss = total_loss + self.proto_lambda_sep * proto_sep_value
                        if self.proto_use_ef_loss:
                            total_loss = total_loss + self.proto_lambda_ef * proto_ef_value
                else:
                    total_loss = ce_loss + effective_coral_lambda * coral_value + effective_dann_lambda * domain_value

                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()
                if self.use_proto_coral_dg:
                    self.model.update_compact_prototypes_ema(
                        feat_all.detach(),
                        cls_label.detach(),
                        momentum=self.proto_cpt_momentum,
                    )

                train_pred = torch.max(logits_s, 1)[1]
                train_correct += int((train_pred == cls_label).sum().item())
                train_total += int(cls_label.size(0))
                ce_loss_sum += float(ce_loss.item())
                coral_loss_sum += float(coral_value.item())
                domain_loss_sum += float(domain_value.item())
                total_loss_sum += float(total_loss.item())
                proto_global_coral_loss_sum += float(proto_global_coral_value.item())
                proto_ccoral_loss_sum += float(proto_ccoral_value.item())
                proto_cpt_loss_sum += float(proto_cpt_value.item())
                proto_sep_loss_sum += float(proto_sep_value.item())
                proto_ef_loss_sum += float(proto_ef_value.item())
                train_steps += 1

            torch.cuda.empty_cache()

            train_acc = float(train_correct) / float(max(train_total, 1))
            train_ce_loss = ce_loss_sum / float(max(train_steps, 1))
            train_coral_loss = coral_loss_sum / float(max(train_steps, 1))
            train_domain_loss = domain_loss_sum / float(max(train_steps, 1))
            train_total_loss = total_loss_sum / float(max(train_steps, 1))
            train_proto_global_coral_loss = proto_global_coral_loss_sum / float(max(train_steps, 1))
            train_proto_ccoral_loss = proto_ccoral_loss_sum / float(max(train_steps, 1))
            train_proto_cpt_loss = proto_cpt_loss_sum / float(max(train_steps, 1))
            train_proto_sep_loss = proto_sep_loss_sum / float(max(train_steps, 1))
            train_proto_ef_loss = proto_ef_loss_sum / float(max(train_steps, 1))
            unet_output_mean = unet_mean_sum / float(max(train_steps, 1)) if self.use_unet_frontend else 0.0
            unet_output_std = unet_std_sum / float(max(train_steps, 1)) if self.use_unet_frontend else 0.0

            epoch_process['train_acc'] = train_acc
            epoch_process['train_ce_loss'] = train_ce_loss
            epoch_process['train_coral_loss'] = train_coral_loss
            epoch_process['train_domain_loss'] = train_domain_loss
            epoch_process['train_total_loss'] = train_total_loss
            epoch_process['train_global_coral_loss'] = train_proto_global_coral_loss
            epoch_process['train_ccoral_loss'] = train_proto_ccoral_loss
            epoch_process['train_cpt_loss'] = train_proto_cpt_loss
            epoch_process['train_sep_loss'] = train_proto_sep_loss
            epoch_process['train_ef_loss'] = train_proto_ef_loss
            epoch_process['effective_lambda'] = effective_coral_lambda if self.use_coral else effective_dann_lambda
            epoch_process['effective_coral_lambda'] = effective_coral_lambda
            epoch_process['effective_dann_lambda'] = effective_dann_lambda
            epoch_process['coral_mode'] = self.coral_mode if self.use_coral else 'disabled'
            epoch_process['dann_mode'] = self.dann_mode if self.use_dann else 'disabled'
            epoch_process['domains_in_batch'] = domains_in_batch
            epoch_process['coral_pairs'] = coral_pairs
            epoch_process['proto_domains_in_batch'] = proto_domains_in_batch
            epoch_process['proto_global_pairs'] = proto_global_pairs
            epoch_process['proto_ccoral_pairs'] = proto_ccoral_pairs
            epoch_process['proto_valid_classes'] = proto_valid_classes
            epoch_process['use_unet_frontend'] = self.use_unet_frontend
            epoch_process['freeze_unet'] = self.freeze_unet if self.use_unet_frontend else False
            epoch_process['unet_output_mean'] = unet_output_mean
            epoch_process['unet_output_std'] = unet_output_std

            return epoch_process, proto_warmup_active

        for e in range(self.n_epochs):
            epoch_process, proto_warmup_active = _run_training_epoch(
                epoch_idx=e,
                training_stage='stage1',
                stage_epoch=e,
                train_loader=self.train_loader,
                aug_data=self.allData,
                aug_label=self.allLabel,
                force_proto_joint=False,
            )
            val_loss, val_acc = _evaluate_validation()
            epoch_process['val_acc'] = val_acc
            epoch_process['val_loss'] = float(val_loss.detach().cpu().item())

            if float(val_loss.detach().cpu().item()) < min_loss:
                min_loss = float(val_loss.detach().cpu().item())
                best_epoch_stage1 = e
                torch.save(self.model, self.model_filename)
                self._save_unet_checkpoint(self.unet_filename, best_epoch=e)
                self._save_stage1_best_artifacts(best_epoch=e)
                print(
                    self._build_epoch_log_message(
                        epoch_idx=e,
                        train_acc=epoch_process['train_acc'],
                        val_acc=val_acc,
                        val_loss=val_loss,
                        train_total_loss=epoch_process['train_total_loss'],
                        train_ce_loss=epoch_process['train_ce_loss'],
                        train_coral_loss=epoch_process['train_coral_loss'],
                        train_domain_loss=epoch_process['train_domain_loss'],
                        train_proto_global_coral_loss=epoch_process['train_global_coral_loss'],
                        train_proto_ccoral_loss=epoch_process['train_ccoral_loss'],
                        train_proto_cpt_loss=epoch_process['train_cpt_loss'],
                        train_proto_sep_loss=epoch_process['train_sep_loss'],
                        train_proto_ef_loss=epoch_process['train_ef_loss'],
                        effective_coral_lambda=epoch_process['effective_coral_lambda'],
                        effective_dann_lambda=epoch_process['effective_dann_lambda'],
                        proto_warmup_active=proto_warmup_active,
                        domains_in_batch=epoch_process['domains_in_batch'],
                        coral_pairs=epoch_process['coral_pairs'],
                        proto_domains_in_batch=epoch_process['proto_domains_in_batch'],
                        proto_global_pairs=epoch_process['proto_global_pairs'],
                        proto_ccoral_pairs=epoch_process['proto_ccoral_pairs'],
                        proto_valid_classes=epoch_process['proto_valid_classes'],
                        unet_output_mean=epoch_process['unet_output_mean'],
                        unet_output_std=epoch_process['unet_output_std'],
                    )
                )

            result_process.append(epoch_process)
            torch.cuda.empty_cache()

        if self.use_two_stage_refit and self.refit_epochs > 0:
            self._load_stage1_best_artifacts()
            self._build_optimizer(self.refit_lr)
            stage2_domain_ids = (
                self.full_trainval_domain_ids.cpu().numpy().astype(np.int64)
                if self.full_trainval_domain_ids is not None
                else None
            )
            stage2_loader = self._build_train_loader_from_arrays(
                self.full_trainval_data,
                self.full_trainval_label,
                domain_ids=stage2_domain_ids,
                use_balanced_sampler=self.proto_use_balanced_domain_class_sampler,
            )

            for stage_epoch in range(self.refit_epochs):
                global_epoch = self.n_epochs + stage_epoch
                epoch_process, _ = _run_training_epoch(
                    epoch_idx=global_epoch,
                    training_stage='stage2',
                    stage_epoch=stage_epoch,
                    train_loader=stage2_loader,
                    aug_data=self.full_trainval_data,
                    aug_label=self.full_trainval_label,
                    force_proto_joint=True,
                )
                epoch_process['val_acc'] = float('nan')
                epoch_process['val_loss'] = float('nan')
                result_process.append(epoch_process)

                print(
                    self._build_epoch_log_message(
                        epoch_idx=global_epoch,
                        train_acc=epoch_process['train_acc'],
                        val_acc=float('nan'),
                        val_loss=torch.tensor(float('nan')),
                        train_total_loss=epoch_process['train_total_loss'],
                        train_ce_loss=epoch_process['train_ce_loss'],
                        train_coral_loss=epoch_process['train_coral_loss'],
                        train_domain_loss=epoch_process['train_domain_loss'],
                        train_proto_global_coral_loss=epoch_process['train_global_coral_loss'],
                        train_proto_ccoral_loss=epoch_process['train_ccoral_loss'],
                        train_proto_cpt_loss=epoch_process['train_cpt_loss'],
                        train_proto_sep_loss=epoch_process['train_sep_loss'],
                        train_proto_ef_loss=epoch_process['train_ef_loss'],
                        effective_coral_lambda=epoch_process['effective_coral_lambda'],
                        effective_dann_lambda=epoch_process['effective_dann_lambda'],
                        proto_warmup_active=False,
                        domains_in_batch=epoch_process['domains_in_batch'],
                        coral_pairs=epoch_process['coral_pairs'],
                        proto_domains_in_batch=epoch_process['proto_domains_in_batch'],
                        proto_global_pairs=epoch_process['proto_global_pairs'],
                        proto_ccoral_pairs=epoch_process['proto_ccoral_pairs'],
                        proto_valid_classes=epoch_process['proto_valid_classes'],
                        unet_output_mean=epoch_process['unet_output_mean'],
                        unet_output_std=epoch_process['unet_output_std'],
                    )
                )

            torch.save(self.model, self.model_filename)
            self._save_unet_checkpoint(self.unet_filename, best_epoch=self.n_epochs + self.refit_epochs - 1)
            final_model_stage = 'stage2_last'

        for row in result_process:
            row['best_epoch_stage1'] = best_epoch_stage1
            row['final_model_stage'] = final_model_stage

        self.model.eval()
        self.model = torch.load(self.model_filename).cuda()
        if self.use_unet_frontend and self.unet is not None and os.path.exists(self.unet_filename):
            self._load_unet_checkpoint(self.unet_filename)
            self.unet.eval()
        outputs_list = []
        with torch.no_grad():
            for img_t, _ in self.test_dataloader:
                img_test = Variable(img_t.type(self.Tensor)).cuda()
                img_test, _ = self._apply_unet_frontend(img_test)
                out = self._forward_model(img_test, return_features=False)
                outputs_list.append(out)
        outputs = torch.cat(outputs_list)
        y_pred = torch.max(outputs, 1)[1]

        test_acc = float((y_pred == test_label).cpu().numpy().astype(int).sum()) / float(test_label.size(0))
        print(f"fold {self.nSub} | stage1_best_epoch: {best_epoch_stage1} | final_model_stage: {final_model_stage}	The test accuracy is: {test_acc}")

        df_process = pd.DataFrame(result_process)
        train_meta = {
            'best_epoch_stage1': best_epoch_stage1,
            'final_model_stage': final_model_stage,
            'two_stage_refit_enabled': bool(self.use_two_stage_refit and self.refit_epochs > 0),
            'refit_epochs': self.refit_epochs,
            'refit_lr': self.refit_lr,
        }
        return test_acc, test_label, y_pred, df_process, best_epoch_stage1, train_meta
