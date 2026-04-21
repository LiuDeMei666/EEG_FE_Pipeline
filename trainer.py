"""
Baseline ExP trainer for the pure-model mainline.

Main branch policy:
- CE training only
- keep model comparison clean
- experimental loss stacks live on codex/archive-experimental-stack
"""
import os

import numpy as np
import pandas as pd
import torch
from torch.autograd import Variable

from data.loader import build_fold_dataloaders
from models import build_model
from models.ctnet import number_class_channel
from models.eeg_unet import EEGUNet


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

        self.method_name = str(cfg.get('method', 'baseline')).strip().lower()
        if self.method_name not in {'', 'baseline', 'none'}:
            raise ValueError(
                f"Main branch only supports baseline training, got method={self.method_name!r}. "
                "Use branch codex/archive-experimental-stack for experimental losses."
            )
        if bool(cfg.get('use_coral', False)) or bool(cfg.get('use_dann', False)):
            raise ValueError('Legacy CORAL/DANN are not supported on main. Use the archive branch.')
        if bool(cfg.get('two_stage_refit', {}).get('enabled', False)):
            raise ValueError('Two-stage refit is not supported on main. Use the archive branch.')

        t = cfg['training']
        self.n_epochs = int(t['epochs'])
        self.batch_size = int(t['batch_size'])
        self.lr = float(t['learning_rate'])
        self.validate_ratio = float(t['validate_ratio'])
        self.number_augmentation = int(t.get('n_aug', 0))
        self.number_seg = int(t.get('n_seg', 1))
        self.b1 = 0.5
        self.b2 = 0.999

        self.Tensor = torch.cuda.FloatTensor
        self.LongTensor = torch.cuda.LongTensor
        self.criterion_cls = torch.nn.CrossEntropyLoss().cuda()

        self.number_class, self.number_channel = number_class_channel(self.dataset_type)
        self.model_name = cfg.get('model_name', 'CTNetTSA2AxisAsym')
        self.model = build_model(self.model_name, self.dataset_type, cfg).cuda()
        self.model_dir = os.path.join(self.result_name, 'models')
        os.makedirs(self.model_dir, exist_ok=True)
        self.model_filename = os.path.join(self.model_dir, f'model_nsub_{self.nSub}.pth')

        self.use_unet_frontend = bool(cfg.get('use_unet_frontend', False))
        self.unet_checkpoint = cfg.get('unet_checkpoint', None)
        self.freeze_unet = bool(cfg.get('freeze_unet', True))
        self.unet = None
        self.unet_filename = os.path.join(self.model_dir, f'unet_nsub_{self.nSub}.pth')
        if self.use_unet_frontend:
            self.unet = EEGUNet(in_channels=self.number_channel).cuda()
            if self.unet_checkpoint:
                self._load_unet_checkpoint(self.unet_checkpoint)
            if self.freeze_unet:
                for p in self.unet.parameters():
                    p.requires_grad_(False)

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

    def _forward_model(self, x):
        output = self.model(x)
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
            self.unet.eval()
            with torch.no_grad():
                x = self.unet(x)
        else:
            self.unet.train()
            x = self.unet(x)
        return x, {
            'mean': float(x.mean().detach().cpu().item()),
            'std': float(x.std(unbiased=False).detach().cpu().item()),
        }

    def _build_optimizer(self, lr=None):
        lr = self.lr if lr is None else float(lr)
        params = list(self.model.parameters())
        if self.use_unet_frontend and self.unet is not None and not self.freeze_unet:
            params.extend([p for p in self.unet.parameters() if p.requires_grad])
        self.optimizer = torch.optim.Adam(params, lr=lr, betas=(self.b1, self.b2))

    def _evaluate_validation(self):
        self.model.eval()
        if self.use_unet_frontend and self.unet is not None:
            self.unet.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for img_batch, label_batch in self.val_loader:
                img_gpu = Variable(img_batch.type(self.Tensor))
                label_gpu = Variable(label_batch.type(self.LongTensor))
                img_gpu, _ = self._apply_unet_frontend(img_gpu)
                logits = self._forward_model(img_gpu)
                val_loss = self.criterion_cls(logits, label_gpu)
                preds = torch.max(logits, 1)[1]
                val_correct += int((preds == label_gpu).sum().item())
                val_total += int(label_gpu.size(0))
                val_loss_sum += float(val_loss.item())
        mean_loss = val_loss_sum / float(max(len(self.val_loader), 1))
        val_acc = float(val_correct) / float(max(val_total, 1))
        return mean_loss, val_acc

    def _build_epoch_log_message(self, epoch_idx, train_acc, val_acc, val_loss, train_total_loss, train_ce_loss):
        return (
            f"1_{epoch_idx} | train_acc: {train_acc:.4f} | val_acc: {val_acc:.4f} | "
            f"val_loss: {val_loss:.6f} | total_loss: {train_total_loss:.6f} | ce_loss: {train_ce_loss:.6f}"
        )

    def get_fold_bundle(self):
        bundle = build_fold_dataloaders(
            self.root,
            self.dataset_type,
            self.nSub,
            mode_evaluate=self.evaluate_mode,
            n_total=self.n_subject,
            batch_size=self.batch_size,
            validate_ratio=self.validate_ratio,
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
            return_info=True,
        )

        info = bundle['info']
        print('-' * 60)
        print(f'Current fold (target subject): {self.nSub}')
        print(f'use_ea: {self.use_ea} | ea_mode: {self.ea_mode} | use_ea_cache: {self.use_ea_cache}')
        print(f'use_ra: {self.use_ra} | ra_mode: {self.ra_mode} | use_ra_cache: {self.use_ra_cache}')
        print(
            f'use_bandpass_filter: {self.use_bandpass_filter} | '
            f'bandpass: [{self.bandpass_low_hz}, {self.bandpass_high_hz}] Hz | '
            f'sampling_rate: {self.sampling_rate or "default"} | order: {self.bandpass_order} | '
            f'filter_type: {self.bandpass_filter_type} | filt_mode: {self.bandpass_filt_mode}'
        )
        print(f'source data shape before alignment: {info.get("source_shape_before_ea")}')
        print(f'target data shape before alignment: {info.get("target_shape_before_ea")}')
        print(f'source data shape after alignment: {info.get("source_shape_after_ea")}')
        print(f'target data shape after alignment: {info.get("target_shape_after_ea")}')
        print(f'train batches: {len(bundle["train_loader"])} | val batches: {len(bundle["val_loader"])} | test batches: {len(bundle["test_loader"])}')
        print('-' * 60)
        return bundle

    def train(self):
        bundle = self.get_fold_bundle()
        self.train_loader = bundle['train_loader']
        self.val_loader = bundle['val_loader']
        self.test_dataloader = bundle['test_loader']
        self.allData = bundle['aug_train_data']
        self.allLabel = bundle['aug_train_label']
        test_label = bundle['test_label_tensor'].cuda()

        self._build_optimizer(self.lr)

        result_process = []
        min_loss = float('inf')
        best_epoch = -1

        for e in range(self.n_epochs):
            self.model.train()
            if self.use_unet_frontend and self.unet is not None and not self.freeze_unet:
                self.unet.train()

            train_correct = 0
            train_total = 0
            ce_loss_sum = 0.0
            total_loss_sum = 0.0
            train_steps = 0
            unet_mean_sum = 0.0
            unet_std_sum = 0.0

            for batch in self.train_loader:
                img_batch, label_batch = batch[:2]
                img_gpu = Variable(img_batch.type(self.Tensor))
                label_gpu = Variable(label_batch.type(self.LongTensor))

                aug_batch, aug_targets = self.interaug(self.allData, self.allLabel)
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

                logits = self._forward_model(cls_input)
                ce_loss = self.criterion_cls(logits, cls_label)

                self.optimizer.zero_grad()
                ce_loss.backward()
                self.optimizer.step()

                preds = torch.max(logits, 1)[1]
                train_correct += int((preds == cls_label).sum().item())
                train_total += int(cls_label.size(0))
                ce_loss_sum += float(ce_loss.item())
                total_loss_sum += float(ce_loss.item())
                train_steps += 1

            train_acc = float(train_correct) / float(max(train_total, 1))
            train_ce_loss = ce_loss_sum / float(max(train_steps, 1))
            train_total_loss = total_loss_sum / float(max(train_steps, 1))
            val_loss, val_acc = self._evaluate_validation()
            unet_output_mean = unet_mean_sum / float(max(train_steps, 1)) if self.use_unet_frontend else 0.0
            unet_output_std = unet_std_sum / float(max(train_steps, 1)) if self.use_unet_frontend else 0.0

            epoch_process = {
                'epoch': e,
                'training_stage': 'stage1',
                'stage_epoch': e,
                'train_acc': train_acc,
                'train_ce_loss': train_ce_loss,
                'train_total_loss': train_total_loss,
                'val_acc': val_acc,
                'val_loss': val_loss,
                'use_unet_frontend': self.use_unet_frontend,
                'freeze_unet': self.freeze_unet if self.use_unet_frontend else False,
                'unet_output_mean': unet_output_mean,
                'unet_output_std': unet_output_std,
            }
            result_process.append(epoch_process)

            if val_loss < min_loss:
                min_loss = val_loss
                best_epoch = e
                torch.save(self.model, self.model_filename)
                self._save_unet_checkpoint(self.unet_filename, best_epoch=e)
                print(self._build_epoch_log_message(e, train_acc, val_acc, val_loss, train_total_loss, train_ce_loss))

            torch.cuda.empty_cache()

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
                out = self._forward_model(img_test)
                outputs_list.append(out)
        outputs = torch.cat(outputs_list)
        y_pred = torch.max(outputs, 1)[1]

        test_acc = float((y_pred == test_label).cpu().numpy().astype(int).sum()) / float(test_label.size(0))
        print(f'fold {self.nSub} | best_epoch: {best_epoch}\tThe test accuracy is: {test_acc}')

        for row in result_process:
            row['best_epoch_stage1'] = best_epoch
            row['final_model_stage'] = 'stage1_best'

        df_process = pd.DataFrame(result_process)
        train_meta = {
            'best_epoch_stage1': best_epoch,
            'final_model_stage': 'stage1_best',
            'two_stage_refit_enabled': False,
            'refit_epochs': 0,
            'refit_lr': 0.0,
        }
        return test_acc, test_label, y_pred, df_process, best_epoch, train_meta
