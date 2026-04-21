# A-LOSO 100epoch Loss Ablation Plan

## Anchor
- Baseline anchor: `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results/A/CTNetTSA2AxisAsym/LOSO/baseline_100epoch`
- Unified output root: `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results/A/CTNetTSA2AxisAsym/LOSO100ep`
- Scope: Dataset A / LOSO / CTNetTSA2AxisAsym / 100 epoch only
- `lambda_coral` is fixed to `1.0` for coral-on experiments, based on prior CTNet LOSO coral runs under `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results/A/CTNet/LOSO` and the linked Notion record.

## Fixed Training Conditions
- `model_name: CTNetTSA2AxisAsym`
- `evaluate_mode: LOSO`
- `epochs: 100`
- `batch_size: 72`
- `learning_rate: 0.001`
- `n_aug: 3`
- `n_seg: 8`
- `two_stage_refit.enabled: false`
- `use_coral: false`
- `use_dann: false`
- `tta.enabled: false`

## Fixed Seeds
```yaml
training:
  random_seed: 966
  random_seed_mode: fixed
  seed_jitter_enabled: false
  seed_jitter_range: 0
  subject_seeds:
    - 1310
    - 1096
    - 1352
    - 602
    - 1064
    - 2000
    - 825
    - 112
    - 1006
```

## Evaluation Priority
1. `accuracy_mean`
2. `kappa_mean`
3. t-SNE 是否从按 subject 聚类转向更明显的按 class 聚类

## CORAL Weight Note
- 当前 `proto_coral_dg` 实现里，`global_coral` 和 `ccoral` **共用同一个** `lambda_coral`
- 只开 `use_global_coral: true` 时：
  - `L = CE + lambda_coral * L_global + ...`
- 只开 `use_ccoral: true` 时：
  - `L = CE + lambda_coral * L_ccoral + ...`
- 两个同时开时：
  - `L = CE + lambda_coral * (L_global + L_ccoral) + ...`
- 因此当 `use_global_coral: true` 且 `use_ccoral: true` 时，实验应理解为“两个 CORAL 项各自乘一次 `lambda_coral`”，不是“两个项共享总额为一次 `lambda_coral` 的预算”。

## Experiment Table

| Exp ID | 目的 | Loss公式 | 关键开关 | 关键权重 | 固定随机种子 | 配置文件 | 结果目录名 | 状态 | mean acc | mean kappa | 结论 |
|---|---|---|---|---|---|---|---|---|---:|---:|---|
| E00 | 纯 CE baseline，对齐 baseline_100epoch 作为 anchor | `L = CE` | `method=baseline` | `-` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e00_ce_only_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e00_ce_only_aug3seg8_bs72_fixedseed` | TODO |59.65  |0.46  |  |
| E01 | 先看仅加全局域对齐是否优于纯 CE | `L = CE + 1.0 * global_coral` | `global_coral only` | `lambda_coral=1.0` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e01_globalcoral_only_lc1e0_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e01_globalcoral_only_lc1e0_aug3seg8_bs72_fixedseed` | TODO |  |  |  |
| E01b | 与 E01 成对对比，只开类条件域对齐看是否比全局对齐更有针对性 | `L = CE + 1.0 * ccoral` | `ccoral only` | `lambda_coral=1.0` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e01b_ccoral_only_lc1e0_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e01b_ccoral_only_lc1e0_aug3seg8_bs72_fixedseed` | TODO |  |  |  |
| E02 | 单独验证 prototype compactness 是否有增益 | `L = CE + 0.1 * cpt` | `cpt only` | `lambda_cpt=0.1` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e02_cpt_only_lcpt1e-1_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e02_cpt_only_lcpt1e-1_aug3seg8_bs72_fixedseed` | TODO |  |  |  |
| E03 | 在 cpt 基础上加入轻量类间分离 | `L = CE + 0.1 * cpt + 0.01 * sep` | `cpt + sep` | `lambda_cpt=0.1, lambda_sep=0.01` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e03_cpt_sep_lcpt1e-1_lsep1e-2_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e03_cpt_sep_lcpt1e-1_lsep1e-2_aug3seg8_bs72_fixedseed` | TODO |  |  |  |
| E04 | 看全局域对齐与 cpt 的组合效果 | `L = CE + 1.0 * global_coral + 0.1 * cpt` | `global_coral + cpt` | `lambda_coral=1.0, lambda_cpt=0.1` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e04_globalcoral_cpt_lc1e0_lcpt1e-1_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e04_globalcoral_cpt_lc1e0_lcpt1e-1_aug3seg8_bs72_fixedseed` | TODO |  |  |  |
| E05 | SCLDGN 风格映射版主对照 | `L = CE + 1.0 * global_coral + 0.1 * cpt + 0.01 * sep` | `global_coral + cpt + sep` | `lambda_coral=1.0, lambda_cpt=0.1, lambda_sep=0.01` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e05_scldgnmapped_lc1e0_lcpt1e-1_lsep1e-2_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e05_scldgnmapped_lc1e0_lcpt1e-1_lsep1e-2_aug3seg8_bs72_fixedseed` | TODO |  |  |  |
| E06 | 在 SCLDGN 映射版上单独增加 ccoral | `L = CE + 1.0 * (global_coral + ccoral) + 0.1 * cpt + 0.01 * sep` | `global_coral + ccoral + cpt + sep` | `lambda_coral=1.0, lambda_cpt=0.1, lambda_sep=0.01` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e06_add_ccoral_lc1e0_lcpt1e-1_lsep1e-2_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e06_add_ccoral_lc1e0_lcpt1e-1_lsep1e-2_aug3seg8_bs72_fixedseed` | TODO |  |  |  |
| E07 | full proto 版本，检查 ef 是否进一步提升 | `L = CE + 1.0 * (global_coral + ccoral) + 0.1 * cpt + 0.01 * sep + 1e-4 * ef` | `global_coral + ccoral + cpt + sep + ef` | `lambda_coral=1.0, lambda_cpt=0.1, lambda_sep=0.01, lambda_ef=0.0001` | `fixed(966 + subject_seeds)` | `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e07_fullproto_add_ef_lc1e0_lcpt1e-1_lsep1e-2_lef1e-4_100ep.yaml` | `results/A/CTNetTSA2AxisAsym/LOSO100ep/e07_fullproto_lc1e0_lcpt1e-1_lsep1e-2_lef1e-4_aug3seg8_bs72_fixedseed` | TODO |  |  |  |


## Run Command Template
```bash
cd /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline

/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py   --config /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/<config_name>.yaml   --gpu1_id 0   --gpu1_capacity 3   --gpu2_id 1   --gpu2_capacity 6   --out_dir /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results/A/CTNetTSA2AxisAsym/LOSO100ep/<run_name>
```

## Suggested Smoke Checks
- First smoke: `E01`, `E01b`, `E03`, `E05`, `E07` with `--subject 0`
- Then run full 9-subject LOSO in the same output root.
