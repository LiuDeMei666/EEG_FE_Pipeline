# Training Commands

Project root:
`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline`

Python:
`/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python`

## 1. Go to project

```bash
cd /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline
```

## 1.1 Round-1 result directory convention

Recommended formal result root:

```bash
results/{dataset_type}/{model_name}/{evaluate_mode}/{run_name}
```

Recommended `run_name` template:

```text
r1_<variant>_<YYYYMMDD>_<epochs>ep_<seedtag>_<augtag>_<gpuplan>
```

Recommended tags:
- `variant`: `baseline`, `axisasym`, `proto`, `ea`, `ra`, `coral`, `dann`
- `seedtag`: `fixedseed`, `randseed`, `seededfrom_<reference>`
- `augtag`: `aug3seg8`, `aug1seg8`, `noaug`
- `gpuplan`: `gpu0x3_gpu1x2`, `gpu1x9`

Examples:
- `r1_axisasym_20260416_2000ep_fixedseed_aug3seg8_gpu0x3_gpu1x2`
- `r1_proto_axisasym_20260416_2000ep_fixedseed_aug3seg8_gpu0x3_gpu1x2`

Archived failed-route results:

```text
results/_archived_failed_routes/{dataset_type}/{model_name}/...
```

Archived legacy-model results (kept only for historical comparison):

```text
results/_archived_legacy_models/{dataset_type}/{model_name}/...
```

Notes:
- Removed failed routes such as `Ghost*`, `IGCV3`, `AxisGeo`, and `RefineDelta` should no longer appear under active result roots like `results/A/`.
- Historical but no-longer-maintained families such as `CTNetTSA`, `CTNetTSA3`, `MSCFormer`, `TCANet`, and `EEGUNet*` are also moved out of active roots.
- For Dataset A, the active root should now only expose `CTNet`, `CTNetTSA2`, and `CTNetTSA2AxisAsym`.
- Keep all new formal runs under the active model roots only.

## 2. Baseline CTNet

Use config with:

```yaml
preprocessing:
  use_ea: false
  ea_mode: "per_fold"
  use_ea_cache: true
  ea_cache_dir: ""
```

Single subject:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_A.yaml \
  --subject 0 \
  --gpu 0
```

Parallel LOSO:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_A.yaml \
  --gpu1_capacity 4 \
  --gpu2_capacity 5
```

### Current Dataset A mainline (AxisAsym)

Formal mainline config:
`configs/dataset_A_axisasym_subject_dependent.yaml`

Single subject:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_A_axisasym_subject_dependent.yaml \
  --subject 0 \
  --gpu 0
```

Parallel subject-dependent run:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_A_axisasym_subject_dependent.yaml \
  --gpu1_capacity 3 \
  --gpu2_capacity 2 \
  --out_dir results/A/CTNetTSA2AxisAsym/subject_dependent/<run_name>
```

Notes:
- This file is formalized from `results/A/CTNetTSA2AxisAsym/subject_dependent/axisasym_20260414_1000ep_gpu0x3_gpu1x2/meta/config_used.yaml`.
- The historical result directory still contains `1000ep` in its name, but the saved config snapshot uses `epochs: 2000`.

### Dataset A ProtoCORAL-DG (CTNet / LOSO)

Formal ProtoCORAL-DG example config:
`configs/dataset_A_proto_coral_dg.yaml`

Single subject:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_A_proto_coral_dg.yaml \
  --subject 0 \
  --gpu 0 \
  --out_dir results/A/CTNet/LOSO/r1_proto_20260416_1000ep_fixedseed_aug3seg8_gpu0x1
```

Parallel LOSO:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_A_proto_coral_dg.yaml \
  --gpu1_capacity 4 \
  --gpu2_capacity 5 \
  --out_dir results/A/CTNet/LOSO/r1_proto_20260416_1000ep_fixedseed_aug3seg8_gpu0x4_gpu1x5
```

### Dataset A ProtoCORAL-DG (AxisAsym + subject_dependent)

Formal AxisAsym ProtoCORAL-DG example config:
`configs/dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml`

Single subject:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml \
  --subject 0 \
  --gpu 0 \
  --out_dir results/A/CTNetTSA2AxisAsym/subject_dependent/r1_proto_axisasym_20260416_2000ep_fixedseed_aug3seg8_gpu0x1
```

Parallel subject-dependent run:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml \
  --gpu1_capacity 3 \
  --gpu2_capacity 2 \
  --out_dir results/A/CTNetTSA2AxisAsym/subject_dependent/r1_proto_axisasym_20260416_2000ep_fixedseed_aug3seg8_gpu0x3_gpu1x2
```

Notes:
- This config keeps the current AxisAsym `pool4_8` mainline and adds ProtoCORAL-DG as a method layer.
- In `subject_dependent`, the loader provides a synthetic single domain id, so `global_coral` / `ccoral` remain interface-compatible but naturally reduce to zero unless valid multi-domain pairs exist.

## 3. Precompute EA cache

Default cache location for dataset A:
`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/datasets/ea_cache/A_mymat_a`

Generate EA cache once:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python preprocessing/precompute_ea_cache.py \
  --dataset_type A \
  --data_dir /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/datasets/mymat_a
```

Custom cache location:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python preprocessing/precompute_ea_cache.py \
  --dataset_type A \
  --data_dir /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/datasets/mymat_a \
  --cache_dir /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/datasets/ea_cache/custom_A
```

## 4. EA + CTNet

Use config with:

```yaml
preprocessing:
  use_ea: true
  ea_mode: "per_fold"
  use_ea_cache: true
  ea_cache_dir: ""
```

If the cache exists, training will load it directly.
If the cache does not exist, training will still compute EA online.

Single subject:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config /tmp/dataset_A_ea_ctnet.yaml \
  --subject 0 \
  --gpu 0
```

Parallel LOSO:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config /tmp/dataset_A_ea_ctnet.yaml \
  --gpu1_capacity 4 \
  --gpu2_capacity 5
```

Specify result directory explicitly:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config /tmp/dataset_A_ea_ctnet.yaml \
  --gpu1_capacity 4 \
  --gpu2_capacity 5 \
  --out_dir /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results/A/CTNet/LOSO-no/EA_manual_run
```

## 5. Recommended tmux workflow

Start a session:

```bash
tmux new -s ctnet_run
```

Run training inside tmux:

```bash
cd /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config /tmp/dataset_A_ea_ctnet.yaml \
  --gpu1_capacity 4 \
  --gpu2_capacity 5
```

Detach without stopping training:

```bash
Ctrl-b d
```

Re-attach later:

```bash
tmux attach -t ctnet_run
```

Read-only attach:

```bash
tmux attach -t ctnet_run -r
```

List sessions:

```bash
tmux ls
```

## 6. Useful monitoring commands

Check logs:

```bash
tail -f launcher.log
tail -f subject_0_run.log
```

Check processes:

```bash
ps -fu quanyj | grep -E 'run_parallel.py|train.py' | grep -v grep
```

Check GPU:

```bash
nvidia-smi
```

## 7. PhysionetMI AxisAsym route

Config:
`configs/dataset_PhysionetMI_axisasym_withinsession.yaml`

Single subject / single fold:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_PhysionetMI_axisasym_withinsession.yaml \
  --subject 0 \
  --gpu 0
```

Parallel run:

```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_PhysionetMI_axisasym_withinsession.yaml \
  --gpu1_capacity 4 \
  --gpu2_capacity 5
```

Notes:
- Protocol stays `WithinSession` with `within_session_fold_id` controlled in the config.
- The asymmetry branch uses a 64-channel hemispheric layout matched to the cached PhysionetMI channel order.

## 8. Current formal EA run

Current tmux session:
`ea_ctnet_A_formal`

Current result directory:
`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results/A/CTNet/LOSO-no/EA_20260330_formal_4_5`
