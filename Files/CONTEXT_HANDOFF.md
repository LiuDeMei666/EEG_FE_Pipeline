# CTNet_Pipeline handoff

## Project root
- `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline`
- Python: `/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python`

## Branch policy
- `main`: pure-model baseline framework
- `codex/archive-experimental-stack`: archived proto/coral/dann/two-stage stack

If a requested experiment depends on prototype losses, legacy CORAL/DANN, or two-stage refit, switch to `codex/archive-experimental-stack` or start a new experimental branch from there.

## Mainline models on `main`
- `CTNet`
- `CTNetTSA2`
- `CTNetTSA2AxisAsym`

Latest primary model:
- `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/models/ctnet_tsa2_axisasym.py`

Pooling policy is hardcoded in model code:
- `CTNet = 8/8`
- `CTNetTSA2 / CTNetTSA2AxisAsym = 4/8`

## Mainline configs
- `configs/dataset_A.yaml`
  - default: `A + LOSO + CTNetTSA2AxisAsym + baseline`
- `configs/dataset_B.yaml`
  - default: `B + subject_dependent + CTNetTSA2AxisAsym + baseline`

## Training entry points
Single subject:
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config <config> \
  --subject <0-based subject> \
  --gpu <gpu id> \
  --out_dir <result dir>
```

Parallel:
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config <config> \
  --gpu1_id 0 --gpu1_capacity <n1> \
  --gpu2_id 1 --gpu2_capacity <n2> \
  --out_dir <result dir>
```

## Output structure
- root results dir: `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results`
- run output keeps:
  - `logs/`
  - `models/`
  - `predictions/`
  - `curves/`
  - `metrics/`
  - `summary/`
  - `tsne/`
  - `meta/config_used.yaml`

## Mainline scope reminder
`main` is for model-only comparison. It does not maintain:
- ProtoCORAL-DG
- legacy CORAL / DANN
- two-stage refit
- dedicated loss-ablation configs under `configs2aloso/`
