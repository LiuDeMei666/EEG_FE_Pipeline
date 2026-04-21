# CTNet_Pipeline

Pure-model EEG classification framework centered on CTNet-style backbones.

## Main branch scope

`main` is the clean baseline branch. It keeps:
- `CTNet`
- `CTNetTSA2`
- `CTNetTSA2AxisAsym`
- standard training / evaluation / parallel dispatch
- confusion matrix summary and automatic t-SNE rendering
- EA / RA / band-pass preprocessing

`main` does not keep experimental training-method stacks such as ProtoCORAL-DG, legacy CORAL/DANN, or two-stage refit.
Those are preserved on branch `codex/archive-experimental-stack`.

## Current mainline model

Primary model on `main`:
- `/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/models/ctnet_tsa2_axisasym.py`

Hardcoded pooling policy:
- `CTNet`: `8 / 8`
- TSA-family (`CTNetTSA2`, `CTNetTSA2AxisAsym`): `4 / 8`

## Directory summary

```text
CTNet_Pipeline/
├── Files/
├── analysis/
├── configs/
├── data/
├── models/
├── preprocessing/
├── tta/
├── train.py
├── trainer.py
├── eval.py
├── eval_online_tta.py
├── run_parallel.py
└── utils.py
```

Ignored from git:
- `results/`
- `datasets/`
- model checkpoints and caches

## Default configs

- `configs/dataset_A.yaml`
  - default: `Dataset A + LOSO + CTNetTSA2AxisAsym + baseline`
- `configs/dataset_B.yaml`
  - default: `Dataset B + subject_dependent + CTNetTSA2AxisAsym + baseline`

## Quick start

Project root:
`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline`

Python:
`/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python`

Single subject:
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_A.yaml \
  --subject 0 \
  --gpu 0
```

Parallel run:
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_A.yaml \
  --gpu1_capacity 3 \
  --gpu2_capacity 6
```

## Git workflow

Recommended branch policy:
- `main`: stable pure-model framework
- `codex/archive-experimental-stack`: archived experimental methods
- `codex/exp-*`: new experiments
- `codex/clean-*`: cleanup / restructuring

Do not duplicate the whole project directory for experiments. Create a branch from `main` instead.
