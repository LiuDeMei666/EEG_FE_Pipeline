# Training Commands

Project root:
`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline`

Python:
`/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python`

## Dataset A mainline

Default config:
`configs/dataset_A.yaml`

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
  --gpu1_id 0 \
  --gpu1_capacity 3 \
  --gpu2_id 1 \
  --gpu2_capacity 6 \
  --out_dir results/A/CTNetTSA2AxisAsym/LOSO/<run_name>
```

## Dataset B mainline

Default config:
`configs/dataset_B.yaml`

Single subject:
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_B.yaml \
  --subject 0 \
  --gpu 0
```

Parallel subject-dependent:
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_B.yaml \
  --gpu1_id 0 \
  --gpu1_capacity 3 \
  --gpu2_id 1 \
  --gpu2_capacity 6 \
  --out_dir results/B/CTNetTSA2AxisAsym/subject_dependent/<run_name>
```

## Experimental methods

Prototype losses, legacy CORAL/DANN, and two-stage refit are not maintained on `main`.
Use branch `codex/archive-experimental-stack` if you need those training paths.
