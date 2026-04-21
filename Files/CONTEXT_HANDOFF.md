# 上下文迁移文档（CTNet Pipeline）

本文档用于在**新上下文 / 新对话**中快速接手当前实验框架，避免反复消耗历史 token。内容只保留当前仍然有价值的信息；已经明确弃用的路线只做简短记录，不再作为可选主线。

---

## 1. 快速接手

### 远端连接
- SSH：`ssh -p 2222 quanyj@10.154.192.240`
- 项目目录：`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline`
- Python 环境：`/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python`
- Dataset A 主线配置：`configs/dataset_A_axisasym_subject_dependent.yaml`
- Dataset A ProtoCORAL-DG 配置：`configs/dataset_A_proto_coral_dg.yaml`
- Dataset A AxisAsym + ProtoCORAL-DG 配置：`configs/dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml`

### 最小可用命令
进入项目：
```bash
ssh -p 2222 quanyj@10.154.192.240
cd /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline
```

最小训练模板：
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config <配置文件> \
  --subject <编号> \
  --gpu <GPU编号> \
  --out_dir <结果目录>
```

并行运行模板：
```bash
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config <配置文件> \
  --model <模型名> \
  --gpu1_id 0 --gpu1_capacity <数量> \
  --gpu2_id 1 --gpu2_capacity <数量> \
  --out_dir <结果目录>
```

### 结果与记录
- 结果目录根：`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/results`
- 新正式实验的推荐目录模式：`results/{dataset_type}/{model_name}/{evaluate_mode}/r1_<variant>_<YYYYMMDD>_<epochs>ep_<seedtag>_<augtag>_<gpuplan>`
- failed routes 归档根：`results/_archived_failed_routes/{dataset_type}/{model_name}/...`
- 历史旧模型归档根：`results/_archived_legacy_models/{dataset_type}/{model_name}/...`
- Dataset A 当前激活根目录只保留：`CTNet`、`CTNetTSA2`、`CTNetTSA2AxisAsym`
- 数据集协议文档：`/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/DATASET_PROTOCOLS.md`
- Notion 实验记录主页：[CTNet 模型改动实验](https://www.notion.so/33af1139ee52810fbde2cda071ae092f)
  - 作用：记录主线模型改动、关键正结果、重要负结果结论

---

## 2. 当前框架状态

### 当前保留并重点关注的模型线
- `CTNet`
- `CTNetTSA2`
- `CTNetTSA2AxisAsym`

### 方法层状态
- `ProtoCORAL-DG` 已按“wrapper + existing trainer/dataloader”方式接入
- 正式 LOSO 示例配置：`configs/dataset_A_proto_coral_dg.yaml`
- 正式 AxisAsym + `subject_dependent` 示例配置：`configs/dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml`
- 在非多域协议下，domain-alignment 项会安全退化为零，不会导致训练崩溃

### `CTNetTSA2` 当前定义
当前 `CTNetTSA2` 已经清理成纯净版本：
- 无 Transformer
- 无 positional encoding
- 纯 CNN backbone + gate + flatten classifier
- 当前主线配置常写作：`CTNetTSA2 + pool4_8`

### 模块命名口径
- gate 模块名暂定：`AxisGate`
- `AxisAsym`：当前 `TSA2` 主线升级版，核心思想是**半球不对称空间分支**

### 当前明确不再保留的路线
- 已证伪或已弃用的小变体不再保留在当前代码框架中
- 新上下文默认只关注当前主线模型与仍在维护的数据协议

---

## 3. 当前最重要实验结论

### Dataset A / subject_dependent 主线
- `CTNetTSA2 + pool4_8 / 1000ep = 83.22`
- `CTNetTSA2AxisAsym + pool4_8 = 83.75`
- `AxisAsym` 当前正式主线配置：`configs/dataset_A_axisasym_subject_dependent.yaml`
- 注：产出 `83.75` 的历史结果目录名保留 `1000ep` 标签，但 `meta/config_used.yaml` 实际使用 `training.epochs: 2000`
- 结论：`AxisAsym` 是当前 `TSA2` 主线升级版

### 当前最优主线升级版
- 模型：`CTNetTSA2AxisAsym`
- 数据：`Dataset A`
- 协议：`subject_dependent`
- 训练：`2000ep` 上限 + 固定 `subject_seeds`
- 正式配置：`configs/dataset_A_axisasym_subject_dependent.yaml`
- 历史最佳结果目录：`results/A/CTNetTSA2AxisAsym/subject_dependent/axisasym_20260414_1000ep_gpu0x3_gpu1x2`
- 目录名说明：保留了 `1000ep` 旧标签，但以 `meta/config_used.yaml` 为准
- 相对 `CTNetTSA2 = 83.22`，提升 `+0.53`
- 相对原版 `CTNet attention = 82.60`，提升 `+1.15`

### 为什么 `AxisAsym` 有效
- `AxisAsym` 借鉴 TSception 的 asymmetric spatial learning 思路
- 它不是先把相邻电极混掉，而是：
  - 保留原始 global spatial branch
  - 额外补一个轻量 hemispheric asymmetry residual branch
- 对 BCIC2a 这种 MI 任务，更关键的是**左右半球差异与对照关系**，而不是简单几何邻近

### `UNet` 线的结论
- 有过阶段性正收益，但不是当前主线
- 当前更像任务驱动前端变换，不是已证明有效的通用去噪主线
- 当前不建议再作为主攻方向

### 不要重复踩坑
- `GAP / token_pool` 头
- 直接替换 `temporal_refine`
- 固定几何邻近硬混合

---

## 4. 数据集协议总览

### Dataset A
- 路径：项目原始 A 数据目录（已有既定 loader）
- 当前主协议：`subject_dependent`
- 主线模型：`CTNetTSA2 / CTNetTSA2AxisAsym`
- 通道 / 类别：22 通道 / 4 类 MI
- trial 长度：1000 点
- 种子策略：通常用固定 `subject_seeds` 做主线对比
- 增强：沿用原 MI 增强逻辑
- 状态：已长期跑通

### Dataset B
- 路径：项目原始 B 数据目录（已有既定 loader）
- 当前主协议：`subject_dependent` 与 `LOSO`
- 通道 / 类别：3 通道 / 2 类
- trial 长度：1000 点
- 种子策略：支持固定 `subject_seeds` 或随机 jitter；当前新数据默认随机，但老主线常用固定口径
- 状态：已跑通

### HGD
- 原始数据路径：`/home/quanyj/LIUDEMEI/data/raw/high-gamma-dataset`
- 缓存目录：`/home/quanyj/LIUDEMEI/data/raw/high-gamma-dataset/processed_hgd_v1_250hz_4s`
- 受试者：14
- 通道：128 EEG
- 原采样率：500 Hz，当前缓存重采样到 250 Hz
- trial：4 s，对应 1000 点
- 类别：4 类（left / right / feet / rest）
- 当前协议：按官方 train/test split 的受试内实验线
- 种子策略：默认随机 seed
- 状态：数据缓存已打通，训练链可用

### PhysionetMI
- 原始数据路径：`/home/quanyj/LIUDEMEI/data/raw/eegmmidb`
- 缓存目录：`/home/quanyj/LIUDEMEI/data/raw/eegmmidb/processed_physionetmi_v1_160hz_3s`
- 受试者：109
- 通道：64
- 采样率：160 Hz
- trial：3.0 s，对应 480 点
- 类别：5 类（left_hand / right_hand / feet / hands / rest）
- 当前协议：`WithinSession`
  - `5-fold StratifiedKFold`
  - 1 fold 做 test，剩余 source 再切 train / validation
- 种子策略：默认 `random_seed_mode: random`
- 增强：当前框架默认可用，但是否有效需要单独验证
- 状态：已跑通正式训练

### Sleep-EDFx（当前主用 Sleep-EDF-78）
- 原始数据路径：`/home/quanyj/LIUDEMEI/data/raw/sleep-edfx`
- 缓存目录：`/home/quanyj/LIUDEMEI/data/raw/sleep-edfx/processed_sleepedfx_v1_fpzcz_30s_100hz_5cls`
- 当前目标协议：`Sleep-EDF-78`
- 受试者：78
- 通道：单通道 `EEG Fpz-Cz`
- 采样率：100 Hz
- epoch：30 s，对应 3000 点
- 类别：5 类（W / N1 / N2 / N3 / REM）
- 预处理：
  - `N3 + N4 -> N3`
  - 删除 MOVEMENT 和 UNKNOWN
- 当前协议：`10-fold subject-wise CV`
  - held-out fold 做 test
  - 从剩余 train-pool 中抽 `7` 个 subjects 做 validation
- 种子策略：默认 `random_seed_mode: random`
- 增强：关闭（`n_aug = 0`, `n_seg = 1`）
- 原因：MI 风格 segment-reconstruction augmentation 不适合睡眠分期主线
- 状态：已跑通正式训练

### SleepEDF20
- 只保留为历史过渡说明
- 不再作为当前主协议使用
- 如果新上下文看到相关旧记录，默认按“已放弃的过渡协议”理解即可

---

## 5. 远端运行与排障约定

### 常用命令
查看日志：
```bash
tail -f <结果目录>/logs/subject_0_run.log
```

查看 `tmux`：
```bash
tmux ls
tmux attach -t <session_name> -r
```

查看显存：
```bash
nvidia-smi
```

### 种子口径
- 老主线对比实验：常用固定 `subject_seeds`
- 新数据集（PhysionetMI / Sleep-EDFx / HGD）：默认 `random_seed_mode: random`
- 不要再默认使用固定 `966`

### 哪些数据集建议关闭增强
- `Sleep-EDFx`：建议关闭增强
- `PhysionetMI`：是否增强需要单独做消融，不应直接照搬 A/B 的 MI 增强结论
- `Dataset A/B`：沿用原框架增强逻辑即可

### 性能瓶颈经验
- `Sleep-EDFx / PhysionetMI`：瓶颈更偏 CPU / IO / 数据装载，不是 GPU
- 所以并发数不能只按显存算，过高 worker 可能导致数据准备拖慢整体效率

---

## 6. Notion 协同规则

### 当前实验记录主页面
- 页面：`CTNet 模型改动实验`
- 链接：[https://www.notion.so/33af1139ee52810fbde2cda071ae092f](https://www.notion.so/33af1139ee52810fbde2cda071ae092f)

### 哪些结果值得写入 Notion
优先写入：
- 主线正结果
- 明确改变主线判断的重要负结果
- 新数据集正式协议与正式实验结果

不建议细写：
- 一次性的 `1ep` 冒烟
- 已明确弃用后又重复失败的小变体

### 当前 Notion 已写入的重点
- `CTNetTSA2` 主线整理版
- `AxisAsym` 作为当前 `TSA2` 升级版

---

## 7. 当前真正需要延续的模型线

新上下文默认只需要延续这三条：
- `CTNet`
- `CTNetTSA2`
- `CTNetTSA2AxisAsym`

其它历史路线如果没有明确新证据，不建议继续投入。

---

## 8. 最短结论版（给新上下文先读）

如果只看 30 秒：
- 当前主线模型已经从 `CTNetTSA2` 升级到 `CTNetTSA2AxisAsym`
- 最关键结果：
  - `CTNetTSA2 / Dataset A / subject_dependent / 1000ep = 83.22`
  - `CTNetTSA2AxisAsym / Dataset A / subject_dependent / 1000ep = 83.75`
- `AxisAsym` 的核心思想：在原始 `TSA2` 主干上增加一个轻量的左右半球不对称空间残差分支
- 新数据集当前重点是：
  - `PhysionetMI`：WithinSession 5-fold
  - `Sleep-EDFx`：Sleep-EDF-78，10-fold subject-wise CV，每折 7 个 validation subjects
- 新数据集默认随机 seed，不再默认固定 `966`
