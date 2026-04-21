# CTNet_Pipeline

> **EEG Classification Experiment Framework**
>
> A modular, configuration-driven pipeline centered on CTNet-style backbones, currently supporting BCI IV-2a/2b as well as newly integrated HGD, PhysionetMI, and Sleep-EDFx protocols, together with signal alignment, domain adaptation, and test-time adaptation.

---

## Table of Contents

1. [项目概述 (Project Overview)](#1-项目概述-project-overview)
2. [目录结构 (Directory Structure)](#2-目录结构-directory-structure)
3. [环境依赖 (Environment & Dependencies)](#3-环境依赖-environment--dependencies)
4. [数据集 (Datasets)](#4-数据集-datasets)
5. [配置系统 (Configuration System)](#5-配置系统-configuration-system)
6. [模型注册表 (Model Registry)](#6-模型注册表-model-registry)
7. [数据流与预处理 (Data Pipeline & Preprocessing)](#7-数据流与预处理-data-pipeline--preprocessing)
8. [训练流程 (Training Pipeline)](#8-训练流程-training-pipeline)
9. [评估与推理 (Evaluation & Inference)](#9-评估与推理-evaluation--inference)
10. [多GPU并行调度 (Multi-GPU Parallel Dispatch)](#10-多GPU并行调度-multi-gpu-parallel-dispatch)
11. [域适应 (Domain Adaptation)](#11-域适应-domain-adaptation)
12. [测试时适应 TTA (Test-Time Adaptation)](#12-测试时适应-tta-test-time-adaptation)
13. [分析工具 (Analysis Tools)](#13-分析工具-analysis-tools)
14. [输出结构 (Output Structure)](#14-输出结构-output-structure)
15. [快速开始 (Quick Start)](#15-快速开始-quick-start)
16. [常用实验命令 (Common Experiment Commands)](#16-常用实验命令-common-experiment-commands)
17. [已知问题与注意事项 (Known Issues & Caveats)](#17-已知问题与注意事项-known-issues--caveats)
18. [如何扩展 (How to Extend)](#18-如何扩展-how-to-extend)
19. [关键设计决策 (Key Design Decisions)](#19-关键设计决策-key-design-decisions)

---

## 1. 项目概述 (Project Overview)

CTNet_Pipeline 起源于 EEG 运动想象 (Motor Imagery, MI) 分类任务, 核心架构基于 **CTNet**。目前框架已经扩展为一个配置驱动的 EEG 实验平台, 除了 BCI IV-2a/2b 外, 也已接通 HGD、PhysionetMI 与 Sleep-EDFx 协议。

### 核心能力

- **当前主线模型**: `CTNet`, `CTNetTSA2`, `CTNetTSA2AxisAsym`（另保留 EEG U-Net 前端实验线, 但不是当前主线）
- **评估模式**: Subject-Dependent / LOSO / WithinSession / SubjectWiseCV
- **已接通数据集**: BCI Competition IV-2a、IV-2b、HGD、PhysionetMI、Sleep-EDFx
- **信号对齐**: Euclidean Alignment (EA) / Riemannian Alignment (RA), 含缓存系统
- **域适应**: Deep CORAL / DANN (Domain-Adversarial Neural Network)
- **方法层扩展**: ProtoCORAL-DG wrapper，可叠加到已有 backbone / trainer / dataloader 流程上
- **测试时适应**: BN Adaptation / Tent (熵最小化)
- **多GPU并行**: 动态任务池调度, 支持不等容量的多GPU配置
- **YAML配置驱动**: 一个配置文件控制整个实验的所有参数
- **标准化结果输出**: CSV 格式的 metrics、训练曲线、预测结果、配置快照
- **文档入口**: `README.md` 面向框架说明, `DATASET_PROTOCOLS.md` 记录新数据协议, `CONTEXT_HANDOFF.md` 用于新上下文快速接手

### 核心论文背景

- **CTNet**: EEGNet-style CNN 提取空间-时间特征 → 位置编码 → Transformer编码器 → 分类头
- **EA/RA**: 通过协方差矩阵白化对齐不同被试的EEG分布
- **Deep CORAL**: 最小化源域和目标域特征的二阶统计量差异
- **DANN**: 通过梯度反转层训练域不变特征
- **Tent**: 在推理阶段通过最小化预测熵来在线适应模型

---

## 2. 目录结构 (Directory Structure)

```
CTNet_Pipeline/
├── configs/                      # YAML 实验配置文件
│   ├── dataset_A.yaml            #   BCI IV-2a 默认 LOSO / CTNet 配置
│   ├── dataset_A_axisasym_subject_dependent.yaml # Dataset A 当前主线配置
│   ├── dataset_A_proto_coral_dg.yaml # Dataset A ProtoCORAL-DG LOSO 示例
│   ├── dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml # Dataset A AxisAsym + ProtoCORAL-DG 示例
│   ├── dataset_B.yaml            #   BCI IV-2b 默认配置
│   ├── dataset_HGD.yaml          #   HGD 默认配置
│   ├── dataset_PhysionetMI.yaml  #   PhysionetMI 默认 CTNetTSA2 配置
│   ├── dataset_PhysionetMI_axisasym_withinsession.yaml # PhysionetMI AxisAsym 训练路线
│   └── dataset_SleepEDFx.yaml    #   Sleep-EDFx 默认配置
│
├── data/                         # 数据加载与预处理核心模块
│   ├── __init__.py
│   ├── loader.py                 #   数据加载器, 核心数据管理
│   ├── ea.py                     #   Euclidean Alignment 实现
│   ├── ra.py                     #   Riemannian Alignment 实现 (依赖 pyriemann)
│   ├── high_gamma.py             #   HGD 数据集接入
│   ├── physionet_mi.py           #   PhysionetMI 数据集接入
│   └── sleep_edfx.py             #   Sleep-EDFx 数据集接入
│
├── datasets/                     # 数据存储目录
│   ├── mymat_a/                  #   BCI IV-2a 的 .mat 文件 (A01T.mat ~ A09E.mat)
│   ├── mymat_b/                  #   BCI IV-2b 的 .mat 文件 (B01T.mat ~ B09E.mat)
│   └── ea_cache/                 #   EA 预计算缓存 (.npz)
│
├── models/                       # 模型定义
│   ├── __init__.py               #   模型注册表 & build_model() 工厂函数
│   ├── ctnet.py                  #   CTNet 主模型 (EEGTransformer)
│   ├── ctnet_tsa_v2.py           #   CTNetTSA2: 纯 CNN + AxisGate 主线模型
│   ├── ctnet_tsa2_axisasym.py    #   CTNetTSA2AxisAsym: TSA2 主线升级版
│   ├── eeg_unet.py               #   EEG U-Net 去噪前端
│   ├── heads.py                  #   通用分类头
│   ├── patch_embedding.py        #   EEGNet-style CNN 特征提取 (PatchEmbeddingCNN)
│   └── transformer.py            #   TransformerEncoder, MHA, FFN, PositionalEncoding
│
├── losses/                       # 损失函数
│   ├── __init__.py
│   ├── coral.py                  #   Deep CORAL 损失 (含 pairwise source-source)
│   └── dann.py                   #   GRL (梯度反转层) + DomainClassifier
│
├── tta/                          # 测试时适应 (Test-Time Adaptation)
│   ├── __init__.py
│   ├── bn_adapt.py               #   BatchNorm 在线统计更新
│   └── tent.py                   #   Tent: 熵最小化 TTA
│
├── preprocessing/                # 预处理工具脚本
│   └── precompute_ea_cache.py    #   EA 缓存预计算 CLI 工具
│
├── analysis/                     # 分析可视化工具
│   └── plot_tsne_from_run.py     #   从运行目录生成 t-SNE 图 (2D + 3D)
│
├── results/                      # 实验结果输出 (自动创建)
│   ├── A/                        #   Dataset A 的结果
│   │   ├── CTNet/                #     按模型名分组
│   │   │   └── LOSO/             #       按评估模式分组
│   │   │       └── 20260407_*/   #         按时间戳命名的具体运行
│   │   ├── CTNetTSA2/
│   │   ├── CTNetTSA2AxisAsym/
│   │   └── ...
│   ├── B/
│   ├── HGD/
│   ├── PhysionetMI/
│   └── SleepEDFx/
│
├── train.py                      # 单被试训练入口
├── trainer.py                    # ExP 训练器类 (核心训练循环, 585行)
├── eval.py                       # 离线评估脚本
├── eval_online_tta.py            # 在线 TTA 评估脚本
├── run_parallel.py               # 多GPU并行调度器
├── utils.py                      # 工具函数 (metrics计算)
├── TRAINING_COMMANDS.md          # 训练命令速查
├── DATASET_PROTOCOLS.md          # 新数据集测试协议
├── CONTEXT_HANDOFF.md            # 新上下文快速接手手册
└── README.md                     # 本文件
```

---

## 3. 环境依赖 (Environment & Dependencies)

### Python 环境

```
路径: /home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python
Conda 环境名: EEG_M
```

### 核心依赖

| 包名 | 用途 |
|------|------|
| `torch` | 深度学习框架, GPU训练 |
| `numpy` | 数组操作, 数据处理 |
| `scipy` | .mat文件加载 (`scipy.io.loadmat`), 带通滤波 (`scipy.signal`) |
| `pandas` | CSV结果输出与汇总 |
| `scikit-learn` | 评估指标 (accuracy, kappa, F1...), t-SNE |
| `einops` | 张量维度重排 (模型中的 Rearrange 操作) |
| `pyriemann` | Riemannian几何操作 (RA对齐) — `mean_riemann`, `invsqrtm` |
| `pyyaml` | YAML配置文件解析 |
| `matplotlib` | t-SNE可视化绘图 |

### 安装建议

```bash
conda activate EEG_M
pip install torch numpy scipy pandas scikit-learn einops pyriemann pyyaml matplotlib
```

---

## 4. 数据集 (Datasets)

### BCI Competition IV-2a (Dataset A)

| 属性 | 值 |
|------|------|
| EEG通道数 | 22 |
| 类别数 | 4 (左手, 右手, 双脚, 舌头) |
| 被试数 | 9 |
| 每被试trials | 288 (训练) + 288 (测试) = 576 |
| 采样率 | 250 Hz |
| 时间点 | 1000 (4秒窗口) |

### BCI Competition IV-2b (Dataset B)

| 属性 | 值 |
|------|------|
| EEG通道数 | 3 |
| 类别数 | 2 (左手, 右手) |
| 被试数 | 9 |
| 采样率 | 250 Hz |
| 时间点 | 1000 (4秒窗口) |

### 数据格式

每个被试有两个 `.mat` 文件:
- `{A/B}{01-09}T.mat` — 训练会话 (Training session)
- `{A/B}{01-09}E.mat` — 测试/评估会话 (Evaluation session)

每个 .mat 文件包含:
- `data`: `np.float32`, shape `[N_trials, N_channels, 1000]`
- `label`: 类别标签, 1-indexed (1~4 for A, 1~2 for B)

### 数据目录

```
datasets/mymat_a/    # A01T.mat, A01E.mat, A02T.mat, ..., A09E.mat
datasets/mymat_b/    # B01T.mat, B01E.mat, B02T.mat, ..., B09E.mat
```

### 已接通的扩展数据集

以下数据集已接入当前框架, 详细协议请参考 `DATASET_PROTOCOLS.md`：
- `HGD`：128 通道, 4 类 MI, 官方 train/test split
- `PhysionetMI`：64 通道, 5 类, `WithinSession` 5-fold
- `Sleep-EDFx`：单通道 `Fpz-Cz`, 5 类睡眠分期, `Sleep-EDF-78` 10-fold subject-wise CV

---

## 5. 配置系统 (Configuration System)

实验完全由 YAML 配置文件驱动。配置文件位于 `configs/` 目录。

### 配置文件结构 (以 `dataset_A.yaml` 为例)

```yaml
# =================== 数据 ===================
data:
  dir: "/path/to/datasets/mymat_a"    # .mat 文件所在目录
  dataset_type: "A"                    # "A" 或 "B"
  n_subject: 9                         # 被试总数
  evaluate_mode: "LOSO"                # "LOSO" (跨被试) 或 "subject_dependent" (被试内)

# =================== 模型选择 ===================
model_name: "CTNet"    # CTNet | CTNetTSA2 | CTNetTSA2AxisAsym

# =================== CORAL 域适应 ===================
use_coral: false
coral_mode: target_unlabeled    # target_unlabeled | source_source
coral_num_domains: 0            # 0 = 使用全部源域
coral_lambda: 0.05              # CORAL 损失权重
coral_warmup_epochs: 20         # 前 N 个 epoch 线性增大 lambda
target_batch_size: 64           # 目标域每批大小
coral_feature_level: penultimate  # 特征提取层级

# =================== DANN 域对抗 ===================
use_dann: false
dann_mode: source_source        # source_source | source_source_pairwise |
                                # target_unlabeled　| source_target
dann_lambda: 0.05
dann_warmup_epochs: 20
dann_num_domains: 0

# =================== 模型超参数 ===================
model:
  emb_dim: 16                    # Transformer embedding 维度
  heads: 2                       # Multi-Head Attention 头数
  depth: 6                       # Transformer 编码器层数
  eegnet1_f1: 8                  # 第一层 temporal conv 的滤波器数
  eegnet1_kernel_size: 64        # 第一层 temporal conv 的核大小
  eegnet1_d: 2                   # Depthwise conv 的深度乘子 (f2 = D * f1)
  eegnet1_pool_size1: 8          # 第一次 AvgPool 大小
  eegnet1_pool_size2: 8          # 第二次 AvgPool 大小
  eegnet1_dropout_rate: auto     # "auto" = LOSO时0.25, 非LOSO时0.5
  flatten_eegnet1: 240           # CNN输出展平后的特征维度 (关键!)
  # --- CTNetTSA2 / CTNetTSA2AxisAsym 专属 ---
  tsa_reduction: 4
  tsa_time_kernel_v2: 9
  tsa_gate_scale: 0.5
  asym_branch_scale: 0.15

# =================== 预处理 ===================
preprocessing:
  use_ea: false                  # 是否使用 Euclidean Alignment
  ea_mode: "per_fold"            # EA 对齐模式 (仅支持 per_fold)
  use_ea_cache: true             # 是否使用/保存 EA 缓存
  ea_cache_dir: ""               # 自定义缓存路径, 空则自动生成
  use_ra: false                  # 是否使用 Riemannian Alignment
  ra_mode: "per_fold"
  use_ra_cache: true
  ra_cache_dir: ""
  ra_max_iter: 50                # Riemannian mean 迭代次数
  ra_tol: 1.0e-6                 # Riemannian mean 收敛阈值
  # --- 以下为可选的带通滤波参数 (需在代码中设置 use_bandpass_filter: true) ---
  # use_bandpass_filter: false
  # bandpass_low_hz: 4.0
  # bandpass_high_hz: 40.0
  # sampling_rate: 250
  # bandpass_order: 5
  # bandpass_filter_type: butter   # butter | cheby2
  # bandpass_filt_mode: filtfilt   # filtfilt | filter

# =================== 训练 ===================
training:
  epochs: 1000                   # 总训练 epoch 数
  batch_size: 72                 # 训练批大小
  learning_rate: 0.001           # Adam 学习率
  validate_ratio: 0.3            # 训练集中划分给验证集的比例
  n_aug: 3                       # S&R 数据增强的增强倍数
  n_seg: 8                       # S&R 增强的分段数

# =================== TTA (测试时适应) ===================
tta:
  enabled: false                 # 是否启用 TTA
  method: none                   # none | bn_adapt | tent
  batch_size: 72
  steps_per_batch: 1             # 每批 tent 更新步数
  lr: 1.0e-4                     # tent 学习率
  reset_per_subject: true
  update_scope: bn_affine_only   # 仅更新 BN 仿射参数
```

### flatten_eegnet1 的计算规则

**这是最容易出错的参数**。它必须等于 CNN backbone 的输出展平维度：

```
flatten_eegnet1 = f2 * 1 * (1000 // pool_size1 // pool_size2)
其中 f2 = eegnet1_d * eegnet1_f1

例: f1=8, D=2, pool1=8, pool2=8
    f2 = 2 * 8 = 16
    时间维 = 1000 / 8 / 8 = 15 (取整)
    flatten_eegnet1 = 16 * 15 = 240
```

如果此值不匹配, 训练时会产生维度错误 (RuntimeError: mat1 and mat2 shapes cannot be multiplied)。

---

## 6. 模型注册表 (Model Registry)

所有模型通过 `models/__init__.py` 中的 `MODEL_REGISTRY` 字典注册, 使用 `build_model(model_name, dataset_type, cfg)` 工厂函数构建。

### 模型列表

| 模型名 | 文件 | 描述 |
|--------|------|------|
| `CTNet` | `ctnet.py` | 基线模型: EEGNet-style CNN + Transformer |
| `CTNetTSA2` | `ctnet_tsa_v2.py` | 纯 CNN + AxisGate 主线模型 |
| `CTNetTSA2AxisAsym` | `ctnet_tsa2_axisasym.py` | TSA2 的半球不对称空间升级版 |

### 模型架构详解

#### CTNet (基线)

```
输入: [B, 1, C_eeg, 1000]

CNN Backbone (PatchEmbeddingCNN):
  1. TemporalConv: Conv2d(1, f1, [1, kernel_size]) + BN
  2. SpatialConv: Conv2d(f1, f2, [C_eeg, 1], groups=f1) + BN + ELU + AvgPool(1, pool1) + Dropout
  3. TemporalRefine: Conv2d(f2, f2, [1, 16]) + BN + ELU + AvgPool(1, pool2) + Dropout
  4. Projection: Rearrange → [B, T_tokens, f2]

Transformer:
  5. PositionalEncoding (可学习)
  6. TransformerEncoder (depth 层 × [MHA + FFN], 残差 + LayerNorm)
  7. 残差连接: output = cnn_out + transformer_out

Classifier:
  8. Flatten → [B, flatten_eegnet1]
  9. Dropout(0.5) + Linear(flatten_eegnet1, n_classes)
```

#### CTNetTSA2 变体

当前保留的 TSA 主线是 `CTNetTSA2`:

- 在 CNN backbone 末端插入 `AxisGate` 风格的轻量时间-通道残差门控
- 仅保留 channel + temporal 两路门控
- 残差形式: `x + scale * x * gate`
- 当前实现已去除 Transformer 和 positional encoding, 是纯 CNN + gate + classifier 结构

#### CTNetTSA2AxisAsym

当前主线升级版 `CTNetTSA2AxisAsym`:
- 保留原始 temporal stem、global spatial filtering 与 `pool4_8` 主路径
- 额外加入一个轻量的 hemispheric asymmetry spatial residual branch
- 借鉴 TSception 的 asymmetric spatial learning 思路, 当前是 `TSA2` 主线升级版

> 注：代码中仍可能保留若干历史实验变体的 builder 以便回放旧结果，但它们不再是 README 推荐路线。

### 所有模型的统一接口

```python
# 前向传播
logits = model(x)                                    # 返回 (token_features, logits)
out = model(x, return_features=True)                  # 返回 dict
# out['logits']:  [B, n_classes]
# out['features']: [B, flatten_eegnet1]    — 用于域适应的特征
# out['token_features']: [B, T, emb_dim]   — 用于可视化
```

---

## 7. 数据流与预处理 (Data Pipeline & Preprocessing)

### 数据加载流程

```
           ┌──────────────────────────────────────┐
           │  .mat 文件 (datasets/mymat_a/)        │
           │  data: [N, C, 1000]  label: [N, 1]   │
           └──────────┬───────────────────────────┘
                      │
              ┌───────▼────────┐
              │ evaluate_mode? │
              └──┬────────┬────┘
         LOSO   │        │  subject_dependent
                │        │
    ┌───────────▼──┐  ┌──▼──────────────┐
    │ 其他8个被试   │  │ 同一被试的       │
    │ 训练+测试合并 │  │ T → train       │
    │ 作为 source  │  │ E → test        │
    └──────┬───────┘  └──┬──────────────┘
           │             │
    ┌──────▼─────────────▼──────┐
    │ 可选: 带通滤波 (bandpass)   │
    │ 可选: EA 对齐 (per-subject)│
    │ 可选: RA 对齐 (per-subject)│
    │ EA 和 RA 互斥, 不能同时开启│
    └──────────┬────────────────┘
               │
    ┌──────────▼────────────────┐
    │ 添加通道维度: [N,C,T] →   │
    │ [N, 1, C, T] (4D for CNN) │
    └──────────┬────────────────┘
               │
    ┌──────────▼────────────────┐
    │ 用源数据的 mean/std 归一化  │
    │ 目标数据也用源数据的统计量  │
    └──────────┬────────────────┘
               │
    ┌──────────▼────────────────┐
    │ 随机打乱 source_data      │
    │ 按 validate_ratio 分割:   │
    │   source[:split] → train  │
    │   source[split:] → val    │
    └──────────┬────────────────┘
               │
    ┌──────────▼─────────────────────┐
    │ 构建 DataLoader:               │
    │  - train_loader (shuffle=True) │
    │  - val_loader                  │
    │  - test_loader                 │
    │  - target_unlabeled_loader     │
    │    (仅 CORAL/DANN 模式)         │
    └────────────────────────────────┘
```

### EA/RA 对齐详解

**Euclidean Alignment (EA)**:
1. 对每个被试的所有trials计算算术均值协方差: `R = (1/N) Σ X_i X_i^T`
2. 计算 `R^{-1/2}` (通过特征值分解)
3. 对每个trial: `X_aligned = R^{-1/2} @ X`
4. 在 LOSO 模式下, 每个源被试单独对齐, 目标被试也单独对齐

**Riemannian Alignment (RA)**:
1. 计算每个trial的正则化协方差矩阵: `C_i = X_i X_i^T / T + εI`
2. 使用 `pyriemann.mean_riemann` 计算 Riemannian 几何均值
3. 使用 `pyriemann.invsqrtm` 计算矩阵逆平方根
4. 与 EA 相同的白化操作

### EA/RA 缓存系统

为避免重复计算, 对齐结果可以缓存到 `.npz` 文件:

```
datasets/ea_cache/{dataset_type}_{dataset_name}_{ea_mode}_{version}/
  subject_01_ea.npz
  subject_02_ea.npz
  ...
```

缓存内容: `X_train, y_train, X_test, y_test, source_ref_covs, target_ref_cov, source_subject_ids`

预计算缓存:
```bash
python preprocessing/precompute_ea_cache.py \
  --dataset_type A \
  --data_dir datasets/mymat_a
```

### S&R 数据增强 (Segmentation & Reassembly)

训练时在线生成增强数据 (`trainer.py: interaug()`):

1. 按类别分组训练数据
2. 对每个类别:
   - 将1000个时间点均分为 `n_seg` 段 (每段 `1000/n_seg` 点)
   - 生成 `n_aug * (batch_size / n_classes)` 个增强样本
   - 每个增强样本的每一段从同类别的随机trial中随机选取
3. 将增强数据与原始batch拼接后一起训练

---

## 8. 训练流程 (Training Pipeline)

### 核心文件: `train.py` + `trainer.py`

#### 训练入口 (`train.py`)

```bash
python train.py --config configs/dataset_A.yaml --subject 0 --gpu 0
```

| 参数 | 说明 |
|------|------|
| `--config` | YAML 配置文件路径 |
| `--subject` | 被试索引 (**0-indexed**, 0~8) |
| `--gpu` | GPU 设备号 |
| `--model` | 覆盖配置中的 model_name |
| `--out_dir` | 指定输出目录 |
| `--epochs_override` | 覆盖训练 epoch 数 (用于快速测试) |

#### 训练循环 (`trainer.py: ExP.train()`)

```python
# 伪代码
for epoch in range(n_epochs):
    model.train()
    for batch in train_loader:
        # 1. 在线 S&R 增强
        aug_data, aug_label = interaug(all_train_data, all_train_label)
        combined_input = cat(batch_data, aug_data)
        combined_label = cat(batch_label, aug_label)

        # 2. 前向传播
        logits, features = model(combined_input, return_features=True)
        ce_loss = CrossEntropy(logits, combined_label)

        # 3. 可选: CORAL 损失
        if use_coral:
            target_batch = next(target_iterator)
            target_features = model(target_batch, return_features=True)['features']
            coral_loss = coral_loss_fn(source_features, target_features)

        # 4. 可选: DANN 损失
        if use_dann:
            domain_loss = dann_loss_fn(features, domain_ids, target_features)

        # 5. 总损失 = CE + λ_coral * CORAL + λ_dann * DANN
        total_loss = ce_loss + coral_lambda * coral_loss + dann_lambda * domain_loss
        total_loss.backward()
        optimizer.step()

    # 验证: 在 val_loader 上计算 CE loss
    val_loss = evaluate_on_val()

    # 模型选择: 保留 val_loss 最小的 epoch
    if val_loss < min_loss:
        save_model()
        best_epoch = epoch

# 加载最佳模型, 在 test_loader 上计算最终精度
model = load(best_model)
test_acc = evaluate_on_test()
```

#### 关键设计点

1. **随机种子**: 每次运行使用 `np.random.randint(2024)` 生成随机种子 — **这意味着每次运行的种子不固定, 不可完全复现**
2. **优化器**: Adam, lr=0.001, betas=(0.5, 0.999) — 注意 beta1=0.5 不是默认的 0.9
3. **模型选择**: 基于**验证集loss**最小化 (非验证集accuracy)
4. **整个模型保存**: `torch.save(model)` 保存整个模型对象 (非 state_dict)
5. **标签偏移**: 原始标签 1-indexed, 训练时减1变为 0-indexed

---

## 9. 评估与推理 (Evaluation & Inference)

### 离线评估 (`eval.py`)

评估一组已训练好的模型:

```bash
python eval.py \
  --config configs/dataset_A.yaml \
  --model_dir results/A/CTNet/LOSO/20260407_*/models \
  --gpu 0
```

- 遍历所有被试, 加载对应 `model_nsub_{N}.pth`
- 对每个被试的测试集进行推理
- 输出每个被试的 `pred_true_subject_{i}.csv`
- 输出汇总 `subject_summary_stats.csv` (含 MEAN 行)

**注意**: `eval.py` 中使用自身的归一化 (target mean/std), 而非训练时的 source mean/std, 这会导致与训练时的评估结果略有不同。

### 在线 TTA 评估 (`eval_online_tta.py`)

支持 test-time adaptation 的评估:

```bash
python eval_online_tta.py \
  --config configs/dataset_A_with_tta.yaml \
  --model_dir results/A/CTNet/LOSO/20260407_*/models \
  --gpu 0
```

- 与训练时相同的数据预处理流程 (使用 `build_fold_dataloaders`)
- 支持 `bn_adapt` 和 `tent` 两种 TTA 方法
- 逐 batch 处理, 记录 batch-wise 精度和适应损失
- 输出 `batchwise_metrics.csv` 追踪适应过程

### 评估指标

| 指标 | 计算方式 |
|------|----------|
| Accuracy | `accuracy_score(y_true, y_pred)` |
| Precision | `precision_score(y_true, y_pred, average='macro')` |
| Recall | `recall_score(y_true, y_pred, average='macro')` |
| F1 | `f1_score(y_true, y_pred, average='macro')` |
| Kappa | `cohen_kappa_score(y_true, y_pred)` |

---

## 10. 多GPU并行调度 (Multi-GPU Parallel Dispatch)

### 调度器 (`run_parallel.py`)

采用**动态任务池**模式, 支持两块GPU的不等容量分配:

```bash
python run_parallel.py \
  --config configs/dataset_A.yaml \
  --gpu1_capacity 3 \       # GPU 0 上同时运行 3 个被试
  --gpu2_capacity 6          # GPU 1 上同时运行 6 个被试
```

#### 工作原理

1. 创建一个 `queue.Queue`, 放入所有待训练的被试 (0~8)
2. 为每块 GPU 创建 N 个 worker 线程
3. 每个 worker 线程:
   - 从队列中取一个被试任务
   - 通过 `subprocess.Popen` 启动独立的 `train.py` 进程
   - 实时监控输出日志, 提取训练指标
   - 完成后标记 `finished_dict`
4. 主线程使用 ANSI 转义序列实时刷新终端, 显示所有被试的状态

#### 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--config` | 配置文件 | `configs/dataset_A.yaml` |
| `--subjects` | 指定被试列表 (0-indexed) | 全部 |
| `--gpu1_capacity` | GPU 1 的并发数 | 3 |
| `--gpu2_capacity` | GPU 2 的并发数 | 6 |
| `--gpu1_id` | GPU 1 设备号 | 0 |
| `--gpu2_id` | GPU 2 设备号 | 1 |
| `--model` | 覆盖 model_name | - |
| `--out_dir` | 使用已有目录追加 | 自动生成 |
| `--epochs_override` | 覆盖 epoch 数 | - |

#### 自动汇总

训练完成后自动:
1. 合并所有被试的 `result_metric_subject_{i}.csv` 为 `subject_summary_stats.csv`
2. 合并所有训练曲线为 `train_history_all.csv`
3. 打印 MEAN accuracy 和 kappa

---

## 11. 域适应 (Domain Adaptation)

### Deep CORAL

**原理**: 最小化源域和目标域特征的协方差矩阵差异

**两种模式**:

| 模式 | 说明 |
|------|------|
| `target_unlabeled` | 对齐**源域**和**目标域无标签数据**的特征 (标准 DA 设置) |
| `source_source` | 对齐**不同源域被试**之间的特征 (需要 domain_ids) |

配置:
```yaml
use_coral: true
coral_mode: target_unlabeled
coral_lambda: 0.05
coral_warmup_epochs: 20     # 前20个epoch线性增大lambda: lambda = min(1, epoch/20) * 0.05
```

**约束**: 仅支持 LOSO 评估模式。

### DANN (Domain-Adversarial Neural Network)

**原理**: 通过梯度反转层使特征提取器学习域不变表示

**四种模式**:

| 模式 | 说明 |
|------|------|
| `source_source` | 多类源域分类 (每个源被试一个域) |
| `source_source_pairwise` | 每次随机选两个源域做二分类 |
| `target_unlabeled` | 源域 vs 目标域无标签数据 二分类 |
| `source_target` | 同 target_unlabeled 的逻辑 |

**约束**:
- 仅支持 LOSO 评估模式
- DANN 目前仅支持 CTNet 模型 (因为需要 `flatten_eegnet1` 来确定域分类器输入维度)
- CORAL + DANN 可以组合, 但仅限于 `target_unlabeled` CORAL + `target_unlabeled/source_target` DANN

---

## 12. 测试时适应 TTA (Test-Time Adaptation)

### BN Adaptation (`bn_adapt`)

- 冻结所有参数, 仅将 BatchNorm 层切换为 `train()` 模式
- 在推理时 BN 的 running statistics 会被测试数据更新
- 无需额外优化器

### Tent (`tent`)

- 冻结除 BN affine (weight, bias) 外的所有参数
- 对每个测试 batch:
  1. 前向传播, 计算 softmax 熵
  2. 反向传播更新 BN affine 参数
  3. 重复 `steps_per_batch` 次
  4. 最终前向传播获得预测
- 关闭 BN 的 `track_running_stats`, 完全使用 batch statistics

配置:
```yaml
tta:
  enabled: true
  method: tent        # bn_adapt | tent
  batch_size: 72
  steps_per_batch: 1
  lr: 1.0e-4
  update_scope: bn_affine_only
```

---

## 13. 分析工具 (Analysis Tools)

### t-SNE 特征可视化 (`analysis/plot_tsne_from_run.py`)

从已完成的实验目录生成特征空间的 t-SNE 图:

```bash
python analysis/plot_tsne_from_run.py \
  --run-dir results/A/CTNet/LOSO/20260407_120000 \
  --perplexity 30 \
  --batch-size 256
```

**输出** (保存到 `{run_dir}/summary/`):
- `tsne_subject_9colors.png` — 2D t-SNE, 按被试着色
- `tsne_class_4colors.png` — 2D t-SNE, 按类别着色
- `tsne_subject_9colors_3d.png` — 3D t-SNE, 按被试着色
- `tsne_class_4colors_3d.png` — 3D t-SNE, 按类别着色
- `tsne_points.csv` — 原始 t-SNE 坐标数据

它会自动从 `{run_dir}/meta/config_used.yaml` 读取配置, 并重新构建数据加载流程以保证预处理一致性。

---

## 14. 输出结构 (Output Structure)

每次实验生成的目录结构:

```
results/{dataset_type}/{model_name}/{evaluate_mode}/{timestamp}/
├── logs/                                # 并行训练时每个被试的日志
│   └── subject_{i}_run.log
├── models/                              # 保存的模型文件
│   └── model_nsub_{N}.pth               # N = subject_index + 1 (1-indexed)
├── predictions/                         # 预测vs真实标签
│   └── pred_true_subject_{i}.csv        # i = 0-indexed
├── curves/                              # 训练过程记录
│   └── process_train_subject_{i}.csv    # 每epoch的train/val acc, loss
├── metrics/                             # 单被试评估指标
│   └── result_metric_subject_{i}.csv
├── summary/                             # 汇总结果
│   ├── subject_summary_stats.csv        # 所有被试 + MEAN 行
│   ├── per_subject_metrics.csv
│   └── train_history_all.csv
├── meta/                                # 元信息
│   ├── config_used.yaml                 # 配置快照 (可复现)
│   └── subject_{i}_runtime.txt          # 运行时间, 种子
└── subject_summary_stats.csv            # 顶层的汇总副本
```

### 推荐的第一轮正式实验目录规范

为了避免历史目录名风格不一致，新的正式实验建议在手动传入 `--out_dir` 时统一使用：

```text
results/{dataset_type}/{model_name}/{evaluate_mode}/{run_name}
```

推荐 `run_name` 模板：

```text
r1_<variant>_<YYYYMMDD>_<epochs>ep_<seedtag>_<augtag>_<gpuplan>
```

其中：
- `variant`: `baseline` / `axisasym` / `proto` / `proto_axisasym` / `ea` / `ra` / `coral` / `dann`
- `seedtag`: `fixedseed` / `randseed` / `seededfrom_<reference>`
- `augtag`: `aug3seg8` / `aug1seg8` / `noaug`
- `gpuplan`: `gpu0x3_gpu1x2` / `gpu1x9` 等

示例：
- `results/A/CTNetTSA2AxisAsym/subject_dependent/r1_axisasym_20260416_2000ep_fixedseed_aug3seg8_gpu0x3_gpu1x2`
- `results/A/CTNetTSA2AxisAsym/subject_dependent/r1_proto_axisasym_20260416_2000ep_fixedseed_aug3seg8_gpu0x3_gpu1x2`

归档约定：
- 已证伪的 failed routes 统一放入 `results/_archived_failed_routes/{dataset_type}/{model_name}/...`
- 历史但不再维护的旧模型结果统一放入 `results/_archived_legacy_models/{dataset_type}/{model_name}/...`
- Dataset A 的激活根目录现在只保留 `CTNet`、`CTNetTSA2`、`CTNetTSA2AxisAsym` 三支主线

---

## 15. 快速开始 (Quick Start)

### 1. 确认环境

```bash
# 激活环境
conda activate EEG_M

# 或直接使用绝对路径
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python --version
```

### 2. 确认数据

```bash
ls datasets/mymat_a/
# 应该看到: A01T.mat A01E.mat ... A09T.mat A09E.mat
```

### 3. 快速测试 (5个epoch)

```bash
cd /home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline

# 单被试快速验证
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python train.py \
  --config configs/dataset_A.yaml \
  --subject 0 \
  --gpu 0 \
  --epochs_override 5
```

### 4. 完整 LOSO 训练

```bash
# 推荐在 tmux 中运行
tmux new -s my_experiment

/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python run_parallel.py \
  --config configs/dataset_A.yaml \
  --gpu1_capacity 3 \
  --gpu2_capacity 6

# Ctrl-b d 可以安全脱离 tmux
```

### 5. 查看结果

```bash
cat results/A/CTNet/LOSO/*/subject_summary_stats.csv
```

---

## 16. 常用实验命令 (Common Experiment Commands)

### Dataset A 当前主线配置

```bash
# 当前主线: CTNetTSA2AxisAsym + subject_dependent + pool4_8
python run_parallel.py \
  --config configs/dataset_A_axisasym_subject_dependent.yaml \
  --gpu1_capacity 3 --gpu2_capacity 2 \
  --out_dir results/A/CTNetTSA2AxisAsym/subject_dependent/<run_name>
```

说明:
- 该配置由 `results/A/CTNetTSA2AxisAsym/subject_dependent/axisasym_20260414_1000ep_gpu0x3_gpu1x2/meta/config_used.yaml` 正式提炼而来。
- 历史结果目录名保留了 `1000ep` 标签, 但配置快照实际使用 `training.epochs: 2000`。

### Dataset A ProtoCORAL-DG

```bash
# CTNet + LOSO + ProtoCORAL-DG
python run_parallel.py \
  --config configs/dataset_A_proto_coral_dg.yaml \
  --gpu1_capacity 4 --gpu2_capacity 5 \
  --out_dir results/A/CTNet/LOSO/r1_proto_20260416_1000ep_fixedseed_aug3seg8_gpu0x4_gpu1x5

# CTNetTSA2AxisAsym + subject_dependent + ProtoCORAL-DG
python run_parallel.py \
  --config configs/dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml \
  --gpu1_capacity 3 --gpu2_capacity 2 \
  --out_dir results/A/CTNetTSA2AxisAsym/subject_dependent/r1_proto_axisasym_20260416_2000ep_fixedseed_aug3seg8_gpu0x3_gpu1x2
```

说明:
- `dataset_A_proto_coral_dg.yaml` 是真实多源 LOSO 场景下的标准 ProtoCORAL-DG 入口。
- `dataset_A_axisasym_subject_dependent_proto_coral_dg.yaml` 是保持当前 AxisAsym 主线不变、只在方法层加 ProtoCORAL-DG 的示例入口。
- 在 `subject_dependent` 协议中，domain id 会退化为 synthetic single-domain，因此 `global_coral` / `ccoral` 会安全变成零项，但 DPL / separation / expansion 仍正常工作。

### 切换模型

```bash
# 使用 CTNetTSA2 模型
python run_parallel.py \
  --config configs/dataset_A.yaml \
  --model CTNetTSA2 \
  --gpu1_capacity 3 --gpu2_capacity 6
```

### 启用 EA 对齐

先修改配置文件 (或创建新配置):
```yaml
preprocessing:
  use_ea: true
  ea_mode: "per_fold"
  use_ea_cache: true
```

或者预计算缓存加速:
```bash
python preprocessing/precompute_ea_cache.py \
  --dataset_type A \
  --data_dir datasets/mymat_a

# 然后正常训练
python run_parallel.py --config configs/dataset_A_ea.yaml ...
```

### 启用 Deep CORAL

修改配置:
```yaml
use_coral: true
coral_mode: target_unlabeled
coral_lambda: 0.05
coral_warmup_epochs: 20
data:
  evaluate_mode: "LOSO"   # CORAL 必须用 LOSO
```

### 评估已有模型

```bash
python eval.py \
  --config configs/dataset_A.yaml \
  --model_dir results/A/CTNet/LOSO/20260407_120000/models \
  --gpu 0
```

### 生成 t-SNE 可视化

```bash
python analysis/plot_tsne_from_run.py \
  --run-dir results/A/CTNet/LOSO/20260407_120000 \
  --batch-size 256
```

### PhysionetMI AxisAsym 训练路线

```bash
python run_parallel.py \
  --config configs/dataset_PhysionetMI_axisasym_withinsession.yaml \
  --gpu1_capacity 4 --gpu2_capacity 5
```

说明:
- 当前协议仍为 `WithinSession` 5-fold.
- `CTNetTSA2AxisAsym` 在该数据集上使用 64 通道左右半球 + 中线布局来构造不对称空间残差分支.

### Dataset B 实验

```bash
python run_parallel.py \
  --config configs/dataset_B.yaml \
  --gpu1_capacity 4 --gpu2_capacity 5
```

---

## 17. 已知问题与注意事项 (Known Issues & Caveats)

### ⚠️ 潜在问题

1. **随机种子不固定**:
   - `train.py` 使用 `np.random.randint(2024)` 生成种子, 每次运行不同。
   - 多进程并行时, 各进程独立生成随机种子。
   - 如需完全可复现, 需设置固定种子。

2. **`data/loader.py` 中 info 字典有重复键**:
   - `load_data_evaluate()` 和 `build_fold_dataloaders()` 中的 `info` 字典都有重复的 `loaded_from_ra_cache`、`ra_cache_path`、`alignment_method` 键, 前面的值会被后面覆盖。
   - 不影响功能, 但代码可以清理。

3. **`eval.py` 归一化方式不一致**:
   - `eval.py` 使用 **目标数据自身的** mean/std 做归一化
   - `trainer.py` 使用 **源数据的** mean/std 做归一化
   - 这会导致 eval 的结果与训练时 test_acc 略有差异。

4. **模型保存方式**:
   - 使用 `torch.save(model)` 保存整个模型对象 (而非 `model.state_dict()`)。
   - 这会绑定到代码结构, 如果之后修改模型类定义, 加载旧checkpoint可能失败。

5. **PositionalEncoding 中的硬编码 `.cuda()`**:
   - `transformer.py` L99: `self.encoding[:, :x.shape[1], :].cuda()` — 硬编码了 `.cuda()`, 如果在 CPU 上运行会报错。

6. **`build_fold_dataloaders` 的 `return_info` 参数无实际效果**:
   - 函数末尾无论 `return_info` 是 True 还是 False, 都返回 `bundle` (L714-716)。

7. **`utils.py` 中 `cal_metrics` 的 binary/macro 判断逻辑说明不准确**:
   - 当前实现使用 `n_classes = max(max(y_true), max(y_pred))`, 然后 `mode = 'binary' if n_classes == 2 else 'macro'`。
   - 由于标签是 0-indexed, Dataset A 的最大值为 3, Dataset B 的最大值为 1, 因此当前实现对 **A 和 B 都会选择 `macro`**, 不会像旧注释那样对 Dataset B 进入 `binary`。
   - 这段代码的变量命名仍然容易误导, 但 README 先前关于 Dataset B 会走 `binary` 的说法是不正确的。

8. **`use_transformer` 没有出现在默认 YAML 模板中, 但功能已支持**:
   - 默认配置文件 `configs/dataset_A.yaml` / `configs/dataset_B.yaml` 没有显式列出 `model.use_transformer`。
   - 但模型构建链路已经支持在自定义 YAML 或临时配置中设置 `model.use_transformer: false` 来禁用 Transformer, 并不局限于 t-SNE 脚本命令行。
   - 因此这更像是“默认模板未暴露”, 而不是“功能不可用”。

### 📝 设计约束 (非Bug)

9. **CORAL 和 DANN 仅支持 LOSO 模式**: 因为需要多个源域或源-目标域分离。
10. **EA 和 RA 互斥**: 不能同时启用, 代码有显式校验。
11. **RA + CORAL 不支持**: 代码有显式校验 (`RA + CORAL is not supported in v1`)。
12. **DANN 仅支持 CTNet**: 需要 `flatten_eegnet1` 来确定域分类器的输入维度。

---

## 18. 如何扩展 (How to Extend)

### 添加新模型

1. 在 `models/` 下创建新文件, 如 `models/my_model.py`:

```python
from torch import nn
from .ctnet import number_class_channel
from .transformer import TransformerEncoder, PositionalEncoding, ClassificationHead

class MyModel(nn.Module):
    def __init__(self, heads, emb_size, depth, database_type, flatten_eeg1, **kwargs):
        super().__init__()
        self.number_class, self.number_channel = number_class_channel(database_type)
        # ... 构建网络 ...
        self.classification = ClassificationHead(flatten_eeg1, self.number_class)

    def forward(self, x, return_features=False):
        # 必须支持 return_features 参数!
        features = self.extract(x)       # [B, flatten_dim]
        logits = self.classification(features)
        if return_features:
            return {'logits': logits, 'features': features}
        return logits
```

2. 在 `models/__init__.py` 中注册:

```python
def _build_my_model(dataset_type, cfg):
    from .my_model import MyModel
    m = cfg['model']
    return MyModel(
        heads=m.get('heads', 2),
        emb_size=m['emb_dim'],
        depth=m.get('depth', 6),
        database_type=dataset_type,
        flatten_eeg1=m['flatten_eegnet1'],
    )

MODEL_REGISTRY['MyModel'] = _build_my_model
```

3. 使用: `python run_parallel.py --config configs/dataset_A.yaml --model MyModel`

### 模型接口约定

新模型**必须**满足以下接口:

```python
# 普通前向:
output = model(x)
# output 可以是:
#   - Tensor (logits)
#   - tuple (features, logits) — 取 output[-1] 作为 logits
#   - dict with 'logits' key

# 带特征提取的前向:
output = model(x, return_features=True)
# output 必须是:
#   - dict with 'logits' (Tensor) 和 'features' (Tensor, shape [B, D])
#   - 或 tuple (features, logits) — 至少2个元素
```

### 添加新数据集

1. 在 `models/ctnet.py` 的 `number_class_channel()` 中添加新的 dataset_type:

```python
def number_class_channel(dataset_type):
    if dataset_type == 'A':
        return 4, 22
    elif dataset_type == 'B':
        return 2, 3
    elif dataset_type == 'C':  # 新数据集
        return 3, 64
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
```

2. 在 `data/loader.py` 的 `_get_default_sampling_rate()` 中添加采样率

3. 准备 .mat 数据文件: `{type}{sub_id:02d}{T/E}.mat`, 包含 `data` 和 `label` 字段

4. 创建新的 YAML 配置文件, 调整 `flatten_eegnet1` 使其匹配新的通道数

### 添加新损失函数

1. 在 `losses/` 下创建文件
2. 在 `trainer.py` 的训练循环中集成

### 添加新的预处理方法

1. 在 `data/` 下创建新文件
2. 在 `data/loader.py` 的 `load_data_evaluate()` 和 `build_fold_dataloaders()` 中集成
3. 在配置文件的 `preprocessing` 部分添加开关

---

## 19. 关键设计决策 (Key Design Decisions)

### 为什么使用全局 source 归一化而非 per-trial 归一化?

训练和推理阶段都使用**源数据整体的 mean/std** 归一化所有数据 (包括测试集)。这确保了:
- 训练和测试数据的尺度一致
- 不会泄露测试集的全局统计信息 (与使用测试集自身 mean/std 相比更公平)
- 但 `eval.py` 没有遵循这一约定 (已知问题 #4)

### 为什么 Adam 的 beta1=0.5?

沿用自原始 CTNet 论文的超参设定。beta1=0.5 使得一阶矩估计衰减更快, 对脑电这种高噪声信号可能有更好的适应性。

### 为什么 S&R augmentation 在训练循环内部而非 DataLoader 中?

S&R augmentation 需要从**整个源数据集**中随机选择同类别 trial 的片段进行重组, 这需要全局数据访问, 不适合放在 per-sample 的 `Dataset.__getitem__()` 中。

### 为什么 val split 使用简单的尾部截断而非 K-Fold?

LOSO 已经是跨被试的评估范式, 验证集仅用于 early stopping 选模, 不参与最终评估。简单截断足够且高效。

---

## 附录: 关键常量速查

| 常量 | 值 | 来源 |
|------|------|------|
| 输入时间点数 | 1000 | 固定, 对应 4s × 250Hz |
| S&R 增强中的时间点数 | 1000 | `trainer.py:107` 硬编码 |
| EA 缓存版本 | `subjectwise_v3` | `data/loader.py:15` |
| RA 缓存版本 | `subjectwise_v1` | `data/loader.py:17` |
| PositionalEncoding 最大长度 | 100 | `transformer.py:93` |
| ClassificationHead dropout | 0.5 | `transformer.py:52` 硬编码 |
| Transformer FFN expansion | 4 | `transformer.py:76` 硬编码 |
| Transformer attention dropout | 0.5 | `transformer.py:75` 硬编码 |
| LOSO 判断前缀 | `"LOSO"` | `data/loader.py:13` |

---

*最后更新: 2026-04-07*
