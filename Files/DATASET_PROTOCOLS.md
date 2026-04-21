# 数据集测试协议

本文档用于记录 CTNet 框架中当前已经接通、并实际生效的新数据集测试协议。

## 1. PhysionetMI

### 数据集信息
- 原始数据路径：`/home/quanyj/LIUDEMEI/data/raw/eegmmidb`
- 配置中的数据集类型：`PhysionetMI`
- 受试者数量：109
- EEG 通道数：64
- 采样率：160 Hz
- 单个 trial 时长：3.0 s
- 类别数：5
  - `left_hand`
  - `right_hand`
  - `feet`
  - `hands`
  - `rest`

### 当前框架中的数据构建方式
- 仅使用 motor imagery 相关 runs。
- 手部相关 runs：`4, 8, 12`
- 足部相关 runs：`6, 10, 14`
- 事件到标签的映射为：
  - 手部 runs：
    - `T0 -> rest`
    - `T1 -> left_hand`
    - `T2 -> right_hand`
  - 足部 runs：
    - `T0 -> rest`
    - `T1 -> hands`
    - `T2 -> feet`
- 同一受试者所有选定 runs 会拼接成一个 subject cache。
- 缓存目录默认位于：
  - `/home/quanyj/LIUDEMEI/data/raw/eegmmidb/processed_physionetmi_v1_160hz_3s`

### 当前测试协议
- 评估模式：`WithinSession`
- 切分器：`StratifiedKFold`
- folds 数量：`5`
- shuffle：`True`
- fold 随机状态：`42`
- 当前配置键：
  - `data.within_session_fold_id` 用来指定运行第几个 fold

### train / val / test 逻辑
对单个受试者：
1. 先构建该受试者全部 MI trials。
2. 做 5-fold stratified 切分。
3. 其中 1 个 fold 作为 test。
4. 剩余 4 个 folds 作为 source data。
5. source data 再按 `validate_ratio` 切出 train / validation。

### 当前框架默认设置
- 基线配置文件：`configs/dataset_PhysionetMI.yaml`
- AxisAsym 训练路线：`configs/dataset_PhysionetMI_axisasym_withinsession.yaml`
- 默认模型：`CTNetTSA2`
- 新模型路线：`CTNetTSA2AxisAsym`
- 种子模式：`random`
- 当前数据增强设置：
  - `n_aug = 3`
  - `n_seg = 8`

### 当前限制
- `WithinSession` 分支目前只支持纯分类任务。
- 目前没有为该协议启用 `EA / RA / CORAL / DANN`。

---

## 2. Sleep-EDFx（Sleep-EDF-78）

### 数据集信息
- 原始数据路径：`/home/quanyj/LIUDEMEI/data/raw/sleep-edfx`
- 配置中的数据集类型：`SleepEDFx`
- 当前目标协议：`Sleep-EDF-78`（Sleep Cassette 全集）
- 实际受试者数量：78
- 使用通道：单通道 `EEG Fpz-Cz`
- 采样率：100 Hz
- epoch 长度：30 s
- 每个 epoch 样本点数：3000
- 类别数：5
  - `W`
  - `N1`
  - `N2`
  - `N3`
  - `REM`

### 当前框架中的预处理规则
- 保留的原始睡眠标签：`Sleep stage W, 1, 2, 3, 4, R`
- 将 `N3 + N4` 合并为 `N3`
- 删除未映射到上述 5 类的其它标签
- 根据 hypnogram 注释切成 30 秒 epoch
- 只保留 `EEG Fpz-Cz` 单通道
- 缓存目录默认位于：
  - `/home/quanyj/LIUDEMEI/data/raw/sleep-edfx/processed_sleepedfx_v1_fpzcz_30s_100hz_5cls`

### 当前测试协议
- 评估模式：`SubjectWiseCV`
- folds 数量：`10`
- 切分方式：subject-wise cross-validation
- shuffle：`True`
- fold 随机状态：`42`
- 每折 validation subjects 数量：`7`

### train / val / test 逻辑
对单个 fold：
1. 枚举全部 78 个缓存好的 subject codes。
2. 在 subject 层面做 10-fold 切分。
3. 当前 held-out fold 中的 subjects 作为 test subjects。
4. 从剩余 subjects 中，使用 `random_state + fold_id` 随机挑选 7 个 subjects 作为 validation。
5. 其余 subjects 作为 training subjects。
6. 分别加载并拼接 train / validation / test 的 subject 缓存。

### 重要实现说明
- 在 `configs/dataset_SleepEDFx.yaml` 中，`data.n_subject = 10` 表示要运行的 fold 数量，不是真实 human subjects 数量。
- 真正的受试者列表是从缓存中自动发现的，并且在 loader 内部会强校验为 78 个 subject。

### 当前框架默认设置
- 配置文件：`configs/dataset_SleepEDFx.yaml`
- 默认模型：`CTNetTSA2`
- 种子模式：`random`
- 当前数据增强设置：
  - `n_aug = 0`
  - `n_seg = 1`
- 原因：
  - 当前睡眠分期实验默认关闭 MI 风格的 segment-reconstruction augmentation。

### 当前限制
- `SubjectWiseCV` 分支目前只支持纯分类任务。
- 目前没有为该协议启用 `EA / RA / CORAL / DANN`。

---

## 3. 补充说明

### 随机种子
- `PhysionetMI` 和 `SleepEDFx` 当前都使用：
  - `training.random_seed_mode: random`
- 这意味着新实验不再默认回退到旧的固定 `966` 种子。

### 建议汇报指标
对于这些新数据集，建议至少汇报：
- Accuracy
- Macro-F1
- Kappa
- 参数量（Params）
- 运算量（MFLOPs）

### 建议结果目录组织
- `results/PhysionetMI/<ModelName>/WithinSession/...`
- `results/SleepEDFx/<ModelName>/SubjectWiseCV/...`
