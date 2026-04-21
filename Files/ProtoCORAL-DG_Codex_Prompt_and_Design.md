# ProtoCORAL-DG 给 Codex 的实现说明（可直接作为提示词）

> 目标：让 Codex 在你现有的 EEG / MI 跨被试训练代码基础上，实现 **ProtoCORAL-DG: class-conditional CORAL + DPL**。
> 本文档包含：方法原理、模块设计、损失定义、训练流程、伪代码、实现要求、验收标准，以及一段可以直接复制给 Codex 的完整提示词。

---

## 1. 你要让 Codex 实现什么

请在现有跨被试 EEG motor imagery / motor execution 训练框架中，实现一个新的 DG 方法：

**ProtoCORAL-DG = class-conditional CORAL + Dual Prototype Learning (DPL)**

核心思想：

1. **class-conditional CORAL**
   不再做全局 CORAL，而是只对“同一类别、不同域（被试）”的特征分布做二阶统计对齐。
2. **Dual Prototype Learning (DPL)**
   每个类别维护两套 prototype：
   - `proto_sep`: separation prototype，用于分类与类间分离
   - `proto_cpt`: compact prototype，用于类内紧凑
3. **两阶段训练**
   - warm-up：先训练基础分类 + compactness
   - joint training：再加入 class-conditional CORAL、separation / prototype expansion

## 2. 设计动机

原始 SCLDGN 的逻辑是“域对齐 + 类级约束”。但它的域对齐是全局 CORAL，这可能在类别边界不清时把不同类一起压缩，造成负迁移。论文也明确指出，单纯的域对齐可能带来 negative transfer，因此才额外加入类级正则。SCLDGN 同时仍依赖域标签，而且主要验证的是单数据集内的跨被试场景。fileciteturn0file0

因此，这里改成：

- **CORAL 负责同类跨域对齐**
- **DPL 负责类内收缩 + 类间分离**

这样每个损失项分工更清楚，不容易互相打架。

## 3. 方法定义

设：

- 输入 EEG trial：`x_i`
- 类别标签：`y_i in {0, ..., K-1}`
- 域标签 / 被试标签：`d_i in {0, ..., M-1}`
- 编码器输出特征：`f_i in R^D`

### 3.1 两套 prototype

为每个类别维护两套 prototype：

- `P_sep[k] in R^D`
  用于分类和类间分离
- `P_cpt[k] in R^D`
  用于类内压缩

建议的初始实现：

- `P_sep`: `nn.Parameter`, 可学习
- `P_cpt`: EMA 更新，不完全靠反传

## 4. 损失函数

总损失：

```text
L = L_ce + lambda_coral * L_ccoral + lambda_cpt * L_cpt + lambda_sep * L_sep + lambda_ef * L_ef
```

### 4.1 分类损失 `L_ce`

使用 `proto_sep` 作为分类头。

设归一化特征和归一化 separation prototype 为：

```text
f_hat_i = f_i / ||f_i||_2
p_hat_sep_k = p_sep_k / ||p_sep_k||_2
```

logit：

```text
z_ik = (f_hat_i^T p_hat_sep_k) / tau
```

交叉熵：

```text
L_ce = - (1/N) * sum_i log( exp(z_i,yi) / sum_k exp(z_ik) )
```

实现建议：

- 用 cosine classifier
- `tau = 0.07` 或 `0.1`

### 4.2 类内紧凑损失 `L_cpt`

把每个特征拉向其所属类别的 `proto_cpt`：

```text
L_cpt = (1/N) * sum_i || f_hat_i - p_hat_cpt_{y_i} ||_2^2
```

说明：

- 可先直接用 L2
- 如果后续需要更稳，再考虑 smooth L1 / Huber

### 4.3 类间分离损失 `L_sep`

margin-based separation：

```text
L_sep = (1/N) * sum_i sum_{k != y_i} max(0, m - f_hat_i^T p_hat_sep_{y_i} + f_hat_i^T p_hat_sep_k)
```

建议：

- `margin = 0.2 ~ 0.5`
- 第一版可选开关：
  - 简版：`L_sep = 0`，只保留 `L_ce`
  - 完整版：显式加入 margin loss

如果你希望先快速验证，可先做：

- `L_ce` + `L_cpt` + `L_ccoral` + `L_ef`

之后再加 `L_sep`

### 4.4 prototype expansion `L_ef`

鼓励 separation prototypes 保持足够范数：

```text
L_ef = - (1/K) * sum_k ||p_sep_k||_2
```

实现注意：

- 这项数值容易影响训练稳定性
- 建议 `lambda_ef` 从很小值开始，如 `1e-4` 或 `1e-3`

### 4.5 class-conditional CORAL `L_ccoral`

这是最关键的改动。

不要对整个 batch 的所有样本做 CORAL，只对“同一类、不同域”的特征协方差做对齐。

#### 定义

对于类别 `c`、域 `m`，取特征集合：

```text
F_m^c = { f_i | y_i = c, d_i = m }
```

先以对应 compact prototype 为中心做中心化：

```text
f_tilde_i = f_i - p_cpt_c
```

然后计算该类别在该域中的协方差：

```text
Sigma_m^c = Cov(F_tilde_m^c)
```

只对有效域对求和。有效域对要求：

- 该类在域 `a` 中样本数 >= 2
- 该类在域 `b` 中样本数 >= 2

类条件 CORAL：

```text
L_ccoral = (1/K) * sum_c [ 1/(|P_c|+eps) * sum_(a,b in P_c) ||Sigma_a^c - Sigma_b^c||_F^2 / (4*D^2) ]
```

其中 `P_c` 是类别 `c` 的所有有效域对。

#### 为什么要 prototype-centered

用 `proto_cpt` 做中心，比直接减样本均值更符合“类内围绕类中心收缩”的设计，也更容易和 DPL 配合。

## 5. prototype 更新策略

### 5.1 `proto_sep`

建议：

- 直接作为 `nn.Parameter`
- 正常参加反向传播
- 分类和 separation loss 都作用于它

### 5.2 `proto_cpt`

建议第一版做 EMA 更新：

对于类别 `c`，先在当前 batch 中取该类特征均值：

```text
f_bar_c = (1/|B_c|) * sum_{i in B_c} f_i
```

然后：

```text
p_cpt_c <- mu * p_cpt_c + (1-mu) * f_bar_c
```

建议：

- `mu = 0.9` 或 `0.99`
- 若当前 batch 中某类缺失，则不更新该类 `proto_cpt`

实现时：

- `proto_cpt` 可以注册成 buffer
- update 放在 `torch.no_grad()` 下

## 6. 训练流程

### Stage 1: warm-up

只优化：

```text
L_warm = L_ce + lambda_cpt * L_cpt
```

目的：

- 先让 encoder 学到可用的类结构
- 让 `proto_cpt` 稳定
- 避免一开始就做 CORAL，prototype 被 noisy feature 拉偏

建议 warm-up：

- 前 `5~20` 个 epoch
- 或总 epoch 的 `10%~20%`

### Stage 2: joint training

启用完整损失：

```text
L = L_ce + lambda_coral * L_ccoral + lambda_cpt * L_cpt + lambda_sep * L_sep + lambda_ef * L_ef
```

## 7. mini-batch 采样要求

Codex 实现时，**必须尽量保证一个 batch 里包含多个域、多个类别**，否则 `L_ccoral` 很容易退化为 0。

理想 batch 特征：

- 每个 batch 包含多个 subject/domain
- 每个 domain 尽量有多个类别
- 每个 `(class, domain)` 最好至少 2 个样本

如果现有 dataloader 是随机全局采样，建议 Codex 至少提供：

1. **默认实现**：兼容现有 dataloader
2. **增强实现**：可选 balanced domain-class sampler

第一版先别强制重写 dataloader，但要让 loss 对“样本不足”场景鲁棒：

- 某类某域样本数 < 2，跳过该项协方差计算
- 某类没有有效域对，跳过该类 CORAL

## 8. PyTorch 伪代码

### 8.1 核心模块

```python
class ProtoCORALDG(nn.Module):
    def __init__(self, encoder, feat_dim, num_classes, temperature=0.07):
        super().__init__()
        self.encoder = encoder
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.temperature = temperature

        # learnable separation prototypes
        self.proto_sep = nn.Parameter(torch.randn(num_classes, feat_dim))

        # EMA compact prototypes
        self.register_buffer('proto_cpt', torch.randn(num_classes, feat_dim))
        self.register_buffer('proto_cpt_initialized', torch.zeros(num_classes, dtype=torch.bool))

    def forward(self, x):
        feat = self.encoder(x)   # [B, D]
        return feat

    def cosine_logits(self, feat):
        feat_n = F.normalize(feat, dim=-1)
        proto_sep_n = F.normalize(self.proto_sep, dim=-1)
        logits = feat_n @ proto_sep_n.t() / self.temperature
        return logits
```

### 8.2 `L_cpt`

```python
def compactness_loss(feat, y, proto_cpt):
    feat_n = F.normalize(feat, dim=-1)
    proto_n = F.normalize(proto_cpt, dim=-1)
    target_proto = proto_n[y]          # [B, D]
    return ((feat_n - target_proto) ** 2).sum(dim=-1).mean()
```

### 8.3 `L_sep`

```python
def separation_margin_loss(feat, y, proto_sep, margin=0.3):
    feat_n = F.normalize(feat, dim=-1)
    proto_n = F.normalize(proto_sep, dim=-1)

    pos = (feat_n * proto_n[y]).sum(dim=-1, keepdim=True)      # [B, 1]
    all_scores = feat_n @ proto_n.t()                          # [B, K]

    mask = F.one_hot(y, num_classes=proto_sep.size(0)).bool()
    neg = all_scores.masked_fill(mask, float('-inf'))

    loss = F.relu(margin - pos + neg)
    valid = ~torch.isinf(loss)
    if valid.any():
        return loss[valid].mean()
    return feat.new_tensor(0.0)
```

### 8.4 协方差函数

```python
def covariance_matrix(x):
    # x: [N, D], N >= 2
    x = x - x.mean(dim=0, keepdim=True)
    n = x.size(0)
    return (x.t() @ x) / (n - 1)
```

### 8.5 `L_ccoral`

```python
def class_conditional_coral_loss(feat, y, d, proto_cpt, num_classes):
    '''
    feat: [B, D]
    y:    [B]
    d:    [B]   domain/subject id
    '''
    D = feat.size(1)
    total = feat.new_tensor(0.0)
    valid_class_count = 0

    for c in range(num_classes):
        class_mask = (y == c)
        if class_mask.sum() < 4:
            continue

        domains_c = d[class_mask].unique()
        covs = {}

        for dom in domains_c:
            mask_cd = class_mask & (d == dom)
            feat_cd = feat[mask_cd]
            if feat_cd.size(0) < 2:
                continue

            # prototype-centered
            feat_centered = feat_cd - proto_cpt[c].unsqueeze(0)
            covs[int(dom.item())] = covariance_matrix(feat_centered)

        dom_keys = sorted(list(covs.keys()))
        if len(dom_keys) < 2:
            continue

        class_loss = feat.new_tensor(0.0)
        pair_count = 0
        for i in range(len(dom_keys)):
            for j in range(i + 1, len(dom_keys)):
                c1 = covs[dom_keys[i]]
                c2 = covs[dom_keys[j]]
                class_loss = class_loss + ((c1 - c2) ** 2).sum() / (4.0 * D * D)
                pair_count += 1

        if pair_count > 0:
            total = total + class_loss / pair_count
            valid_class_count += 1

    if valid_class_count == 0:
        return feat.new_tensor(0.0)

    return total / valid_class_count
```

### 8.6 `L_ef`

```python
def prototype_expansion_loss(proto_sep):
    return -proto_sep.norm(dim=-1).mean()
```

### 8.7 EMA 更新 `proto_cpt`

```python
@torch.no_grad()
def update_compact_prototypes_ema(proto_cpt, initialized, feat, y, momentum=0.9):
    num_classes = proto_cpt.size(0)
    for c in range(num_classes):
        mask = (y == c)
        if mask.sum() == 0:
            continue

        mean_feat = feat[mask].mean(dim=0)

        if not initialized[c]:
            proto_cpt[c].copy_(mean_feat)
            initialized[c] = True
        else:
            proto_cpt[c].mul_(momentum).add_(mean_feat * (1.0 - momentum))
```

### 8.8 单步训练伪代码

```python
def train_one_step(model, batch, optimizer, epoch, warmup_epochs,
                   lambda_coral=1e-2, lambda_cpt=1.0,
                   lambda_sep=0.1, lambda_ef=1e-4,
                   sep_margin=0.3, ema_momentum=0.9):
    x, y, d = batch   # d = domain/subject label

    feat = model(x)
    logits = model.cosine_logits(feat)

    loss_ce = F.cross_entropy(logits, y)
    loss_cpt = compactness_loss(feat, y, model.proto_cpt)

    if epoch < warmup_epochs:
        loss = loss_ce + lambda_cpt * loss_cpt
        loss_dict = {
            'loss': loss.detach(),
            'loss_ce': loss_ce.detach(),
            'loss_cpt': loss_cpt.detach(),
            'loss_ccoral': torch.tensor(0., device=feat.device),
            'loss_sep': torch.tensor(0., device=feat.device),
            'loss_ef': torch.tensor(0., device=feat.device),
        }
    else:
        loss_ccoral = class_conditional_coral_loss(
            feat, y, d, model.proto_cpt, model.num_classes
        )
        loss_sep = separation_margin_loss(
            feat, y, model.proto_sep, margin=sep_margin
        )
        loss_ef = prototype_expansion_loss(model.proto_sep)

        loss = (
            loss_ce
            + lambda_coral * loss_ccoral
            + lambda_cpt * loss_cpt
            + lambda_sep * loss_sep
            + lambda_ef * loss_ef
        )

        loss_dict = {
            'loss': loss.detach(),
            'loss_ce': loss_ce.detach(),
            'loss_cpt': loss_cpt.detach(),
            'loss_ccoral': loss_ccoral.detach(),
            'loss_sep': loss_sep.detach(),
            'loss_ef': loss_ef.detach(),
        }

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    update_compact_prototypes_ema(
        model.proto_cpt,
        model.proto_cpt_initialized,
        feat.detach(),
        y,
        momentum=ema_momentum
    )

    return loss_dict
```

## 9. Codex 实现要求

请让 Codex 严格满足这些要求：

### 9.1 尽量少改原项目结构

优先策略：

- 保留原有 encoder / dataset / trainer 框架
- 新增一个方法模块，例如：
  - `models/proto_coral_dg.py`
  - `losses/proto_coral_losses.py`
  - `trainers/proto_coral_trainer.py`

不要一上来推翻整个项目。

### 9.2 要兼容现有实验接口

例如：

- 命令行参数增加：
  - `--method proto_coral_dg`
  - `--warmup-epochs`
  - `--lambda-coral`
  - `--lambda-cpt`
  - `--lambda-sep`
  - `--lambda-ef`
  - `--sep-margin`
  - `--proto-cpt-momentum`
  - `--temperature`

### 9.3 必须输出每个损失项日志

训练日志至少包含：

- total loss
- ce loss
- ccoral loss
- cpt loss
- sep loss
- ef loss
- train acc / val acc

### 9.4 代码风格要求

- 只写 PyTorch
- 加注释
- 所有 loss 函数要处理 corner case
- 不要假设 batch 一定有所有类别或所有域
- 若某项 loss 无法计算，返回 0 而不是报错

## 10. 建议超参数

第一版可以先用：

```text
temperature = 0.07
warmup_epochs = 10
lambda_coral = 1e-2
lambda_cpt = 1.0
lambda_sep = 0.1
lambda_ef = 1e-4
sep_margin = 0.3
proto_cpt_momentum = 0.9
```

如果 CORAL 太弱：

- 增大 `lambda_coral` 到 `5e-2` 或 `1e-1`

如果训练不稳：

- 先把 `lambda_sep = 0`
- 或先关掉 `lambda_ef`

## 11. 最关键的消融实验

让 Codex 保证这个方法易于做消融：

1. Baseline
2. Baseline + global CORAL
3. Baseline + class-conditional CORAL
4. Baseline + DPL only
5. Baseline + global CORAL + DPL
6. Baseline + class-conditional CORAL + DPL
7. Baseline + class-conditional CORAL + DPL + expansion

所以代码设计要支持这些开关：

- `use_global_coral`
- `use_ccoral`
- `use_dpl`
- `use_sep_loss`
- `use_ef_loss`

## 12. 验收标准

Codex 完成后，至少应该满足：

1. 能正常训练，不报 shape / indexing 错误
2. 在 warm-up 阶段只启用 `L_ce + L_cpt`
3. 在 joint 阶段启用全部配置的 loss
4. `L_ccoral` 在 batch 样本不足时不会崩
5. `proto_cpt` 能正确 EMA 更新
6. `proto_sep` 能参与梯度更新
7. 日志中能看到各项 loss
8. 能通过配置开关做 ablation

## 13. 可以直接复制给 Codex 的完整提示词

下面这段你可以直接给 Codex。

---

# Prompt for Codex

I want you to implement a new EEG domain generalization method in my existing PyTorch project:

**ProtoCORAL-DG = class-conditional CORAL + Dual Prototype Learning (DPL)**

## Goal

This method is for cross-subject EEG motor imagery / motor execution decoding under domain generalization.

I already have an existing training codebase with dataset loading, EEG encoder, training loop, and evaluation.
Please **modify the project minimally** and integrate this new method cleanly.

## Core idea

Replace the old “global domain alignment + contrastive regularization” design with:

1. **Class-conditional CORAL**
   - Do NOT align all samples globally.
   - Only align covariance statistics of the **same class across different domains/subjects**.
   - For each class c and each domain m, collect feature subset `F_m^c`.
   - Center these features by the compact prototype of class c.
   - Compute covariance per (class, domain).
   - Compute CORAL only across valid domain pairs for that class.
   - Skip any (class, domain) subset with fewer than 2 samples.
   - Skip any class with fewer than 2 valid domains.

2. **Dual prototypes**
   - `proto_sep`: learnable separation prototypes, shape `[num_classes, feat_dim]`
   - `proto_cpt`: compact prototypes, shape `[num_classes, feat_dim]`
   - `proto_sep` is used for cosine classification and separation loss.
   - `proto_cpt` is updated with EMA and used for compactness loss and prototype-centered CORAL.

3. **Two-stage training**
   - Warm-up stage:
     `L = L_ce + lambda_cpt * L_cpt`
   - Joint stage:
     `L = L_ce + lambda_coral * L_ccoral + lambda_cpt * L_cpt + lambda_sep * L_sep + lambda_ef * L_ef`

## Mathematical definitions

### Feature
Let encoder output:
`feat = encoder(x)` with shape `[B, D]`

### Classification using proto_sep
Normalize features and prototypes:
- `feat_n = normalize(feat, dim=-1)`
- `proto_sep_n = normalize(proto_sep, dim=-1)`

Logits:
`logits = feat_n @ proto_sep_n.T / temperature`

Cross-entropy:
`L_ce = cross_entropy(logits, y)`

### Compactness loss
Use normalized compact prototypes:
`L_cpt = mean(|| feat_n - normalize(proto_cpt)[y] ||^2)`

### Separation loss
Use margin-based separation:
For each sample i:
- positive score = similarity to its own `proto_sep`
- negative scores = similarity to all other `proto_sep`
- margin hinge:
`max(0, margin - pos + neg)`

### Prototype expansion
`L_ef = - mean(||proto_sep[k]||_2)`

### Class-conditional CORAL
For each class c:
- find all domain ids appearing in class c
- for each domain m in that class, get features `feat_cd`
- if sample count < 2, skip
- center features by `proto_cpt[c]`
- compute covariance matrix
- compute CORAL across all valid domain pairs:
  `||C_a - C_b||_F^2 / (4 * D * D)`
- average over valid pairs, then average over valid classes

Important:
- return zero safely when no valid class/domain pair exists
- this loss must never crash because of empty subsets

## Implementation requirements

1. Use **PyTorch only**
2. Reuse existing encoder / trainer / dataset pipeline as much as possible
3. Add a new model/method module cleanly, for example:
   - `models/proto_coral_dg.py`
   - `losses/proto_coral_losses.py`
4. Add config/CLI args:
   - `--method proto_coral_dg`
   - `--warmup-epochs`
   - `--lambda-coral`
   - `--lambda-cpt`
   - `--lambda-sep`
   - `--lambda-ef`
   - `--sep-margin`
   - `--proto-cpt-momentum`
   - `--temperature`
5. The training log must print:
   - total loss
   - ce loss
   - ccoral loss
   - cpt loss
   - sep loss
   - ef loss
   - train/val accuracy
6. Code must be robust:
   - no assumptions that every batch contains every class or every domain
   - when a loss term is invalid, return zero tensor on the correct device
7. Add ablation switches if possible:
   - `use_global_coral`
   - `use_ccoral`
   - `use_dpl`
   - `use_sep_loss`
   - `use_ef_loss`

## Recommended default hyperparameters

- `temperature = 0.07`
- `warmup_epochs = 10`
- `lambda_coral = 1e-2`
- `lambda_cpt = 1.0`
- `lambda_sep = 0.1`
- `lambda_ef = 1e-4`
- `sep_margin = 0.3`
- `proto_cpt_momentum = 0.9`

## Preferred implementation details

- `proto_sep` should be `nn.Parameter`
- `proto_cpt` should be a buffer updated by EMA
- `proto_cpt` update should happen in `torch.no_grad()`
- use helper functions for each loss
- keep the code readable and well-commented
- do not rewrite the whole project

## Deliverables

Please do the following:

1. Inspect my existing project structure first
2. Identify the minimal set of files to modify
3. Implement the new method
4. Explain each changed file
5. Show the exact training command to run the new method
6. If any existing project assumption conflicts with this method, explain it clearly and propose the smallest fix

Please start by reading the current codebase structure and then implement this method step by step.

---

## 14. 给你自己的建议

你实际喂给 Codex 时，最好再额外加一段：

- “先浏览项目结构，不要立刻大改”
- “先输出 implementation plan，再开始改代码”
- “每改完一个文件，解释该文件改了什么”

这样 Codex 会稳很多。

你可以加这段补充：

```text
Before coding, first inspect the repository structure and propose a minimal implementation plan.
Do not refactor the whole project.
Prefer incremental changes.
After editing each file, explain what you changed and why.
If there are multiple design choices, choose the simpler and more robust one first.
```

## 15. 最后一句实话

如果你是第一次让 Codex 做这种方法实现，**最容易翻车的不是 loss 本身，而是 batch 结构和现有 trainer 的耦合**。
所以你给 Codex 的提示里，最重要的是反复强调这三件事：

1. **最小改动**
2. **loss 对空集和样本不足要鲁棒**
3. **先兼容现有 dataloader，再考虑 balanced sampler**

这样成功率最高。