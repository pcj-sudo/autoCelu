# vf_explained_var 为负的原因分析

## 背景

`critic/vf_explained_var` 定义为：

```
vf_explained_var = 1 - Var(R - V) / (Var(R) + ε)
```

其中 R（returns）和 V（values）是展平后所有 valid token（response_mask=1）的值。
该指标衡量 critic 对 returns 的解释力，类似 R²。

## 情况一：替换前（使用原始 critic values）

### 前提

- `use_turn_scores=False` → 终端奖励 S_i 放在最后一个 token
- `prepare_for_update=True` 时去掉最后一条只有 state 的 history，序列以 assistant turn 结尾
- γ=1, λ=1 下 GAE returns 对所有 response_mask=1 的 token 等于终端奖励 S_i（per-sample 常数）

### 原因：critic 的位置方差

Returns R = S_i 在同一 sample 的所有 valid token 上恒定，但 critic 对不同 token 位置
给出不同的 value 预测。这种位置维度上的预测波动是纯噪音：

```
Var(R - V) = Var(S) + Var(V) - 2·Cov(S, V)
```

Var(V) 包含样本间方差 + 样本内位置方差。位置方差增大了 Var(V) 但不增大 Cov(S, V)
（因为 S 在位置维度上无变化），当位置方差足够大时导致 Var(R-V) > Var(R)，
即 vf_explained_var < 0。

训练早期 critic 尚未学到"终端奖励场景下所有位置应预测相同值"，
位置方差很大，vf_explained_var 容易为很大的负数。

## 情况二：替换后（使用 group mean 作为 values）

### 机制

`zero_values_on_negative_vf_explained_var=True` 时，若 vf_explained_var < 0，
将 values 替换为组内序列 score 的均值 c_i（per-sample 常数，广播到所有 token 位置），
然后重新做 GAE。替换后 V = c_i 无位置方差，returns 仍为 S_i。

### 预期：vf_explained_var ≥ 0，但实际可能仍为负

替换后 R - V = S_i - c_i（per-sample 常数），`vf_explained_var` 应 ≥ 0。
但实际观测到仍可能为负（如 -0.04），原因如下：

### Bug：group mean 的加权方式与 variance 的加权方式不匹配

**group mean 用等权重样本均值**（`agent_trainer.py` 第 133 行）：

```python
gid_to_mean[gid] = group_scores.mean().item()  # 每个 sample 权重相等
```

**但 `vf_explained_var` 用 token 加权方差**（`metric_utils.py` 第 141 行）：

```python
valid_returns = torch.masked_select(returns, response_mask)  # 每 sample 贡献 n_i 个 token
return_diff_var = torch.var(valid_returns - valid_values)      # token 加权方差
```

### 数学推导

替换后 d_i = S_i - c_i，展平为 token 加权方差：

```
Var_w(d) = Var_w(S) + Var_w(c) - 2·Cov_w(S, c)
```

其中下标 w 表示 token 加权（sample i 权重 ∝ n_i，即有效 token 数）。

- `Var_w(c)` = token 加权的组间方差
- `Cov_w(S, c) = Σ_g p_g (c_g - c̄_w)(S̄_g_w - S̄_w)`
  - c_g = 等权重组均值
  - S̄_g_w = token 加权组均值

当 c_g ≠ S̄_g_w（等权重均值 ≠ token 加权均值）时，
`Var_w(c) > 2·Cov_w(S, c)` 可以成立，导致 `Var_w(d) > Var_w(S)`，
即 vf_explained_var < 0。

### 为什么 c_g ≠ S̄_g_w

在 RL 中，**失败轨迹通常比成功轨迹长**（尝试更多 action）：

| Sample | 终端奖励 S | 有效 token 数 n |
|--------|-----------|----------------|
| A（成功）| 10 | 100（短）|
| B（失败）| -1 | 1000（长）|

- 等权重 group mean：c = (10 + (-1)) / 2 = **4.5**（被成功样本拉高）
- token 加权 group mean：(100×10 + 1000×(-1)) / 1100 = **-0.09**（被长的失败样本主导）

c = 4.5 远高于 token 加权中心 -0.09。在 token 加权方差中，
d_B = -1 - 4.5 = -5.5 出现 1000 次，d_A = 10 - 4.5 = 5.5 只出现 100 次，
导致 d 的加权方差反而大于 S 的加权方差。

### 修复方案

配置参数 `algorithm.zero_values_mean_type`：
- `"group_mean"`（默认）：等权重样本均值，与当前行为一致
- `"token_mean"`：token 加权均值，数学上保证替换后 vf_explained_var ≥ 0
