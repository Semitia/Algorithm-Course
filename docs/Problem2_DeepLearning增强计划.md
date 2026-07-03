# Problem 2 Deep Learning 增强计划

## 1. 定位

Deep Learning 不直接输出完整工件序列，而是作为当前 VNS 框架中的策略模块。当前算法主流程保持为：

```text
初始解构造 -> ChooseNeighbourhood -> Shaking -> LocalSearch -> Update
```

Deep Learning 主要增强 `ChooseNeighbourhood` 和停滞处理阶段：

```text
当前搜索状态 features -> DL policy -> shaking action / strong shaking decision
```

这样做有三个好处：

- 保留已有 VNS 的可解释性。
- 模型只学习小规模决策，训练数据需求较低。
- 即使模型效果一般，也可以回退到当前 VNS / Q-VNS，不影响主算法可运行性。

## 2. 目标

第一阶段目标：

1. 生成可复现的训练数据集。
2. 训练一个轻量 MLP 策略模型。
3. 将模型接入 VNS，形成 `DL-VNS`。
4. 在小规模 benchmark 和原 28 工件实例上对比：

```text
NEH + Local Search
VNS
Q-VNS
DL-VNS
```

成功标准：

- 小规模 benchmark 上，`DL-VNS` 至少不明显差于 `VNS/Q-VNS`。
- 对 `n12_m6_seed1` 这类局部最优陷阱实例，`DL-VNS` 能更稳定选择强扰动或有效 shaking。
- 原 28 工件实例上，`DL-VNS` 不差于当前 `Cmax = 560`，或至少保持可解释的近似结果。

如果训练效果不稳定，则将 Deep Learning 写为探索性增强接口，不作为最终主结果。

## 3. 模型任务设计

推荐先做监督学习，不直接做深度强化学习。原因是当前项目实例数量有限，监督学习更容易稳定落地。

### 3.1 输入特征

每条样本描述一次 VNS 搜索状态：

```text
n_jobs
n_machines
current_cmax
best_cmax
current_gap_to_best
no_improve_count
last_action
last_reward
iteration_ratio
strong_shake_available
machine_workload_min
machine_workload_max
machine_workload_mean
machine_workload_std
processing_time_min
processing_time_max
processing_time_mean
processing_time_std
shaking_success_count_0..5
shaking_usage_count_0..5
```

可选增强特征：

```text
current_sequence_position_stats
critical_machine_index
local_search_improved_last_round
best_history_slope
```

第一版不建议把完整序列直接作为神经网络输入。完整序列需要 permutation model、attention 或 GNN，开发成本较高。

### 3.2 输出标签

第一版输出为分类任务：

```text
action in {0,1,2,3,4,5,6}
```

其中：

```text
0: remove-2 + greedy insert
1: remove-3 + greedy insert
2: remove-4 + greedy insert
3: swap shaking
4: block shaking
5: mixed shaking
6: strong shaking
```

`strong shaking` 对应当前停滞后使用的大扰动。

### 3.3 标签生成方法

对采样到的当前解 `x`，离线评估多个动作：

```text
for action in actions:
    repeat r times:
        candidate = Shaking(x, action)
        candidate = LocalSearch(candidate)
        score = current_cmax - candidate_cmax
选择平均 score 或最好 score 最大的 action 作为 label
```

建议第一版使用：

```text
repeat = 3
score = best_improvement
```

如果所有 action 都没有改进，则选择使 `candidate_cmax` 最小的 action。这样模型仍能学习“哪个动作更接近跳出局部最优”。

## 4. 数据集生成

新增脚本：

```text
src/generate_dl_dataset.py
```

输出：

```text
outputs/dl_dataset/train.csv
outputs/dl_dataset/valid.csv
outputs/dl_dataset/test.csv
```

数据来源：

1. 固定小规模 benchmark：

```text
docs/benchmarks/small_pfsp/*.json
```

2. 随机生成实例：

```text
n in {8, 10, 12, 14, 16}
m in {4, 6, 8}
seed in 0..N
```

3. 主问题子集实例：

从 28 工件中抽取 10、12、14、16 个工件，保留可行的 A/B 前后约束。

推荐第一版数据规模：

```text
训练实例数: 100-300
每实例采样状态: 20-50
总样本数: 3000-10000
```

数据字段：

```text
instance_name
sample_id
features...
label_action
action_score_0
action_score_1
...
action_score_6
best_candidate_cmax
current_cmax
best_cmax
```

注意事项：

- train / valid / test 按 instance 切分，避免同一个实例的相似状态同时出现在训练和测试中。
- 保存生成参数到 `outputs/dl_dataset/metadata.json`。
- 固定随机种子，保证可复现。

## 5. 模型训练

新增脚本：

```text
src/train_dl_policy.py
```

模型文件：

```text
models/dl_operator_policy.pt
models/dl_operator_policy_meta.json
```

依赖：

```text
torch
scikit-learn
```

如果不想引入太多依赖，可以只用 `torch` 和 `numpy`。

### 5.1 模型结构

第一版使用 MLP：

```text
Input features
-> Linear(?, 64)
-> ReLU
-> Dropout(0.1)
-> Linear(64, 32)
-> ReLU
-> Linear(32, 7)
```

损失函数：

```text
CrossEntropyLoss
```

训练指标：

```text
validation accuracy
top-2 accuracy
mean regret
```

其中 regret 定义为：

```text
best_action_score - predicted_action_score
```

这个指标比单纯 accuracy 更适合优化问题，因为有时两个 action 效果接近，预测错也不严重。

## 6. 接入 VNS

新增或改造：

```text
src/dl_policy.py
```

新增类：

```python
class DeepLearningOperatorSelector:
    def select(self, state_features: dict) -> int:
        ...

    def update(self, state, action, reward, next_state) -> None:
        return None
```

当前 `OperatorSelector` 只接收离散 `state`，不够给 DL 使用。建议做兼容扩展：

```python
if selector supports select_with_features:
    action = selector.select_with_features(features)
else:
    action = selector.select(state)
```

这样不破坏 Q-learning。

VNS 中新增状态特征构造函数：

```text
build_state_features(...)
```

并在每轮选择 action 前调用。

## 7. 实验设计

### 7.1 小规模精确对照

使用：

```text
docs/benchmarks/small_pfsp/results_ortools_120s.csv
```

对比：

```text
VNS
Q-VNS
DL-VNS
```

指标：

```text
best_cmax
mean_cmax
hit_optimal_count
gap_to_optimal_percent
mean_time
```

重点观察：

```text
n12_m6_seed1
```

该实例原来容易停在 `477`，OR-Tools 证明最优为 `475`。它适合作为“停滞状态需要强扰动/策略选择”的案例。

### 7.2 原 28 工件实例

运行多 seed：

```text
seed = 0..9
time_limit = 12s 或 20s
```

记录：

```text
best_cmax
mean_cmax
std_cmax
best_sequence
convergence curve
operator usage
strong_shake_count
```

最低验收：

```text
DL-VNS 不差于 VNS/Q-VNS 的平均结果。
最好结果达到或接近 Cmax = 560。
```

## 8. 报告写法

如果效果好：

```text
本文进一步将 Deep Learning 作为 VNS 的策略选择模块，用于预测当前搜索状态下更适合的 shaking 操作。模型不直接构造完整解，而是服务于元启发式搜索流程，因此保持了算法可解释性。实验显示，在小规模精确 benchmark 上，DL-VNS 能提高部分局部最优陷阱实例的最优命中率，并在原 28 工件实例上保持与 VNS/Q-VNS 相当或更好的结果。
```

如果效果一般：

```text
本文实现了 Deep Learning 策略接口和训练流程。受训练实例规模和特征表达限制，当前 DL-VNS 在短时间实验中未稳定超过 Q-VNS，但该模块提供了可扩展方向：后续可引入更多实例、序列模型或图神经网络以学习更细粒度的调度结构。
```

## 9. 实施任务清单

1. 扩展 VNS 状态特征导出。
2. 实现 action 离线评估函数。
3. 实现 `generate_dl_dataset.py`。
4. 生成第一版训练/验证/测试数据。
5. 实现 MLP 模型和 `train_dl_policy.py`。
6. 实现 `DeepLearningOperatorSelector`。
7. 接入 `run_vns`，形成 `DL-VNS`。
8. 跑小规模 benchmark。
9. 跑原 28 工件多 seed 实验。
10. 根据结果决定报告中作为主结果还是扩展探索。

## 10. 风险

- 数据量不足：模型可能学不到稳定策略。
- 标签噪声较大：同一状态下 action 效果受随机 shaking 影响。
- 特征太粗：只用统计特征可能无法表达序列结构。
- 训练耗时：离线评估每个 action 需要多次 shaking + local search。
- 过拟合小实例：小规模效果好，不代表 28 工件一定提升。

控制方法：

- 保留 VNS/Q-VNS 作为 fallback。
- 先用小模型和少量特征。
- 用 instance-level split 做验证。
- 报告中区分“已证明有效的主算法”和“探索性 DL 增强”。
