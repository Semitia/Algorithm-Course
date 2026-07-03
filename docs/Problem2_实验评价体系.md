# Problem 2 实验评价体系

## 1. 关于当前 Deep Learning 结果的定位

当前项目中的 `DL-VNS` 不应写成“深度学习已经显著提升算法性能”。更准确的表述是：

```text
本文实现了一个可复现的 Deep Learning 增强接口，将神经网络作为 VNS 中的 shaking 算子选择器。当前模型使用小规模监督数据训练，实验结果表明该接口可以稳定接入主算法，并在测试实例上保持与 VNS/Q-VNS 相近的解质量，但尚未形成充分证据说明其显著优于传统 VNS。
```

它跑得快的原因主要有三点：

- 模型是轻量 MLP，不是 Transformer、GNN 或强化学习大模型。
- 训练目标是“选择 shaking 算子”，不是直接生成完整 28 工件排序。
- 当前数据集规模较小，只用于验证工程闭环和初步效果；本次生成的数据只有几十条监督样本，因此数据生成和模型训练都会很快。

这里需要区分两种“快”：

- 算法搜索快：指 VNS/DL-VNS 在给定时间内能否更快接近好解。
- 训练流水线快：指生成训练样本、训练神经网络本身耗时短。

本次“快”主要是第二种。它说明代码链路可运行，但不说明深度学习已经充分训练，也不说明模型已经带来稳定提升。若按计划扩展到数千到上万条样本，数据生成会明显变慢，因为每个样本都要对多个 action 反复执行 shaking 和 local search。

因此它更像一个轻量学习型调度模块，而不是大规模深度学习求解器。这里的“深度学习增强”应作为可扩展接口和探索性结果来写，避免夸大。

## 2. 为什么不能只看最优 Cmax

调度元启发式算法具有随机性。单次最优值只能说明某次运行找到了好解，不能完整说明算法质量。较成熟的比较通常同时关注：

- 解质量：是否能得到更小的 `Cmax`。
- 稳定性：多次运行结果是否波动小。
- 鲁棒性：在不同实例上是否都不差。
- 收敛效率：是否更快接近好解。
- 计算代价：是否用更长时间换来微小改进。
- 统计可信度：多次 seed 的差异是否足以支持结论。

对于本项目，`Cmax = 560` 可能已经是当前算子体系短时间内很难突破的局部最优或强可行解。此时评价重点应从“是否继续降低 1 个单位”扩展到“算法是否更稳、更快、更可靠”。

## 3. 推荐指标

### 3.1 Best / Mean / Worst / Std

对每个算法运行多个 seed，记录：

```text
best_cmax
mean_cmax
worst_cmax
std_cmax
```

含义：

- `best_cmax` 表示算法潜力。
- `mean_cmax` 表示平均表现。
- `worst_cmax` 表示坏情况下的表现。
- `std_cmax` 表示稳定性。

如果两个算法 best 都是 560，但一个经常跑到 560，另一个多数停在 561，那么前者仍然更好。

### 3.2 Gap to Reference / RPD

若已知最优值或参考最优值 `BKS`，使用相对偏差：

```text
RPD = (Cmax - BKS) / BKS * 100%
```

其中 `BKS` 可以来自：

- OR-Tools 在小规模实例上的最优解；
- 当前所有算法所有 seed 中找到的最好解；
- CP-SAT 或文献给出的参考解；
- 对原 28 工件实例，当前可暂用 `BKS = 560` 作为 best-known solution。

RPD 比原始 `Cmax` 更适合跨实例比较，因为不同实例的目标值规模不同。

### 3.3 Hit Count / Hit Rate

统计算法在多次运行中命中参考最优值的次数：

```text
hit_count = number of runs with Cmax == BKS
hit_rate = hit_count / number_of_runs
```

如果 VNS 和 DL-VNS 的 best 都是 560，但 DL-VNS 的 hit rate 更高，可以说明 DL 策略提高了达到好解的稳定性。

### 3.4 Time to Target

设定目标值，例如：

```text
Cmax <= 560
Cmax <= 561
gap <= 0.5%
```

记录每次运行首次达到目标的时间或迭代数。这个指标适合评价收敛效率。

如果两个算法最后都能到 560，但一个 2 秒达到，另一个 10 秒达到，那么前者的搜索效率更高。

### 3.5 Convergence Curve / AUC

收敛曲线记录每轮迭代后的 best-so-far `Cmax`。除了画图，还可以计算曲线面积：

```text
AUC = sum(best_history over iterations or time)
```

在最小化问题中，AUC 越小，说明算法在整个搜索过程中更早获得好解。

本项目已有 `outputs/convergence.csv` 和 `outputs/convergence.png`，后续可进一步加入 AUC 指标。

### 3.6 Operator Usage / Improvement Rate

对 VNS/Q-VNS/DL-VNS，记录每类 shaking 的：

```text
usage_count
success_count
improvement_rate = success_count / usage_count
strong_shake_count
```

该指标用于解释算法行为。特别是 DL-VNS，需要观察模型是否只学会选择单一算子。如果模型长期只选 action 0，说明当前训练数据或特征还不足以支撑真正的自适应策略。

## 4. 推荐实验设计

### 4.1 小规模可验证 benchmark

使用：

```text
docs/benchmarks/small_pfsp/*.json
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
mean_rpd_percent
max_rpd_percent
hit_reference_count
hit_reference_rate
mean_time
```

小规模实例的重点不是追求复杂模型，而是验证算法至少不劣于基本 VNS，并能命中 OR-Tools 参考解。

### 4.2 原 28 工件实例多 seed 实验

建议至少运行：

```text
seed = 0..9
time_limit = 12s 或 20s
```

记录：

```text
best_cmax
mean_cmax
worst_cmax
std_cmax
mean_rpd_percent, with BKS = 560
hit_rate for Cmax = 560
mean_time
operator_usage
convergence_curve
```

如果时间允许，可增加到 20 或 30 个 seed，使均值和方差更可信。

### 4.3 消融实验

为了说明每个模块的贡献，建议使用以下层级：

```text
Constrained NEH
NEH + Local Search
VNS
Q-VNS
DL-VNS
```

这样可以回答：

- NEH 相比简单规则提升多少；
- local search 带来多少提升；
- VNS 是否继续改善局部最优；
- Q-learning / DL 是否改善算子选择；
- DL 若没有提升，也能作为探索性接口合理呈现。

## 5. 当前结果应如何解释

当前实验中，DL-VNS 能稳定接入并得到 `Cmax = 560/561` 附近的解，小规模 benchmark 上与 VNS/Q-VNS 持平。这说明：

- DL 接口工程上可行；
- 监督标签和模型加载流程可复现；
- 当前模型没有破坏 VNS 的解质量；
- 但尚不能证明 DL-VNS 显著优于 VNS/Q-VNS。

当前模型还存在明显不足：

- 训练样本数量偏少；
- 特征主要是统计特征，没有直接编码工件排列结构；
- MLP 容量较小；
- 原 28 工件只有一个真实实例，难以支撑深度模型泛化；
- 当前模型可能偏向少数 action，算子多样性不足。

报告中建议写为：

```text
Deep Learning 部分作为学习型算子选择接口和探索性增强模块。实验结果表明，该模块在不破坏原有 VNS 可解释性的前提下，可以稳定接入并保持接近当前最好解的结果。受训练数据规模和特征表达限制，当前 DL-VNS 尚未稳定超过 VNS/Q-VNS，因此本文将其作为可扩展方向，而不作为主要性能提升来源。
```

## 6. 本项目新增分析脚本

新增脚本：

```bash
python src/analyze_results.py --reference-cmax 560
```

输出：

```text
outputs/experiment_analysis.csv
outputs/small_benchmark_analysis.csv
```

其中：

- `experiment_analysis.csv` 面向原 28 工件实例，使用 `BKS = 560` 计算 RPD 和 hit rate。
- `small_benchmark_analysis.csv` 面向小规模 benchmark，使用 OR-Tools/参考解计算 RPD 和 hit rate。

## 7. 文献中的常见做法

结合 `docs/articles` 中几篇 VNS/混合元启发式论文，较成熟的评价方式通常包括：

- 固定时间预算下多次运行。Hemmelmayr 等人的 VNS 论文对每个实例运行多次，并设置统一时间限制。
- 报告 best、average、standard deviation 和 average time。对于随机算法，只报单次最好值不充分。
- 使用 best-known solution、optimal solution 或 lower bound 计算 percent deviation / gap。
- 统计命中最优或参考解的次数，例如 `# opt found`、`# best found`。
- 在调参和消融中比较不同算法配置的平均 rank 或箱线图，而不是只看一个实例。
- 对混合算法，报告各阶段带来的 improvement%，例如初始解到 VNS、VNS 到最终精确优化模块的改进比例。

因此，本项目最终采用：

```text
best / mean / worst / std
RPD to BKS
gap to lower bound
hit count / hit rate
mean time
time-to-target
ablation across algorithm modules
```

这套指标能同时评价解质量、稳定性、速度、随机性和模块贡献。
