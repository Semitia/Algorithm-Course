# Problem 2 作业调度问题报告草稿

## 1. 题目选择与问题建模

本项目选择课程作业中的 **Problem 2: job scheduling problem**。题目给出 28 个工件和 8 台机器，每个工件都必须依次经过机器 1 到机器 8；同一台机器同一时刻只能加工一个工件；所有机器上的工件加工顺序必须完全一致。因此，该问题可以建模为带前后约束的置换流水车间调度问题（Permutation Flow Shop Scheduling Problem, PFSP）。

解用一个包含 1 到 28 的工件排列表示：

```text
pi = (pi_1, pi_2, ..., pi_28)
```

对给定排列 `pi`，第 `i` 个位置的工件在第 `k` 台机器上的完工时间递推为：

```text
C[i][k] = max(C[i-1][k], C[i][k-1]) + p[pi_i][k]
```

边界条件为：

```text
C[0][k] = 0
C[i][0] = 0
```

目标函数是最小化最后一个工件在第 8 台机器上的完工时间：

```text
minimize Cmax = C[28][8]
```

题目还有一个重要前后约束：集合 `A = {1,2,3,4,5}` 中任意工件都不能排在集合 `B = {11,22,23,24,25,28}` 中任意工件之后。程序中使用如下等价条件快速检查：

```text
max(position(a), a in A) < min(position(b), b in B)
```

## 2. 解编码与可行性处理

本项目采用自然排列编码。例如：

```text
2-17-12-13-3-5-10-...-20-18
```

每个数字代表一个工件编号。该编码与题目要求一致，因为所有机器共享同一加工顺序。

可行性处理分为三层：

- 排列检查：判断是否恰好包含 1 到 28 的所有工件。
- 前后约束检查：判断 `A` 中工件是否全部位于 `B` 中工件之前。
- 修复操作：若扰动后违反前后约束，则保持原序列中的相对顺序，将序列重组为 `A -> middle -> B`。

这种处理方式能保证每次评价的解都是满足题目要求的加工序列。

## 3. 算法设计

### 3.1 基线算法

首先实现若干简单基线，用来衡量复杂算法的实际贡献：

- `Original`：原始顺序 `1-2-...-28`。
- `SPT`：按总加工时间升序排序后修复约束。
- `LPT`：按总加工时间降序排序后修复约束。
- `Random`：随机排列后修复约束。
- `Random best`：多次随机可行解中取最好结果。

### 3.2 约束 NEH 构造启发式

NEH 是 PFSP 中常用且效果较好的构造启发式。本项目使用带前后约束的 NEH：

1. 计算每个工件在 8 台机器上的总加工时间。
2. 按总加工时间降序排列工件。
3. 从空序列开始逐个插入工件。
4. 对当前工件枚举所有插入位置。
5. 只保留满足前后约束的候选序列。
6. 选择当前 `Cmax` 最小的插入位置。

### 3.3 局部搜索

局部搜索使用 first improvement 策略，依次尝试三类邻域：

- insertion：取出一个工件并插入另一位置。
- swap：交换两个工件位置。
- block insertion：移动连续工件块。

若某一邻域找到更优解，则接受该解并从第一个邻域重新开始搜索。所有候选解都会经过可行性检查或修复。

### 3.4 VNS 主算法

VNS 从 `NEH + Local Search` 得到的初始解出发，在迭代中重复执行：

```text
ChooseNeighbourhood -> Shaking -> LocalSearch -> Update
```

使用的 shaking 算子包括：

- remove-2 + greedy insert
- remove-3 + greedy insert
- remove-4 + greedy insert
- swap shaking
- block shaking
- mixed shaking
- 停滞时的 strong shaking

普通 VNS 使用历史成功次数自适应选择 shaking 算子。若某个算子产生改进，则增加其成功计数，从而提高后续被选择的概率。

### 3.5 Q-VNS

Q-VNS 使用 Q-learning 选择 shaking 算子。状态简化为 4 类：获得新的全局最优解、改善当前解、接近当前解、停滞或明显变差。奖励设计为：刷新全局最优 `+10`，改善当前解 `+3`，持平 `0`，变差或被拒绝为负值。Q-learning 不直接生成排列，只调节 VNS 中的扰动算子。

### 3.6 DL-VNS

DL-VNS 使用监督学习训练一个 MLP 算子选择器。输入为 VNS 当前状态统计特征，包括：

```text
n_jobs, n_machines, current_cmax, best_cmax,
no_improve_count, last_action, last_reward,
iteration_ratio, strong_shake_available,
machine workload statistics,
processing time statistics,
shaking success / usage counts
```

输出为 7 类 shaking action。模型结构为：

```text
Input -> Linear(64) -> ReLU -> Dropout(0.1)
      -> Linear(32) -> ReLU -> Linear(7)
```

训练数据由模拟得到：对同一个搜索状态，分别尝试多个 action，经 shaking 和 local search 后计算改进值，选择平均效果较好的 action 作为监督标签。

本轮较完整的 DL 数据规模为：

```text
train = 2180
valid = 480
test  = 480
total = 3140
```

由于标签中 action 0 占比较高，训练时使用 class-balanced cross entropy，避免模型退化为只选择多数类算子。最终测试集指标为：

```text
test accuracy     = 0.5688
test top-2        = 0.8083
test mean regret  = 0.9771
```

## 4. 实验评价体系

参考 `docs/articles` 中 VNS 和混合元启发式论文的常见做法，本项目使用以下指标：

- `best / mean / worst / std`：多 seed 下的解质量和稳定性。
- `RPD`：相对 best-known solution 的偏差。
- `gap to lower bound`：相对下界的偏差。
- `hit count / hit rate`：达到参考好解的次数和比例。
- `time-to-target`：首次达到给定目标值所需时间。
- 消融实验：逐层比较 NEH、局部搜索、VNS、Q-VNS、DL-VNS 的贡献。

机器总工作量为：

```text
[443, 443, 458, 379, 423, 429, 424, 362]
```

因此一个简单下界为：

```text
LB = 458
```

该下界较松，仅用于参考 gap，不代表最优值已经接近 458。

## 5. 最终结果与消融实验

最终消融实验使用：

```bash
conda activate DeepLearning
python src/final_ablation_experiment.py --seed-count 50 --time-limit 8
```

其中 VNS、Q-VNS、DL-VNS 各运行 50 个 seed，每次 8 秒。结果如下：

| Algorithm | Best Cmax | Mean Cmax | Worst Cmax | Std | Mean Time(s) |
|---|---:|---:|---:|---:|---:|
| Original | 806 | 806 | 806 | 0.00 | 0.0001 |
| SPT | 778 | 778 | 778 | 0.00 | 0.0002 |
| LPT | 846 | 846 | 846 | 0.00 | 0.0002 |
| Random best | 718 | 718 | 718 | 0.00 | 0.0164 |
| Constrained NEH | 571 | 571 | 571 | 0.00 | 0.0246 |
| NEH + Local Search | 561 | 561 | 561 | 0.00 | 0.4347 |
| Random | 718 | 802.02 | 898 | 40.81 | 0.0002 |
| VNS | 559 | 560.46 | 561 | 0.54 | 8.7606 |
| Q-VNS | 557 | 560.52 | 561 | 0.73 | 8.5506 |
| DL-VNS | 559 | 560.38 | 561 | 0.60 | 8.9953 |

8 秒预算下，Q-VNS 找到本轮最好结果 `557`；DL-VNS 的平均 `Cmax` 略低，且达到 `Cmax <= 560` 的次数最多；VNS 的表现与二者非常接近。

此外，在 12 秒代表性运行中，VNS 的 seed 8 找到当前 best-known solution：

```text
Best Cmax = 554
Sequence = 2-17-12-13-3-5-10-26-21-9-6-4-1-11-28-14-7-22-15-19-23-25-8-24-27-16-20-18
Feasible = True
Gap to LB = (554 - 458) / 458 * 100% = 20.96%
```

这说明传统 VNS 保留了较强的随机探索能力，较长时间预算下仍可能找到更深的好解。

## 6. Time-to-target 实验

为进一步观察搜索效率，补充 time-to-target 实验：

```bash
python src/time_to_target_experiment.py --seed-count 30 --time-limit 12 --targets 560 559 557
```

结果如下：

| Algorithm | Target | Hit Count | Hit Rate | Mean Hit Time(s) | Best Final |
|---|---:|---:|---:|---:|---:|
| VNS | 560 | 18/30 | 0.6000 | 6.3446 | 554 |
| Q-VNS | 560 | 14/30 | 0.4667 | 5.6574 | 557 |
| DL-VNS | 560 | 23/30 | 0.7667 | 7.3680 | 556 |
| VNS | 559 | 4/30 | 0.1333 | 8.2759 | 554 |
| Q-VNS | 559 | 3/30 | 0.1000 | 9.3406 | 557 |
| DL-VNS | 559 | 4/30 | 0.1333 | 9.3271 | 556 |
| VNS | 557 | 1/30 | 0.0333 | 8.4992 | 554 |
| Q-VNS | 557 | 1/30 | 0.0333 | 9.8410 | 557 |
| DL-VNS | 557 | 1/30 | 0.0333 | 13.8660 | 556 |

该结果说明：

- 若目标为 `Cmax <= 560`，DL-VNS 的命中率最高，短时稳定性较好。
- Q-VNS 在命中 `560` 的运行中平均更快。
- 当目标收紧到 `559` 或 `557` 后，三种算法命中率都较低，深层好解主要依赖随机搜索路径。
- VNS 找到当前 best-known `554`，说明其长时探索潜力仍最强。

## 7. 参考验证

项目中实现了 OR-Tools CP-SAT 参考模型，用于验证建模与产生参考解。此前 60 秒运行曾找到 `Cmax = 560` 的可行解，并给出 best bound `493`，但未证明最优。后续元启发式搜索找到了 `Cmax = 554`，说明 CP-SAT 在有限时间内只能作为参考验证，不能作为本问题的最终最优性证明。

若需要严格证明全局最优，需要更长时间的 CP-SAT 或使用商用求解器进一步验证。

## 8. 图表说明

报告可使用以下图表：

- `outputs/gantt.png`：当前 best-known `Cmax = 554` 的甘特图。
- `outputs/final_ablation_comparison.png`：最终消融实验算法对比图。
- `outputs/representative_convergence.png`：VNS/Q-VNS/DL-VNS 代表性收敛曲线。
- `outputs/convergence.png`：主程序生成的收敛曲线。

![Gantt](../outputs/gantt.png)

![Final Ablation Comparison](../outputs/final_ablation_comparison.png)

![Representative Convergence](../outputs/representative_convergence.png)

## 9. 结论

本项目将 Problem 2 建模为带前后约束的 PFSP，并实现了从简单规则、约束 NEH、局部搜索到 VNS、Q-VNS、DL-VNS 的完整算法体系。

实验表明，约束 NEH 能将 `Cmax` 从原始顺序的 806 降到 571，局部搜索进一步降到 561；VNS、Q-VNS、DL-VNS 都能稳定达到 560 左右。最终当前 best-known solution 由 VNS 在 12 秒代表性运行中找到，`Cmax = 554`。

学习增强部分的结论需要客观表述：Q-VNS 和 DL-VNS 在短时稳定性、目标命中率方面有一定价值，DL-VNS 在 `Cmax <= 560` 的命中率最高；但当前最优潜力仍来自传统 VNS 的随机探索。由于只有一个真实 28 工件实例，且 DL 特征主要为统计特征，深度学习模块更适合作为探索性增强接口，不宜作为主要性能来源。

最终提交解为：

```text
2-17-12-13-3-5-10-26-21-9-6-4-1-11-28-14-7-22-15-19-23-25-8-24-27-16-20-18
Cmax = 554
```

## 10. 主要源码文件

- `src/data.py`：加工时间、工件集合、机器集合、前后约束集合。
- `src/constraints.py`：排列检查、前后约束检查、解修复。
- `src/evaluator.py`：完工时间表、makespan、甘特图所需起止时间、下界。
- `src/heuristics.py`：baseline、约束 NEH、NEH + 局部搜索。
- `src/neighborhoods.py`：邻域移动、扰动、贪婪重构、局部搜索。
- `src/ig_vns.py`：VNS 主算法、状态特征、target hit time 记录。
- `src/qlearning.py`：Q-learning 算子选择器。
- `src/dl_policy.py`：MLP 算子选择器与模型加载。
- `src/generate_dl_dataset.py`：监督学习数据生成。
- `src/train_dl_policy.py`：DL 模型训练。
- `src/final_ablation_experiment.py`：最终消融实验。
- `src/time_to_target_experiment.py`：time-to-target 实验。
- `src/plot_representative_convergence.py`：代表性收敛曲线。
- `src/visualize.py`：甘特图、收敛曲线、对比图。
- `src/main.py`：命令行主入口。

## 11. 参考文献

1. Nawaz, M., Enscore, E. E., Ham, I. A. A heuristic algorithm for the m-machine, n-job flow-shop sequencing problem. Omega, 1983.
2. Hemmelmayr, V., Schmid, V., Blum, C. Variable neighbourhood search for the variable sized bin packing problem. Computers & Operations Research, 2012.
3. Fernandez-Viagas, V., Ruiz, Framinan. A new vision of approximate methods for the permutation flowshop to minimise makespan. European Journal of Operational Research, 2017.
4. Karimi-Mamaghan et al. Learning to select operators in meta-heuristics: An integration of Q-learning into the iterated greedy algorithm for the permutation flowshop scheduling problem. European Journal of Operational Research, 2023.
5. 课程 PPT：机器学习与优化算法相关章节。
