# Problem 2 作业调度问题报告草稿

## 1. 问题选择与建模

本项目选择 Problem 2：job scheduling problem。该问题可建模为带额外前后约束的置换流水车间调度问题（Permutation Flow Shop Scheduling Problem, PFSP）。共有 28 个工件、8 台机器。每个工件都必须依次经过机器 1 到机器 8，且所有机器上的工件加工顺序一致，因此解可以直接表示为一个包含 1 到 28 的工件排列。

目标是最小化最后一台机器上最后一个工件的完工时间，即 makespan，记为 `Cmax`。题目还要求集合 `A = {1,2,3,4,5}` 中任一工件不能排在集合 `B = {11,22,23,24,25,28}` 中任一工件之后。实现中使用如下等价约束快速检查：

```text
max(position(a), a in A) < min(position(b), b in B)
```

给定工件序列 `pi` 后，完工时间递推为：

```text
C[i][k] = max(C[i-1][k], C[i][k-1]) + p[pi_i][k]
```

其中 `i` 是序列中的工件位置，`k` 是机器编号。边界条件为 `C[0][k]=0`、`C[i][0]=0`。

## 2. 编码与约束处理

本项目采用自然排列编码，例如：

```text
17-12-2-3-...-16-18
```

每个数字表示一个工件编号。该编码和题目中的“所有机器上使用同一加工顺序”一致，评价函数只需要按该排列递推 28 x 8 的完工时间表。

约束处理分为三类：

- 完整解检查：判断是否为 1 到 28 的排列，并检查 A/B 前后约束。
- 插入构造检查：在 NEH 插入阶段，只接受满足当前部分序列前后关系的候选。
- 扰动修复：随机扰动或交换后若产生不满足前后关系的完整序列，则按原序列中的相对顺序重排为 `A -> middle -> B`。

## 3. 算法设计

### 3.1 Baseline

实现了以下基准算法：

- Original：原始顺序 `1-2-...-28`。
- SPT：按工件总加工时间升序排列后修复约束。
- LPT：按工件总加工时间降序排列后修复约束。
- Random：多次随机排列后修复约束，取最好结果。

这些方法用于观察简单规则的效果，并为后续启发式算法提供对照。

### 3.2 约束 NEH 启发式

NEH 是 PFSP 中常用且效果较好的构造启发式。步骤如下：

1. 计算每个工件在 8 台机器上的总加工时间。
2. 按总加工时间降序排列工件。
3. 从空序列开始，依次插入工件。
4. 对每个工件枚举所有插入位置。
5. 只保留满足 A/B 前后关系的候选部分序列。
6. 选择当前 `Cmax` 最小的插入位置。

### 3.3 局部搜索 LocalSearch

按照 VNS 文献中的常用口径，局部搜索是 `LocalSearch(x')`，输入是 shaking 之后得到的邻居解，输出是在局部邻域下不能继续改进的解。本文局部搜索使用 first improvement 策略，依次检查以下邻域：

- insertion：取出一个工件并插入到另一个位置。
- swap：交换两个工件。
- block insertion：移动连续工件块。

如果某个邻域找到更小的 `Cmax`，立即接受该解，并重新从第一个邻域开始搜索；如果当前邻域没有改进，则切换到下一个邻域。所有候选完整序列都经过可行性检查或修复，保证输出满足 A/B 前后约束。

### 3.4 VNS 主算法

本文主算法改为与 Hemmelmayr et al. (2012) 的 VNS 口径一致：先选择 shaking 邻域，在该邻域内随机产生邻居解，然后对邻居解执行局部搜索。流程为：

1. 使用 `NEH + Local Search` 生成初始解 `x`。
2. `ChooseNeighbourhood`：根据各 shaking 邻域过去的成功次数选择邻域 `k`。初始时每个邻域计数为 1，之后若该邻域产生的局部搜索结果改进当前解，则对应计数加 1。
3. `Shaking(x, k)`：在第 `k` 个 shaking 邻域中随机产生邻居解 `x'`。
4. `LocalSearch(x')`：使用 3.3 节的局部搜索得到局部最优解 `x''`。
5. `NeighbourhoodChange`：若 `Cmax(x'') < Cmax(x)`，则令 `x = x''`；否则保留原当前解。
6. 记录当前最优解和收敛曲线。

本文使用 6 类 shaking 邻域：

- remove-2 + greedy insert
- remove-3 + greedy insert
- remove-4 + greedy insert
- swap shaking
- block shaking
- mixed shaking

其中前三类先随机移除若干工件，再按最小 `Cmax` 的位置逐个贪心插回；后三类分别使用交换、块移动以及混合移除-重构产生随机邻居。

### 3.5 Q-learning 邻域选择接口

课程 PPT part3 中介绍了 Q-learning 选择元启发式算子的案例。基于同一思想，本文实现了 `Q-VNS`：基础 VNS 使用成功次数轮盘选择 shaking 邻域，`Q-VNS` 则用 Q-learning 选择 shaking 邻域。局部搜索和接受准则保持不变。

状态使用 4 类搜索状态：

- 0：得到新的全局最优解。
- 1：优于当前解但未刷新全局最优。
- 2：接近当前解。
- 3：搜索停滞或明显变差。

动作对应 6 类 shaking 邻域，与 3.4 节一致。奖励设计为：刷新全局最优 `+10`，改进当前解 `+3`，持平 `0`，较差且未接受 `-3`。当前数据规模较小，Q-learning 主要作为增强型邻域选择接口；如果后续有多实例训练数据，可以替换为更稳定的学习策略。

同时保留了 `DeepPolicyStub`，用于后续接入神经网络策略。

## 4. 实验结果

实验环境为 Python，命令如下：

```bash
conda activate DeepLearning
python src/main.py --mode final --time-limit 12 --seed 0
```

机器总负载为：

```text
[443, 443, 458, 379, 423, 429, 424, 362]
```

因此简单下界为：

```text
LB = 458
```

短时重复实验的算法对比结果如下。表中 VNS 与 Q-VNS 使用较短单次时间，主要用于观察稳定性；最终解使用 12 秒主运行结果。

| Algorithm | Best Cmax | Mean Cmax | Worst Cmax | Std | Mean Time(s) |
|---|---:|---:|---:|---:|---:|
| Original | 806 | 806 | 806 | 0.0 | 0.0003 |
| SPT | 778 | 778 | 778 | 0.0 | 0.0003 |
| LPT | 846 | 846 | 846 | 0.0 | 0.0004 |
| Random best | 718 | 718 | 718 | 0.0 | 0.0036 |
| Constrained NEH | 571 | 571 | 571 | 0.0 | 0.0479 |
| NEH + Local Search | 561 | 561 | 561 | 0.0 | 0.5923 |
| Random | 718 | 798.9 | 898 | 56.54 | 0.0003 |
| VNS | 561 | 561 | 561 | 0.0 | 6.3971 |
| Q-VNS | 561 | 561 | 561 | 0.0 | 6.6769 |

在 12 秒最终运行中，最优解由 `VNS` 得到：

```text
17-2-12-3-6-5-4-15-1-28-23-14-19-25-24-11-13-10-26-21-9-27-7-8-20-22-18-16
```

对应结果：

```text
Cmax = 560
Feasible = True
Gap to lower bound = 22.27%
```


## 5. OR-Tools CP-SAT 精确验证器

为了给启发式算法提供更强的参考，本项目新增了 OR-Tools CP-SAT 验证器。使用方式为：

```bash
conda activate DeepLearning
python src/main.py --mode exact --time-limit 60 --workers 8
```

建模方式如下：

- `job_at_pos[i]` 表示排列第 `i` 个位置上的工件；
- `pos_of_job[j]` 表示工件 `j` 在排列中的位置；
- 使用 `AddInverse(job_at_pos, pos_of_job)` 保证二者互为逆映射，也就保证得到的是完整排列；
- 对所有 `a in A, b in B` 添加 `pos_of_job[a] < pos_of_job[b]`；
- 用 `AddElement` 根据当前位置工件编号读取对应机器加工时间；
- 用 PFSP 完工时间递推约束计算 `Cmax`，并最小化最后位置、最后机器的完工时间。

60 秒运行结果如下：

```text
Status = FEASIBLE
Objective = 560
Best bound = 493
Gap = 11.9643%
Feasible = True
```

CP-SAT 找到的参考序列为：

```text
17-12-2-3-6-5-4-1-28-14-19-25-23-24-15-11-13-10-26-21-9-27-7-8-20-22-18-16
```

该结果说明：开源工业级求解器在 60 秒内也找到了 `Cmax = 560` 的可行解，与本项目 VNS 的最好结果一致；但当前下界为 `493`，状态为 `FEASIBLE`，因此还不能声称已经证明全局最优。若需要严格证明最优，可继续增加运行时间，或使用 IBM CP Optimizer、Gurobi、CPLEX、FICO Xpress 等商业求解器进一步验证。

## 6. 图表输出

程序自动生成以下图表，可直接插入最终 Word 报告：

- `outputs/gantt.png`：最终解甘特图。
- `outputs/convergence.png`：VNS 与 Q-VNS 收敛曲线。
- `outputs/comparison.png`：算法对比图。

![Gantt](../outputs/gantt.png)

![Convergence](../outputs/convergence.png)

![Comparison](../outputs/comparison.png)

## 7. 结论

简单规则算法中，Random、SPT、LPT 与原始顺序相比仍有较大差距。约束 NEH 将 `Cmax` 降到 571，说明针对 PFSP 的构造启发式非常有效。加入插入局部搜索后进一步降到 561。最终 VNS 在 12 秒运行中得到 `Cmax = 560` 的可行解，优于已有 NEH 局部搜索结果。

Q-VNS 已实现 Q-learning shaking 邻域选择框架，可输出 Q 表、邻域使用次数和改进次数。受单实例规模与运行时间影响，本次短时重复实验中 Q-VNS 与基础 VNS 差距不大，但它提供了与课程“机器学习和优化算法结合”主题一致的扩展方向。

## 8. 主要源码文件

- `src/data.py`：加工时间、工件集合、机器集合、前后约束集合。
- `src/constraints.py`：排列检查、前后约束检查、序列修复。
- `src/evaluator.py`：完工时间表、开始/结束时间表、makespan、下界。
- `src/heuristics.py`：baseline、约束 NEH、NEH + 局部搜索。
- `src/neighborhoods.py`：插入、交换、块移动、贪心重构和局部搜索。
- `src/ig_vns.py`：VNS 主算法，包括邻域选择、shaking、局部搜索和更新。
- `src/qlearning.py`：Q-learning shaking 邻域选择器。
- `src/dl_policy.py`：DeepLearning 策略接口 stub。
- `src/experiments.py`：重复实验与 CSV 输出。
- `src/visualize.py`：甘特图、收敛图、对比图。
- `src/main.py`：命令行入口。

## 9. 参考资料

1. Nawaz, M., Enscore, E. E., Ham, I. A heuristic algorithm for the m-machine, n-job flow-shop sequencing problem. Omega, 1983.
2. Hemmelmayr, V., Schmid, V., Blum, C. Variable neighbourhood search for the variable sized bin packing problem. Computers & Operations Research, 2012.
3. Fernandez-Viagas, V., Ruiz, R., Framinan, J. M. A new vision of approximate methods for the permutation flowshop to minimise makespan. European Journal of Operational Research, 2017.
4. Karimi-Mamaghan, M., Mohammadi, M., Pasdeloup, B., et al. Learning to select operators in meta-heuristics: An integration of Q-learning into the iterated greedy algorithm for the permutation flowshop scheduling problem. European Journal of Operational Research, 2023.
5. 课程 PPT：`ch13 机器学习和优化算法结合-2026-part2.pdf`、`ch13 机器学习和优化算法结合-2026-part3.pdf`。
