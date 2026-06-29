# 问题 2 前期方案调研

## 1. 问题识别

本题属于 **Permutation Flow Shop Scheduling Problem, PFSP**：

- 工件数：28；
- 机器数：8；
- 每个工件必须按机器 `1 -> 2 -> ... -> 8` 加工；
- 所有机器上的工件顺序相同，即只需决定一个全局排列；
- 目标：最小化最后一台机器上最后一个工件的完工时间 `Cmax`；
- 额外约束：集合 `A = {1,2,3,4,5}` 中任意工件不能排在集合 `B = {11,22,23,24,25,28}` 中任意工件之后。等价地，最终排列中所有 `A` 工件都必须位于所有 `B` 工件之前。

给定排列 `pi = [pi_1, ..., pi_n]` 后，可用动态规划递推计算完工时间：

```text
C[i][k] = max(C[i-1][k], C[i][k-1]) + p[pi_i][k]
```

其中 `i` 是排列中的第 `i` 个工件，`k` 是第 `k` 台机器。目标值为 `C[n][8]`。

本题规模不大，但 PFSP 在机器数大于 2 时通常为 NP-hard，因此高分路线应避免只写一个简单贪心，而应采用“强构造启发式 + 元启发式局部搜索 + 精确模型/下界验证 + 机器学习或自适应机制”的组合。

## 2. 文献与资料结论

### 2.1 PFSP 经典启发式

NEH 启发式是 PFSP makespan 目标中非常经典、常用的构造启发式。其基本思想是：

1. 按每个工件在所有机器上的总加工时间降序排序；
2. 逐个插入工件；
3. 每次选择使当前部分排列 `Cmax` 最小的位置。

本题可以做约束版 NEH：插入时只枚举满足 `A` 在 `B` 前的可行位置，或插入后用 repair 机制修复。

参考：Nawaz, Enscore, Ham 的 NEH 原始论文；近年 PFSP 文献仍常把 NEH 作为强初始解。Ruiz 与 Stutzle 的 Iterated Greedy 论文也以 NEH 作为重要初始解来源。

### 2.2 Iterated Greedy, IG

Ruiz 与 Stutzle 2007 年提出的 Iterated Greedy 被广泛认为是 PFSP makespan 问题上的强基线。其典型流程：

1. 用 NEH 得到初始解；
2. destruction：从当前排列中移除 `d` 个工件；
3. construction：将移除工件逐个重新插入最优位置；
4. local search：插入邻域、交换邻域或块移动邻域改进；
5. acceptance：类似模拟退火，既接受改进解，也以一定概率接受劣解以跳出局部最优。

本题很适合 IG，因为：

- 单个解编码简单，就是 28 个工件的排列；
- `Cmax` 评估非常快；
- 约束 repair 容易实现；
- 报告中可以清楚说明 destruction、construction、local search 和 acceptance 的设计。

### 2.3 VNS / ILS / Tabu Search

VNS 的优势是可以系统切换邻域，例如：

- insertion：取出一个工件插入另一位置；
- swap：交换两个工件；
- block insertion：移动连续工件块；
- reverse / 2-opt-like：反转一段序列；
- constrained block：优先移动 `A`、`B` 附近的关键工件。

本题中推荐把 VNS 作为 IG 的 local search 层，而不是单独写一个很重的 VNS。这样报告结构更自然：`NEH -> IG -> VNS local improvement`。

### 2.4 精确模型与验证

可建立 MILP 或 CP-SAT 模型用于：

- 验证启发式解的可行性；
- 在有限时间内尝试证明最优或给出下界；
- 作为报告中的“数学模型”部分，提高完整性。

CP-SAT 的建模思想是使用 interval variables 表示工序，使用 no-overlap 约束表示一台机器同一时间只能加工一个任务，并用 precedence 约束表示每个工件的机器顺序。Google OR-Tools 官方资料把 job shop scheduling 描述为最小化 makespan，并包含任务前后约束和机器互斥约束；CP-SAT 也明确要求模型使用整数变量。

不过本题有 permutation 约束，启发式求解更直接。精确模型可作为验证器和对照，不建议把全部精力押在精确求解上。

### 2.5 机器学习结合点

课件 `ch13 机器学习和优化算法结合-2026-part2.pdf` 将机器学习与元启发式结合分为：算法选择、适应度评估、初始化、进化、参数设定和合作。对本题最实际的有三类：

1. **初始化增强**：从随机扰动算例、相似算例或多次搜索优解中学习“哪些工件倾向于靠前/相邻”，生成更好的初始解。
2. **算子选择**：在 IG/VNS 中动态选择 insertion、swap、block move、destroy size 等算子。
3. **参数控制**：动态调整 destruction size `d`、模拟退火温度 `T`、各邻域搜索比例。

课件 part3 明确引用了 Karimi-Mamaghan 等 2023 年 EJOR 论文，该论文将 Q-learning 集成到 IG 中，用于 PFSP 的扰动算子选择；其结论是 Q-learning 版本在解质量、收敛速度和计算开销方面优于非学习版本与多种已有算法。

因此本项目可以采用轻量 Q-learning / adaptive operator selection：

- 状态 `s`：当前迭代处于改进、停滞、轻微退化等状态；也可加入最近若干轮是否改进；
- 动作 `a`：选择扰动算子或邻域，例如 `remove-2-insert`、`remove-3-insert`、`swap`、`block insertion`；
- 奖励 `r`：若产生全局最好解，给较大奖励；若改进当前解，给正奖励；若无改进，给小负奖励；
- 策略：epsilon-greedy，前期多探索，后期多利用。

这样既贴合课件，又不会引入训练深度模型的高成本。

## 3. 备选方案对比

| 方案 | 预期效果 | 实现难度 | 报告表现 | 建议 |
|---|---:|---:|---:|---|
| 纯贪心 / SPT / LPT | 低 | 低 | 弱 | 只作 baseline |
| 约束版 NEH | 中等偏好 | 低 | 中 | 必做 |
| NEH + 插入局部搜索 | 中高 | 中低 | 中 | 必做 |
| IG + VNS | 高 | 中 | 强 | 主方案 |
| GA / SA / TS | 中高 | 中 | 中强 | 可作对比 |
| CP-SAT / MILP | 不确定，可能慢 | 中高 | 强 | 用作验证与下界 |
| Q-learning IG | 高，且贴合课件 | 中高 | 很强 | 作为加分增强 |

推荐最终主线：

```text
数学模型
-> 约束版 NEH 初始解
-> Iterated Greedy 主搜索
-> VNS 局部搜索
-> Q-learning / 自适应算子选择增强
-> 多次随机种子重复实验
-> CP-SAT 或下界验证
```

## 4. 约束处理方案

因为约束是“所有 `A` 必须早于所有 `B`”，可以用两种方式处理：

### 方式 A：可行邻域

所有插入、交换、移动操作只接受满足约束的序列。优点是简单可靠；缺点是会拒绝很多候选。

### 方式 B：repair 修复

每次生成新排列后，将序列按三类稳定重排：

```text
A 中工件，保持相对顺序
-> 其他工件，保持相对顺序
-> B 中工件，保持相对顺序
```

优点是永远可行；缺点是可能改变邻域操作本身的局部含义。

推荐实现：构造阶段和精细局部搜索使用方式 A；强扰动阶段可使用方式 B，帮助跳出局部最优。

## 5. 初步基准

我已做一次轻量试跑：

- 方法：约束版 NEH + 插入局部搜索；
- 得到可行序列：

```text
17-12-2-14-15-3-6-5-4-1-28-23-25-24-11-13-19-10-26-21-9-27-7-22-20-8-18-16
```

- 对应 `Cmax = 562`；
- 朴素下界：各机器总负荷最大值为 `458`，其中 8 台机器总负荷为：

```text
[443, 443, 458, 379, 423, 429, 424, 362]
```

这说明简单启发式已有可行结果，但距离下界仍有空间。后续应重点提升局部搜索和扰动策略。

## 6. 推荐实施计划

### 第一阶段：基础求解器

- 实现数据读取或内置数据；
- 实现 `makespan(sequence)`；
- 实现可行性检查 `is_feasible(sequence)`；
- 实现约束版 NEH；
- 输出序列、每台机器加工开始/结束时间、最终 `Cmax`。

### 第二阶段：强启发式

- 实现 insertion、swap、block insertion 三类邻域；
- 实现 VNS 局部搜索；
- 实现 IG 的 destruction / reconstruction / acceptance；
- 多随机种子运行，记录最优、平均、最差、耗时。

### 第三阶段：高分增强

- 实现 adaptive operator selection 或 Q-learning；
- 比较固定算子 IG 与 Q-learning IG；
- 可选实现 CP-SAT / MILP 验证模型，若本机无 OR-Tools 可用 PuLP、SciPy MILP 或枚举式下界辅助。

### 第四阶段：报告材料

- 给出数学模型；
- 说明编码、初始化、邻域、扰动、接受机制、约束修复；
- 给出实验表格；
- 给出最终序列和 `Cmax`；
- 若使用 Q-learning，给出状态、动作、奖励、参数设置和效果对比。

## 7. 参考资料

- Nawaz, Enscore, Ham. "A heuristic algorithm for the m-machine, n-job flow-shop sequencing problem." Omega, 1983.
- Ruiz and Stutzle. "A simple and effective iterated greedy algorithm for the permutation flowshop scheduling problem." European Journal of Operational Research, 2007. https://ideas.repec.org/a/eee/ejores/v177y2007i3p2033-2049.html
- Fernandez-Viagas, Ruiz, Framinan. "A new vision of approximate methods for the permutation flowshop to minimise makespan: State-of-the-art and computational evaluation." European Journal of Operational Research, 2017. https://riunet.upv.es/bitstreams/c55850cb-af7a-401d-8a93-f73fa0c75aa4/download
- Karimi-Mamaghan et al. "Learning to select operators in meta-heuristics: An integration of Q-learning into the iterated greedy algorithm for the permutation flowshop scheduling problem." European Journal of Operational Research, 2023. https://research.vu.nl/en/publications/learning-to-select-operators-in-meta-heuristics-an-integration-of/
- Google OR-Tools Job Shop Scheduling documentation. https://developers.google.com/optimization/scheduling/job_shop
- Google OR-Tools CP-SAT Solver documentation. https://developers.google.com/optimization/cp/cp_solver
- 本地课件：`docs/PPTs/ch13 机器学习和优化算法结合-2026-part2.pdf`
- 本地课件：`docs/PPTs/ch13 机器学习和优化算法结合-2026-part3.pdf`
