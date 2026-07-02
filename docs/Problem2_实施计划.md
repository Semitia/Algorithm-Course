# 问题 2 完整实施计划

## 0. 当前上下文与目标

本项目选择课程大作业 **Problem 2: job scheduling problem**。问题可识别为带额外前后约束的 **Permutation Flow Shop Scheduling Problem, PFSP**。

题目要求：

- 共有 28 个工件、8 台机器；
- 每个工件必须依次经过机器 `1 -> 2 -> ... -> 8`；
- 每台机器同一时刻只能加工一个工件；
- 工件在各台机器上的加工顺序完全相同，即只需决定一个全局工件排列；
- 目标是最小化最后一台机器上最后一个工件的完工时间，即 `Cmax`；
- 特殊约束：集合 `A = {1,2,3,4,5}` 中任意工件都不能排在集合 `B = {11,22,23,24,25,28}` 中任意工件之后。等价地，最终序列中所有 `A` 工件必须全部早于所有 `B` 工件。

用户已确认的执行偏好：

- 使用 Python；
- 当前阶段先给出 Markdown 文档；
- 后续可以继续生成完整中文报告；
- 结果质量和算法设计复杂度兼顾；
- 环境已有 `conda activate DeepLearning`，必要依赖可自行安装；
- Q-learning / DeepLearning 作为增强方向，其中 DeepLearning 先预留接口，后续再实现；
- 报告中文为主；
- 希望代码一键运行并复现实验；
- 暂不追求严格证明最优。

项目最终目标：

1. 给出一个尽可能小的 `Cmax`；
2. 给出满足全部约束的工件加工序列；
3. 提供完整源代码；
4. 输出实验结果、图表和报告素材；
5. 在报告中体现较强算法设计：构造启发式、局部搜索、元启发式、机器学习增强接口。

## 1. 总体技术路线

推荐采用以下路线：

```text
问题建模
-> 基础评估器
-> 多个 baseline
-> 约束版 NEH 初始解
-> NEH + 局部搜索
-> IG + VNS 主搜索
-> Q-learning 算子选择增强
-> DeepLearning 策略接口预留
-> 多随机种子实验
-> 图表与报告生成
```

这条路线的优势：

- NEH 是 PFSP makespan 问题中经典且强力的构造启发式；
- Iterated Greedy, IG 是 PFSP 领域常用强算法；
- VNS 可以系统利用多个邻域提升局部搜索能力；
- Q-learning 用于选择扰动算子，正好对应课件中“机器学习结合元启发式算法”的内容；
- DeepLearning 接口可体现扩展性，但不影响当前可交付结果。

最终报告中可将主算法命名为：

```text
Hybrid Iterated Greedy and Variable Neighborhood Search Algorithm with Adaptive Operator Selection
```

中文可写为：

```text
带自适应算子选择的混合迭代贪婪-变邻域搜索算法
```

若 Q-learning 增强完成，可进一步命名为：

```text
QIG-VNS: Q-learning enhanced Iterated Greedy with Variable Neighborhood Search
```

## 2. 数学模型计划

报告中需要给出数学模型，体现问题理解。模型不一定用于精确求解，但用于说明约束与目标。

### 2.1 符号定义

- `J = {1,2,...,28}`：工件集合；
- `M = {1,2,...,8}`：机器集合；
- `p[j][k]`：工件 `j` 在机器 `k` 上的加工时间；
- `pi = (pi_1, pi_2, ..., pi_28)`：一个工件排列；
- `C[i][k]`：排列中第 `i` 个工件在机器 `k` 上的完工时间；
- `A = {1,2,3,4,5}`；
- `B = {11,22,23,24,25,28}`。

### 2.2 完工时间递推

给定排列 `pi`，完工时间由下式递推：

```text
C[i][k] = max(C[i-1][k], C[i][k-1]) + p[pi_i][k]
```

边界条件：

```text
C[0][k] = 0
C[i][0] = 0
```

目标函数：

```text
minimize C[28][8]
```

### 2.3 特殊约束

对任意 `a in A` 和 `b in B`，必须满足：

```text
position(a) < position(b)
```

等价形式：

```text
max(position(a), a in A) < min(position(b), b in B)
```

代码中将使用后一种形式进行快速检查。

## 3. 代码结构计划

计划创建以下目录：

```text
src/
  __init__.py
  data.py
  constraints.py
  evaluator.py
  heuristics.py
  neighborhoods.py
  ig_vns.py
  qlearning.py
  dl_policy.py
  experiments.py
  visualize.py
  main.py

outputs/
  best_solution.json
  experiment_results.csv
  convergence.csv
  gantt.png
  convergence.png
  comparison.png

docs/
  Problem2_方案调研.md
  Problem2_实施计划.md
  Problem2_报告草稿.md
```

### 3.1 `data.py`

职责：

- 保存 28 x 8 加工时间矩阵；
- 保存工件编号、机器编号；
- 保存特殊约束集合 `A` 和 `B`；
- 提供数据读取接口，后续若改为 CSV 或 Excel 也不影响其他模块。

计划函数：

```python
get_processing_times()
get_jobs()
get_machines()
get_precedence_sets()
```

验收标准：

- 能返回正确的加工时间矩阵；
- 工件编号保持题目中的 `1..28`，内部可用 `0..27` 下标，但输出必须使用题目编号。

### 3.2 `constraints.py`

职责：

- 检查序列是否为合法排列；
- 检查特殊前后约束；
- 提供修复函数。

计划函数：

```python
is_permutation(sequence)
is_precedence_feasible(sequence)
is_feasible(sequence)
repair_sequence(sequence)
```

`repair_sequence` 的策略：

```text
保持原序列中 A 工件相对顺序
-> 保持其他工件相对顺序
-> 保持 B 工件相对顺序
```

注意：精细局部搜索阶段优先使用可行性过滤，强扰动阶段可使用 repair。

### 3.3 `evaluator.py`

职责：

- 计算 `Cmax`；
- 计算完工时间表；
- 计算开始时间表；
- 验证最终方案可行且目标值一致。

计划函数：

```python
completion_table(sequence)
start_end_table(sequence)
makespan(sequence)
machine_workloads()
simple_lower_bound()
validate_solution(sequence)
```

输出数据结构：

```text
completion[job_position][machine]
start[job_position][machine]
end[job_position][machine]
```

验收标准：

- 对任意可行序列能稳定计算 `Cmax`；
- 能导出甘特图所需的开始和结束时间；
- 简单下界至少包括最大机器总负荷。当前已知机器总负荷为：

```text
[443, 443, 458, 379, 423, 429, 424, 362]
```

简单下界为：

```text
LB = 458
```

### 3.4 `heuristics.py`

职责：

- 实现 baseline；
- 实现约束版 NEH；
- 实现 NEH 后的基本局部搜索。

计划算法：

```text
original_order
SPT
LPT
random_feasible
constrained_NEH
NEH_plus_insertion_local_search
```

约束版 NEH 流程：

```text
1. 计算每个工件总加工时间
2. 按总加工时间降序排列
3. 从空序列开始逐个插入工件
4. 枚举全部插入位置
5. 只保留满足特殊约束的部分序列
6. 选择当前 Cmax 最小的插入位置
```

对部分序列的特殊约束检查：

- 如果 `A` 和 `B` 中某些工件尚未插入，只检查已经出现的工件；
- 已出现的 `A` 不能位于已出现的 `B` 之后。

验收标准：

- baseline 均可输出可行序列和 `Cmax`；
- 约束版 NEH 的结果应不差于简单 SPT/LPT；
- 重新验证前期轻量结果，确认正式实现可达到或优于 `Cmax = 562`。

### 3.5 `neighborhoods.py`

职责：

- 实现各种邻域操作；
- 为 VNS 和 IG 提供候选解生成。

计划邻域：

```text
insertion_move(sequence, i, j)
swap_move(sequence, i, j)
block_insertion_move(sequence, start, length, insert_pos)
reverse_segment_move(sequence, i, j)
random_destroy(sequence, d)
greedy_reconstruct(partial_sequence, removed_jobs)
```

局部搜索版本：

```text
best_improvement_insertion
first_improvement_insertion
best_improvement_swap
first_improvement_swap
block_insertion_search
```

策略：

- 小规模问题可优先使用 best improvement；
- 若速度较慢，切换为 first improvement；
- 所有候选解都必须经过 `is_feasible` 检查。

验收标准：

- 任一邻域操作不会丢失工件或重复工件；
- 所有输出序列均满足特殊约束；
- 局部搜索能在 NEH 基础上继续降低或保持 `Cmax`。

### 3.6 `ig_vns.py`

职责：

- 实现主算法 IG-VNS；
- 支持固定扰动策略和外部 operator selector；
- 输出收敛曲线。

计划类：

```python
class IGVNSConfig:
    max_iterations: int
    time_limit: float
    destroy_size: int
    temperature: float
    local_search_rounds: int
    seed: int
    use_repair: bool

class IGVNSResult:
    best_sequence: list[int]
    best_cmax: int
    best_history: list[int]
    current_history: list[int]
    elapsed_time: float
```

主流程：

```text
1. 初始化随机种子
2. 用 constrained_NEH 生成初始解
3. 用 VNS 改进初始解
4. 设置 current 和 best
5. 在迭代数或时间限制内重复：
   a. 选择扰动算子
   b. destruction
   c. greedy reconstruction
   d. VNS local search
   e. 根据接受准则决定是否更新 current
   f. 若更优则更新 best
   g. 记录 best_history 和 current_history
```

接受准则：

```text
若 new_cmax <= current_cmax，接受；
否则以 exp(-(new_cmax - current_cmax) / T) 的概率接受。
```

温度设置：

- 初始可使用 `T = 5` 或 `T = 10`；
- 后续可根据实验微调；
- 也可以使用随迭代衰减的温度。

默认运行建议：

```text
max_iterations = 5000
time_limit = 20 seconds
destroy_size = 3
local_search_rounds = 1
seed = 0
```

验收标准：

- 单次运行可在 10 到 30 秒内完成；
- 结果明显优于 NEH + local search；
- 记录完整收敛数据。

### 3.7 `qlearning.py`

职责：

- 实现轻量 Q-learning 算子选择；
- 与 IG-VNS 解耦；
- 作为高分增强模块。

计划接口：

```python
class OperatorSelector:
    def select(self, state): ...
    def update(self, state, action, reward, next_state): ...

class QLearningOperatorSelector(OperatorSelector):
    ...
```

状态设计第一版：

```text
0: 刚产生全局最优
1: 改进当前解但非全局最优
2: 接受了劣解
3: 连续若干轮无改进
```

动作设计第一版：

```text
0: remove-2 + greedy insert
1: remove-3 + greedy insert
2: remove-4 + greedy insert
3: swap perturbation
4: block perturbation
5: mixed perturbation
```

奖励设计：

```text
产生全局最优: +10
改进当前解: +3
持平: 0
劣化但被接受: -1
劣化且拒绝: -3
```

Q 更新：

```text
Q[s,a] = Q[s,a] + alpha * (r + gamma * max(Q[s_next,*]) - Q[s,a])
```

推荐参数：

```text
alpha = 0.2
gamma = 0.8
epsilon_start = 0.3
epsilon_end = 0.05
epsilon_decay = linear or exponential
```

验收标准：

- Q-learning 版本能正常运行；
- 输出 Q 表和动作选择统计；
- 与固定策略 IG-VNS 做对比。

### 3.8 `dl_policy.py`

职责：

- 预留 DeepLearning 策略接口；
- 当前先实现 stub，不影响主程序；
- 后续若时间允许，用 PyTorch 实现小型 MLP。

第一版接口：

```python
class DeepPolicy:
    def fit(self, samples): ...
    def predict_operator(self, state_features): ...
    def predict_priority(self, job_features): ...
```

当前实现：

```text
DeepPolicyStub：返回默认动作或调用 Q-learning 结果
```

后续可扩展方向：

1. 学习算子选择；
2. 学习工件优先级；
3. 学习破坏阶段应移除哪些工件；
4. 学习重构阶段的插入顺序。

可能的训练样本来源：

```text
IG-VNS 搜索日志
多随机种子运行产生的优解
随机扰动算例的搜索结果
```

可能的输入特征：

```text
current_cmax
best_cmax
gap_to_best
no_improve_count
last_action
machine_workloads
job_total_times
critical_machine_index
```

可能的输出：

```text
operator_id
destroy_size
job_priority_score
```

报告表述建议：

```text
本项目在主算法中保留了深度学习策略接口。考虑到单一算例训练数据有限，当前实现采用样本效率更高的 Q-learning 进行在线算子选择；深度学习接口可在后续多算例训练场景中替换 Q-learning 模块。
```

### 3.9 `experiments.py`

职责：

- 批量运行所有算法；
- 多随机种子重复实验；
- 保存 CSV 结果。

实验算法列表：

```text
Original
SPT
LPT
Random
Constrained NEH
NEH + Local Search
IG-VNS
QIG-VNS
```

输出表格字段：

```text
algorithm
seed
cmax
sequence
elapsed_time
feasible
```

汇总字段：

```text
algorithm
best_cmax
mean_cmax
worst_cmax
std_cmax
mean_time
best_sequence
```

默认实验设置：

```text
random_runs = 30
ig_vns_runs = 20
qig_vns_runs = 20
time_limit_per_run = 20 seconds
```

如果时间紧，可降级为：

```text
random_runs = 10
ig_vns_runs = 5
qig_vns_runs = 5
time_limit_per_run = 10 seconds
```

验收标准：

- 一条命令可完成全部实验；
- CSV 可直接用于报告表格；
- 最终结果可复现。

### 3.10 `visualize.py`

职责：

- 生成甘特图；
- 生成收敛曲线；
- 生成算法对比图。

计划图表：

```text
gantt.png
convergence.png
comparison.png
```

甘特图内容：

- 横轴为时间；
- 纵轴为机器 `M1..M8`；
- 每个色块表示一个工件在某台机器上的加工区间；
- 色块内标注 `J1..J28`；
- 标题中写明最终 `Cmax`。

收敛曲线内容：

- 横轴为迭代次数；
- 纵轴为当前全局最优 `Cmax`；
- 对比 IG-VNS 和 QIG-VNS。

算法对比图：

- 横轴为算法；
- 纵轴为最优 `Cmax`；
- 标注具体数值。

验收标准：

- 图表可直接放入 Markdown 报告；
- 中文字体若显示异常，则使用英文图标题和中文正文说明。

### 3.11 `main.py`

职责：

- 一键运行最终流程；
- 支持命令行参数；
- 生成所有关键输出。

计划命令：

```bash
python src/main.py --mode final
python src/main.py --mode experiment
python src/main.py --mode baseline
python src/main.py --mode qlearning
```

默认 `final` 模式：

```text
1. 运行 constrained NEH
2. 运行 IG-VNS
3. 运行 QIG-VNS
4. 选择最优结果
5. 保存 best_solution.json
6. 保存 convergence.csv
7. 生成图表
```

验收标准：

- 用户只需运行一条命令即可复现最终结果；
- 输出文件路径固定；
- 控制台打印最终序列和 `Cmax`。

## 4. 依赖与环境计划

当前环境：

```bash
conda activate DeepLearning
```

优先使用依赖：

```text
numpy
pandas
matplotlib
```

可选依赖：

```text
torch          # 后续 DeepLearning 接口
ortools        # 可选 CP-SAT 验证
python-docx    # 后续 Word 报告
```

依赖策略：

- 核心算法尽量只依赖 Python 标准库和 `numpy`；
- 图表使用 `matplotlib`；
- 实验表格使用 `pandas`，若未安装也可用标准库 `csv`；
- DeepLearning 暂不强依赖 `torch`，避免影响主线；
- OR-Tools 暂不作为主线，若后续有时间再安装验证。

建议生成：

```text
requirements.txt
```

内容初版：

```text
numpy
pandas
matplotlib
```

## 5. 算法细节计划

### 5.1 解编码

解直接编码为工件编号排列：

```text
[17, 12, 2, ..., 16]
```

优点：

- 简单；
- 与题目输出一致；
- 所有机器使用同一排列，天然满足 permutation flow shop 要求；
- 邻域操作容易实现。

### 5.2 目标值计算

每次评价序列时调用 `makespan(sequence)`。复杂度为：

```text
O(n * m) = O(28 * 8)
```

非常快，因此可以支持大量邻域搜索。

### 5.3 特殊约束处理

基础检查：

```python
max(pos[a] for a in A) < min(pos[b] for b in B)
```

构造阶段：

- 只枚举可行插入；
- 对部分序列使用 partial feasibility check。

局部搜索阶段：

- 生成候选解；
- 检查是否可行；
- 不可行则跳过。

扰动阶段：

- 优先生成可行解；
- 如果扰动导致不可行，调用 `repair_sequence` 修复；
- 修复后再次检查排列合法性。

### 5.4 Baseline 设计

`Original`：

```text
1-2-3-...-28
```

该序列天然满足特殊约束，可作为最弱基准。

`SPT`：

```text
按每个工件总加工时间升序排列，再 repair
```

`LPT`：

```text
按每个工件总加工时间降序排列，再 repair
```

`Random`：

```text
随机生成排列，repair 后检查可行性
```

`Constrained NEH`：

```text
主构造基准
```

`NEH + LS`：

```text
NEH 后使用 insertion local search
```

### 5.5 IG-VNS 设计

IG 的 destruction：

```text
从当前序列中移除 d 个工件
```

移除策略：

```text
random remove
critical remove
block remove
mixed remove
```

第一版先实现 random remove 和 block remove。

IG 的 reconstruction：

```text
将被移除工件逐个插回当前部分序列
每个工件选择使 Cmax 最小的可行位置
```

VNS 的邻域顺序：

```text
N1 insertion
N2 swap
N3 block insertion
```

VNS 策略：

```text
若某邻域找到改进，则回到 N1；
若无改进，则切换到下一个邻域；
所有邻域都无改进时停止。
```

### 5.6 Q-learning 设计

Q-learning 不直接预测完整序列，而是选择搜索算子。原因：

- 当前只有一个算例，直接训练深度模型数据不足；
- 算子选择样本效率高；
- 与课件和 PFSP Q-learning 文献更贴合；
- 代码实现可靠，报告容易解释。

在 IG-VNS 中，原本固定的 destruction 操作改为：

```text
state -> Q-learning selector -> action/operator -> perturbation
```

搜索结束后输出：

```text
Q table
operator usage count
operator improvement count
```

这些内容可用于报告分析。

## 6. 实验计划

### 6.1 实验目标

实验需要回答：

1. 简单规则算法效果如何？
2. 约束版 NEH 是否明显更好？
3. 局部搜索是否能继续改进 NEH？
4. IG-VNS 是否优于 NEH + LS？
5. Q-learning 增强是否能进一步改进或提高稳定性？

### 6.2 实验配置

推荐正式配置：

```text
Random: 30 runs
IG-VNS: 20 runs
QIG-VNS: 20 runs
time_limit_per_run: 20 seconds
seeds: 0..29 or 0..19
```

若时间不足，使用快速配置：

```text
Random: 10 runs
IG-VNS: 5 runs
QIG-VNS: 5 runs
time_limit_per_run: 10 seconds
```

### 6.3 输出结果

每次运行保存：

```text
algorithm
seed
cmax
sequence
elapsed_time
feasible
```

汇总表：

```text
algorithm
best
mean
worst
std
mean_time
```

最终方案：

```text
best_sequence
best_cmax
lower_bound
gap_to_lower_bound
```

gap 计算：

```text
gap = (best_cmax - lower_bound) / lower_bound * 100%
```

### 6.4 结果判断

最低可接受结果：

- 有完整可行序列；
- `Cmax <= 562`；
- 有 baseline 对比；
- 有报告解释。

较好结果：

- IG-VNS 明显优于 `562`；
- 有收敛曲线；
- 有甘特图；
- 有多次运行统计。

理想结果：

- QIG-VNS 优于或稳定不差于 IG-VNS；
- 最终 `Cmax` 与下界差距更小；
- 报告能清楚解释机器学习增强的作用。

## 7. 报告计划

Markdown 报告文件：

```text
docs/Problem2_报告草稿.md
```

报告结构：

```text
1. 题目选择与问题描述
2. 问题分析与数学模型
3. 解的编码方式
4. 目标函数计算
5. 特殊约束处理
6. 初始解构造：约束版 NEH
7. 局部搜索与邻域结构
8. 主算法：IG-VNS
9. 机器学习增强：Q-learning 算子选择
10. DeepLearning 扩展接口说明
11. 实验设计
12. 实验结果与对比分析
13. 最终排产序列与甘特图
14. 总结
15. 参考文献
```

### 7.1 数学模型部分

需要写清：

- 决策变量是工件排列；
- 如何计算完工时间；
- 目标函数；
- 机器约束；
- 工件工序约束；
- 特殊前后约束。

### 7.2 算法设计部分

需要写清：

- 为什么选择 NEH；
- 为什么使用 IG；
- VNS 中有哪些邻域；
- 如何保证每次生成的序列满足特殊约束；
- 接受准则如何帮助跳出局部最优；
- Q-learning 如何选择算子。

### 7.3 实验分析部分

需要包含：

- baseline 对比表；
- 多次运行统计表；
- 收敛曲线；
- 甘特图；
- 最终结果序列；
- `Cmax`；
- 与简单下界的 gap。

### 7.4 参考文献

至少包括：

- Nawaz, Enscore, Ham. NEH heuristic, Omega, 1983.
- Ruiz and Stutzle. Iterated Greedy for PFSP, EJOR, 2007.
- Fernandez-Viagas, Ruiz, Framinan. PFSP approximate methods review, EJOR, 2017.
- Karimi-Mamaghan et al. Q-learning operator selection for PFSP, EJOR, 2023.
- 课程课件：机器学习和优化算法结合 part2、part3。

## 8. 时间安排与优先级

当前日期为 2026-07-02，提交日期为 2026-07-03，因此需要按风险优先级推进。

### P0：必须完成

```text
基础数据与评估器
可行性检查
约束版 NEH
NEH + local search
最终可行序列和 Cmax
Markdown 报告草稿
```

### P1：强烈建议完成

```text
IG-VNS 主算法
实验 CSV
收敛曲线
甘特图
算法对比表
```

### P2：加分项

```text
Q-learning 算子选择
QIG-VNS 对比实验
Q 表与动作统计
```

### P3：扩展项

```text
DeepLearning 策略接口
Word 报告生成
OR-Tools/CP-SAT 验证
更强下界
```

建议执行顺序：

```text
1. 写代码骨架和基础函数
2. 跑通 baseline
3. 跑通 NEH + LS
4. 跑通 IG-VNS
5. 生成图表
6. 写报告草稿
7. 加 Q-learning
8. 补 DeepLearning 接口说明
```

## 9. 一键复现计划

最终希望支持：

```bash
conda activate DeepLearning
python src/main.py --mode final
```

输出：

```text
outputs/best_solution.json
outputs/experiment_results.csv
outputs/convergence.csv
outputs/gantt.png
outputs/convergence.png
outputs/comparison.png
```

也支持：

```bash
python src/main.py --mode baseline
python src/main.py --mode experiment
python src/main.py --mode qlearning
```

## 10. 验收清单

代码层面：

- [ ] 能正确读取或内置题目数据；
- [ ] 能计算任意序列的 `Cmax`；
- [ ] 能检查特殊约束；
- [ ] 能生成可行序列；
- [ ] NEH 可运行；
- [ ] local search 可运行；
- [ ] IG-VNS 可运行；
- [ ] Q-learning 增强可运行或至少接口完整；
- [ ] DeepLearning 接口文件存在；
- [ ] 一键运行可生成输出文件。

实验层面：

- [ ] 有 baseline 结果；
- [ ] 有主算法结果；
- [ ] 有多随机种子统计；
- [ ] 有最终最优序列；
- [ ] 有最终 `Cmax`；
- [ ] 有下界和 gap；
- [ ] 有收敛曲线；
- [ ] 有甘特图。

报告层面：

- [ ] 说明选择问题 2；
- [ ] 说明数学模型；
- [ ] 说明解编码；
- [ ] 说明约束处理；
- [ ] 说明 NEH；
- [ ] 说明 IG-VNS；
- [ ] 说明 Q-learning 或增强接口；
- [ ] 给出实验表；
- [ ] 给出最终序列；
- [ ] 给出 `Cmax`；
- [ ] 给出参考文献。

## 11. 风险与应对

### 风险 1：Q-learning 时间不够

应对：

- 先完成 IG-VNS；
- Q-learning 作为接口和部分实验；
- 报告中说明当前采用自适应算子选择框架，保留学习策略接口。

### 风险 2：图表中文字体异常

应对：

- 图中使用英文标签；
- 报告正文用中文解释；
- 确保图表本身可读。

### 风险 3：依赖安装失败

应对：

- 核心算法只依赖标准库；
- CSV 使用标准库 `csv`；
- 图表若失败，仍保留表格和文本结果；
- `requirements.txt` 中只放必要依赖。

### 风险 4：最终结果提升有限

应对：

- 使用多随机种子；
- 增加运行时间；
- 调整 destruction size；
- 增加 block insertion；
- 保存每次运行最优，择优汇报。

### 风险 5：报告时间不足

应对：

- 先写 Markdown；
- 代码输出表格和图后自动填入结果；
- Word 转换放到最后。

## 12. 下一步具体行动

下一步直接进入实现，建议按以下顺序：

1. 创建 `src/` 和 `outputs/`；
2. 实现 `data.py`、`constraints.py`、`evaluator.py`；
3. 实现 `heuristics.py` 中的 baseline 和 constrained NEH；
4. 跑第一次正式 baseline；
5. 实现 `neighborhoods.py` 和 NEH + local search；
6. 实现 `ig_vns.py`；
7. 生成第一版最终结果；
8. 再实现 Q-learning 和图表；
9. 写 `docs/Problem2_报告草稿.md`。

第一轮目标：

```bash
python src/main.py --mode baseline
```

应能输出：

```text
Original Cmax
SPT Cmax
LPT Cmax
Random best Cmax
Constrained NEH Cmax
NEH + LS Cmax
```

第二轮目标：

```bash
python src/main.py --mode final
```

应能输出：

```text
Best sequence
Best Cmax
Feasibility check passed
Output files saved
```
