# Problem 2 Deep Learning 实验记录

## 1. 实验目标

本轮实验不再只验证 Deep Learning 代码链路，而是按较接近计划下限的规模训练 `DL-VNS` 算子选择模型，并检查其是否真正改善 VNS。

Deep Learning 在本项目中的角色是：

```text
VNS 当前搜索状态 features -> MLP policy -> shaking action
```

模型不直接生成完整工件排列，而是学习选择 VNS 中的扰动算子。

## 2. 数据规模

使用命令：

```bash
conda activate DeepLearning
python src/generate_dl_dataset.py ^
  --samples-per-instance 20 ^
  --repeat 1 ^
  --random-seeds 10 ^
  --include-full ^
  --output-dir outputs/dl_dataset_large ^
  --local-search-rounds 1
```

生成结果：

```text
train = 2180
valid = 480
test  = 480
total = 3140
```

该规模达到原计划建议区间 `3000-10000` 的下限。数据生成耗时明显长于小样本实验，因为每条样本都需要对 7 个 action 执行 shaking 和 local search 来产生监督标签。

## 3. 标签分布问题

大数据集的标签高度不均衡：

| Split | action 0 | action 1 | action 2 | action 3 | action 4 | action 5 | action 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1896 | 64 | 47 | 50 | 32 | 30 | 61 |
| valid | 418 | 11 | 6 | 10 | 12 | 11 | 12 |
| test | 413 | 19 | 12 | 11 | 6 | 7 | 12 |

其中 action 0 在训练集中约占 `87%`。如果直接使用普通交叉熵，模型容易学成多数类分类器，即几乎总是选择 action 0。该模型虽然 validation/test accuracy 很高，但接入 VNS 后动作选择缺乏多样性。

因此训练脚本改为支持 class-balanced loss，并默认启用：

```bash
python src/train_dl_policy.py --class-weight balanced
```

## 4. 模型结构

当前模型为轻量 MLP：

```text
Input features
-> Linear(input_dim, 64)
-> ReLU
-> Dropout(0.1)
-> Linear(64, 32)
-> ReLU
-> Linear(32, 7)
```

输入为 VNS 状态统计特征，包括：

```text
n_jobs, n_machines, current_cmax, best_cmax,
no_improve_count, last_action, last_reward,
iteration_ratio, strong_shake_available,
machine workload stats,
processing time stats,
sequence position stats,
shaking success / usage counts
```

输出为 7 类 action：

```text
0 remove-2 + greedy insert
1 remove-3 + greedy insert
2 remove-4 + greedy insert
3 swap shaking
4 block shaking
5 mixed shaking
6 strong shaking
```

## 5. 训练结果

使用 class-balanced loss 后，训练命令为：

```bash
conda activate DeepLearning
python src/train_dl_policy.py ^
  --dataset-dir outputs/dl_dataset_large ^
  --model-dir models ^
  --epochs 150 ^
  --batch-size 64 ^
  --lr 0.001 ^
  --class-weight balanced
```

训练结果：

```text
valid accuracy    = 0.5792
valid top-2       = 0.7875
valid mean regret = 1.0500

test accuracy     = 0.5688
test top-2        = 0.8083
test mean regret  = 0.9771
```

与普通交叉熵相比，balanced loss 的 accuracy 更低，但能避免模型退化为单一 action 0 策略。对于优化问题，accuracy 不是唯一目标，更应关注 regret、VNS 解质量、动作分布和多 seed 表现。

## 6. 原 28 工件实例多 seed 结果

使用 10 个 seed，每次 12 秒，对比：

```text
VNS
Q-VNS
DL-VNS
```

结果目录：

```text
outputs/dl_eval_large/
```

汇总结果：

| Algorithm | Best Cmax | Mean Cmax | Worst Cmax | Std Cmax | Mean Time(s) |
|---|---:|---:|---:|---:|---:|
| VNS | 554 | 559.6 | 561 | 1.96 | 13.2313 |
| Q-VNS | 560 | 560.5 | 561 | 0.50 | 13.3668 |
| DL-VNS | 559 | 560.6 | 561 | 0.66 | 12.4351 |

本轮多 seed 实验发现新的 best-known solution：

```text
Cmax = 554
```

以 `BKS = 554` 计算 RPD：

| Algorithm | Mean RPD(%) | Best Cmax | Hit BKS |
|---|---:|---:|---:|
| VNS | 1.0108 | 554 | 1/10 |
| Q-VNS | 1.1733 | 560 | 0/10 |
| DL-VNS | 1.1913 | 559 | 0/10 |

结论：在原 28 工件实例上，扩大数据规模并使用 balanced loss 后，DL-VNS 能稳定达到 `559-561` 区间，且不再只是固定选择 action 0，但整体仍未超过传统 VNS。VNS 在 10 seed 中找到 `Cmax=554`，是当前最强结果。

## 7. 小规模 benchmark 结果

在 6 个固定 small PFSP benchmark 上，使用当前 DL 模型重跑：

```text
n10_m6_seed0: DL-VNS = 481
n10_m6_seed1: DL-VNS = 405
n12_m6_seed0: DL-VNS = 490
n12_m6_seed1: DL-VNS = 475
n14_m6_seed0: DL-VNS = 554
n14_m6_seed1: DL-VNS = 507
```

DL-VNS 在 6 个实例上均达到参考解。其中 `n12_m6_seed1` 上普通 VNS 本次停在 `477`，Q-VNS 与 DL-VNS 达到 `475`，说明学习型/自适应算子选择在部分停滞实例上可能有帮助。

## 8. 客观结论

本轮实验支持以下结论：

- 数据规模扩大到 3140 条后，DL 训练不再是走过场。
- 普通交叉熵会受到标签不均衡影响，容易退化为多数类 action 0。
- class-balanced loss 能提升动作多样性。
- DL-VNS 在 small benchmark 上保持了解质量，并在 `n12_m6_seed1` 上达到参考解。
- 原 28 工件实例上，DL-VNS 未显著优于 VNS；当前最优结果由传统 VNS 找到，为 `Cmax = 554`。

报告中建议将 Deep Learning 写为：

```text
探索性学习增强模块。实验显示其可以稳定接入 VNS 并保持较好解质量，但在当前特征和数据规模下尚未超过传统 VNS。未来可通过更丰富的序列结构特征、attention/GNN 编码、更多实例和更高质量标签继续改进。
```

这比强行宣称 DL 提升更稳，也更符合实验事实。

## 9. 最终消融与多 seed 随机实验

为避免只在少数随机种子上兜圈子，最终增加一轮消融实验，将模块贡献和随机性检验合并：

```bash
conda activate DeepLearning
python src/final_ablation_experiment.py ^
  --seed-count 50 ^
  --time-limit 8 ^
  --output-dir outputs/final_ablation
```

本轮设置为：

```text
seed = 0..49
VNS / Q-VNS / DL-VNS 每个算法 50 次
每次 time_limit = 8s
```

消融组如下：

| Group | 含义 |
|---|---|
| Original | 原始工件顺序 |
| SPT / LPT | 简单加工时间规则 |
| Random / Random best | 随机可行解基线 |
| Constrained NEH | 只使用带约束 NEH 构造初始解 |
| NEH + Local Search | 在 NEH 上加入局部搜索 |
| VNS | 加入 shaking 和多邻域搜索 |
| Q-VNS | 用 Q-learning 替换 VNS 中的算子选择 |
| DL-VNS | 用 MLP policy 替换 VNS 中的算子选择 |

最终 8 秒预算下的汇总结果为：

| Algorithm | Runs | Best | Mean | Worst | Std | Hit `<=560` |
|---|---:|---:|---:|---:|---:|---:|
| VNS | 50 | 559 | 560.46 | 561 | 0.54 | 26/50 |
| Q-VNS | 50 | 557 | 560.52 | 561 | 0.73 | 20/50 |
| DL-VNS | 50 | 559 | 560.38 | 561 | 0.60 | 28/50 |

本轮 8 秒实验的 best observed solution 为：

```text
Cmax = 557
```

它由 `Q-VNS` 在一个 seed 上找到。以 `BKS = 557` 计算，三种高级算法的 mean RPD 分别为：

| Algorithm | Mean RPD to 557 |
|---|---:|
| DL-VNS | 0.6068% |
| VNS | 0.6212% |
| Q-VNS | 0.6320% |

需要注意，本轮每次只给 8 秒，因此没有复现 12 秒实验中 VNS 找到的 `Cmax = 554`。这说明两个事实：

- 短时间预算下，DL-VNS 的平均表现略好，命中 `Cmax <= 560` 的次数也最多；
- 较长时间预算下，传统 VNS 仍可能通过更强随机探索找到更深的好解。

因此最终结论应区分“短时稳定性”和“长时最优潜力”：

```text
在 50 seed、8 秒预算下，DL-VNS 的平均 Cmax 略优于 VNS/Q-VNS，说明学习型算子选择对短时稳定性有一定帮助；但在 12 秒预算的补充实验中，传统 VNS 找到当前最优 Cmax = 554，说明当前 DL 策略尚未在最优潜力上超过随机自适应 VNS。
```

这个结论比只报告单次最优更稳健，也能回应“是否被少数 seed 限制”的问题。

## 10. Time-to-target 补充实验

固定时间终点分布仍然不能完全反映搜索效率，因此补充 time-to-target 实验，记录算法首次达到某个目标 Cmax 的时间。

实验命令：

```bash
conda activate DeepLearning
python src/time_to_target_experiment.py ^
  --seed-count 30 ^
  --time-limit 12 ^
  --targets 560 559 557 ^
  --output-dir outputs/time_to_target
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

该实验说明：

- 若目标设为 `Cmax <= 560`，DL-VNS 命中率最高，说明其短时稳定性较好；
- Q-VNS 达到 `560` 的平均命中时间最短，但命中率低于 DL-VNS；
- 若目标收紧到 `559` 或 `557`，三种算法命中率都很低，结果主要受随机搜索路径影响；
- VNS 仍然具有更强的深挖潜力，因为它在 30 seed 中找到了 `Cmax = 554`。

因此，最终评价不能只看固定时间末尾的平均 Cmax，也应同时报告 time-to-target。对本项目而言，较合理的结论是：

```text
DL-VNS 对达到 Cmax <= 560 的短时稳定性有帮助；Q-VNS 在部分 seed 上达到目标更快；传统 VNS 的随机探索能力更强，仍然产生当前 best-known solution Cmax = 554。
```
