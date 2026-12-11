# 张量列车压缩与收缩

对高阶数组进行张量列车压缩和收缩；在低秩表示上构造、复合和应用矩阵乘积算子并求解秩约束最小二乘。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q bondloom examples
python3 -m examples.workflows all
```

`Dense` 接收行主序小张量，`compress` 返回张量列车和逐轴裁剪信息。`round_train`、`condition`、`marginal`、`axis_gram` 等可在链表示上继续操作。 `Operator` 为每个物理位置保留独立的输入和输出轴。`apply_operator`、`compose_operators`、`adjoint` 与 `round_operator` 提供逐核代数，`solve_least_squares` 直接求秩约束最小二乘。

运行单个场景时将 `all` 替换为下面的名称。

| 场景 | 可核对结果 |
| --- | --- |
| `decomposition` | 矩形张量恢复并检查左正交 |
| `hard-rank` | 秩上限下报告真实解和损失 |
| `coordinate-probes` | 共享前缀计算顺序与逐点结果一致 |
| `conditioned` | 部分固定输出降维链，全固定输出标量 |
| `weighted-marginal` | 有符号权重按对应物理轴收缩 |
| `gram-matrix` | 局部 Gram 逐项对照稠密点积 |
| `arithmetic` | 精确链运算和稠密表达式一致 |
| `rounded` | 扩大连接秩后正交压缩并复查绝对误差 |
| `reorder-and-read` | 位置重排后分块读保持原坐标 |
| `zero-chain` | 零张量保留合法边界秩 |
| `output-limit` | 先以输出形状检查读块预算 |
| `matrix-pairing` | 矩形矩阵按物理轴配对导入和导出，保持行列坐标身份 |
| `operator-composition` | 逐核复合及应用矩阵乘积算子，核对连接秩与收缩结果 |
| `adjoint-identity` | 矩形伴随满足内积恒等式，逐核切换输入和输出 |
| `compressed-inverse` | 秩约束下求最小二乘，并逐步以原算子验证残差下降 |
| `sparse-observations` | 分片加权观测的秩限拟合：全批损失、身份预测、导数、分片次序一致性与时限 |

## 稀疏分片观测拟合（`bondloom.observations` / `bondloom.fitting` / `bondloom.federated`）

当完整目标张量无法构造、各端只持有部分输出坐标的观测，且同一坐标可能存在多笔权重或读数不同的记录时，使用本扩展。固定矩阵乘积算子 `A`（`bondloom.Operator`），拟合其**输入张量** `X` 的张量列车；秩上限 `rank_cap` 约束最终返回的拟合列车（所有内部连接秩 ≤ `rank_cap`）。

目标为全部原始记录的加权平方残差之和：

```
L(X) = Σ_r weight_r * ((A X)[coordinate_r] - reading_r)^2
```

所有求和按观测身份的规范化全序（`(类型名, repr(id))`）以 `math.fsum` 归约，因此同一批观测无论怎样分片、各端回包次序如何，未触发时限时都得到逐次可对齐的接受损失、按原身份的预测、指定坐标导数与停止原因（数值差不超过 `max(1e-9, 1e-9·|参考值|)`；同代码路径下通常逐位相同）。

### 集中式入口

```python
from bondloom import Observation, fit_observations

records = [
    Observation(id="r0", coordinate=(0, 0), value=6.5, weight=1.0),
    Observation(id="r1", coordinate=(1, 2), value=-8.0, weight=2.0),
    # 同一坐标可以有多笔记录（不同 id、权重、读数）
]
result = fit_observations(
    operator, records,
    initial=None,            # 或同形状的 Train / Dense；None 为零列车
    rank_cap=2,              # 连接秩上限（最终拟合张量）
    max_iterations=200,      # 接受更新上限（初始确认为 step 0）
    time_limit=5.0,          # 从提交到返回的秒级时限；None 不限
    loss_threshold=1e-8,     # 全批损失达到即提前成功（0 表示不按阈值停止）
    gradient_tolerance=1e-11,
    max_trials=8,
)

result.stop        # 'loss_threshold' | 'gradient_tolerance' | 'iteration_limit'
                   # | 'time_limit' | 'no_descent_after_rounding' | 'null_direction'
                   # | 'initial_unconfirmed'
result.trusted     # 是否存在已核对的全批损失（初始确认失败时为 False）
result.loss        # 最近一次可信全批损失；未确认时为 None
result.steps       # 每次接受更新的 FitStep：loss / previous_loss / decrease /
                   # ranks / step_size / rejected_trials
result.train       # 最近一次可信、秩合法的结果列车
result.predictions_by_id()          # {原观测身份: 预测}
result.prediction("r0")            # 按原观测身份读取最后可信结果的预测
result.derivative((1, 2, 0))        # dL/dX[输入坐标]，保持其他输入元素不变
result.derivatives([...])
result.verify()                     # 用全部原始记录独立重算证据与全批损失
result.gradient_train()             # 环境梯度列车 ∇L（不展开稠密张量）
```

每个候选试步都先投影到秩上限，再用**原始算子和全部原始记录**重算全批损失；只有严格下降才接受，否则减半步长重试。`FitStep.decrease` 与 `result.evidences`（逐记录的 prediction/residual/term）使每次下降均可核对。达到迭代或时间上限时，返回最近一次已有可信全批损失的秩合法结果；若连初始点的全批损失都未确认，返回 `stop='initial_unconfirmed'`、`trusted=False`、`loss=None` 并给出秩合法的初始列车。

导数约定与上述损失一致：`dL/dX[j] = 2 Σ_r w_r (p_r - y_r) · A[coordinate_r, j]`，通过算子输出切片列车与边界收缩计算，不需要展开完整输入、目标或输出（已在 `4^9 = 262144` 个输出项的链上验证）。

### 各端与汇总方协议

```python
from bondloom import ObservationParty, FederatedAggregator

parties = [ObservationParty("end-a", operator, shard_a),
           ObservationParty("end-b", operator, shard_b)]
aggregator = FederatedAggregator(operator, parties)
out = aggregator.run(rank_cap=2, max_iterations=200, time_limit=10.0,
                     reply_order=[1, 0])     # 回包/调用次序；合并仍按身份规范化
party_a.predictions(out)                     # 各端只读取本端观测身份的预测
aggregator.query_derivative(out, (0, 1))     # 汇总各端导数贡献

# 或一次性按分片拟合：
from bondloom import run_federated_fit
out = run_federated_fit(operator, [shard_a, shard_b],
                        party_ids=["end-a", "end-b"], rank_cap=2)
```

汇总方在迭代中只消费各端的三类贡献：`VerificationContribution`（逐记录核验证据与损失项）、`FitContribution`（按记录身份的方向片）、`DerivativeContribution`（指定输入元素的导数份额）。等价名称：`Party`、`Aggregator`、`FederatedFit`、`Endpoint/Client/Node`；别名模块 `bondloom.sparse_least_squares` 与 `bondloom.distributed` 重新导出同一实现。记录也接受 `Observation`、字典（`id/coordinate/value/weight` 或 `identity/point/reading/w` 等键）及 `(id, coordinate, value[, weight])` 元组。

自测：`python3 -m unittest tests.test_sparse_fit -v`；公开场景：`python3 -m examples.workflows sparse-observations`。

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
