# 张量列车压缩与收缩

对稠密小张量逐轴分解并裁剪连接秩，交付误差账本、可复算重构和无需展开的内积、切片与边际。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q bondloom examples
python3 -m examples.workflows all
```

`Dense` 接收行主序小张量，`compress` 返回张量列车和逐轴裁剪信息。`round_train`、`condition`、`marginal`、`axis_gram` 等可在链表示上继续操作。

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

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
