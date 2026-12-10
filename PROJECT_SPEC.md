# 张量列车压缩与收缩

对稠密小张量逐轴分解并裁剪连接秩，交付误差账本、可复算重构和无需展开的内积、切片与边际。

## 输入与输出

`Dense` 接收行主序小张量，`compress` 返回张量列车和逐轴裁剪信息。`round_train`、`condition`、`marginal`、`axis_gram` 等可在链表示上继续操作。

## 计算约定

每个核心使用 `(左连接, 物理长度, 右连接)` 轴序，链的端点秩为 1。逐轴 Jacobi 薄 SVD 分解展开矩阵并按局部误差预算裁剪。全链报表按各截断范数平方和开根计算，浮点重构误差可另行核对。

## 数值及资源边界

稠密输入和重构最多 65,536 项，Gram、点集前缀、秩裁剪各自采用局部限制。链算术精确表示目标运算，浮点收缩仍受舍入影响。`target_met` 描述实际截断累计是否在目标预算内。

## 模块职责

| 模块 | 职责 | 定义 |
| --- | --- | --- |
| `bondloom/addition.py` | Direct sum bonds implement an exact linear combination. | combine |
| `bondloom/axes.py` | Axis identity, row-major strides and shape resource limits. | shape_of, coordinates, strides |
| `bondloom/blocks.py` | Read a bounded rectangular block without allocating outside coordinates. | read_block |
| `bondloom/contract.py` | Core-vector contraction along the left or right boundary. | push, pull |
| `bondloom/controls.py` | Resolve per-bond rank and absolute or relative error budgets. | controls |
| `bondloom/core.py` | A train core is indexed as left bond, physical coordinate, right bond. | Core |
| `bondloom/decompose.py` | Successive TT-SVD with a global Frobenius truncation budget. | compress |
| `bondloom/dense.py` | Bounded dense input with validated, finite row-major entries. | Dense |
| `bondloom/diagnostics.py` | Compare dense residual evidence with the truncation report. | audit |
| `bondloom/entry.py` | Access an individual value without expanding unrelated coordinates. | value_at |
| `bondloom/gram.py` | Physical-axis Gram contracts matching environments with one free axis. | axis_gram |
| `bondloom/hadamard.py` | Pointwise product with Kronecker bonds and explicit allocation guard. | product_train |
| `bondloom/inner.py` | Transfer matrices contract two trains without a dense tensor. | inner |
| `bondloom/interchange.py` | Versioned interchange for core arrays with explicit bond dimensions. | encode, decode |
| `bondloom/jacobi.py` | One-sided Jacobi orthogonalization avoids squaring the condition number. | orthogonalize |
| `bondloom/marginal.py` | Contract selected physical axes against signed weights. | marginal |
| `bondloom/materialize.py` | Bound reconstruction independently of the compact train size. | materialize |
| `bondloom/matrix.py` | Small real matrix products and reshaping for bond transforms. | rows, transpose, multiply, flat |
| `bondloom/norm.py` | Inspect train norm and differences under consistent coordinates. | norm, distance |
| `bondloom/orthogonality.py` | Measure deviations of left and right unfolded basis Gram matrices. | orthogonality |
| `bondloom/permute.py` | Transpose dense input while preserving old-to-new coordinate meaning. | permute |
| `bondloom/probes.py` | Evaluate sparse external coordinate sets with shared prefix contractions. | probe |
| `bondloom/profile.py` | Compare compression options in the coordinates of the same input. | rank_profile |
| `bondloom/rank.py` | Choose the smallest feasible prefix and track a rank cap separately. | select |
| `bondloom/report.py` | Truncation accounting follows original axis order. | Cut, Compression |
| `bondloom/right_cut.py` | Truncate a right-normalized core and return its left transfer. | cut_right |
| `bondloom/rounding.py` | Recompress a train by alternating orthogonal normalization and right cuts. | round_train |
| `bondloom/sliceops.py` | Fix coordinates using transfer matrices and close eliminated bonds. | condition |
| `bondloom/svd.py` | Thin SVD work on the smaller side of a bounded unfolding. | SVD, thin_svd |
| `bondloom/sweep.py` | Move the orthogonality center right by absorbing the local remainder. | left_normalize |
| `bondloom/train.py` | Validated bond adjacency with unit boundary ranks. | Train |
| `bondloom/unfolding.py` | Reshape and partition a single SVD for left-to-right TT-SVD. | cut_left |
