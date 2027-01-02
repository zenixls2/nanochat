"""Unitary Evolution：量測 FP32 逆推相對於同一次 FP32 正推的漂移。

full 從末態連續逆推；seg8 每八步重載正推段末狀態；unit 把 r 設為 1，
用自己的正推作基準。三者皆從零態正推，逆推包含回到零態的最後一步。
state 比較每步還原的前態（重載前），read 比較 a @ S_t，dr 比較固定
上游 g 下各列獨立的衰減偏導（未合併實虛部）。全序列相對 L2 均低於
1e-3 才視為該模式初步可用；分母下限 1e-30，零訊號不提供有效證據。

只檢查給定短序列的數值穩定性。unit 的齊次部分是恆等映射，加性寫入
仍有捨入誤差；固定 a,b,v,g 改變 r 並非重算模型損失。完整歷史僅供
對照；本試驗不量測實際記憶體、速度或長序列穩定性。
"""
import numpy as np


def pilot(a, b, r, v, g):
    """輸入為 [64,32,4,24]，r 已重複實虛部且嚴格為正。"""
    a, b, r, v, g = (np.asarray(x, dtype=np.float32) for x in (a, b, r, v, g))
    steps, batch, heads, width = a.shape
    history = np.zeros((steps + 1, batch, heads, width, width), dtype=np.float32)
    result = {}

    def write(t):
        return b[t, ..., None] * v[t, ..., None, :]

    def measure(name, decay, stride):
        for t in range(steps):
            history[t + 1] = decay[t, ..., None] * history[t] + write(t)

        sums = np.zeros((3, 2), dtype=np.float64)

        def record(index, actual, reference):
            delta = np.subtract(actual, reference, dtype=np.float64)
            sums[index, 0] += np.sum(delta * delta)
            sums[index, 1] += np.sum(np.square(reference, dtype=np.float64))

        adj = np.zeros_like(history[0])
        for end in range(steps, 0, -stride):
            state = history[end]
            for t in range(end - 1, max(0, end - stride) - 1, -1):
                record(1, np.einsum("bhi,bhij->bhj", a[t], state),
                       np.einsum("bhi,bhij->bhj", a[t], history[t + 1]))
                state = (state - write(t)) / decay[t, ..., None]
                record(0, state, history[t])
                # The adjoint crosses checkpoint boundaries without resetting.
                adj += a[t, ..., None] * g[t, ..., None, :]
                record(2, np.sum(adj * state, axis=-1),
                       np.sum(adj * history[t], axis=-1))
                adj *= decay[t, ..., None]

        for metric, (error, scale) in zip(("state", "read", "dr"), sums):
            result[f"{name}_{metric}_rel"] = float(np.sqrt(error) / max(np.sqrt(scale), 1e-30))

    measure("full", r, steps)
    measure("seg8", r, 8)
    measure("unit", np.ones_like(r), steps)
    return result
