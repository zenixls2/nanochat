"""Heisenberg picture：把區塊內的衰減移到讀取向量，僅跨區塊傳遞矩陣。"""

import numpy as np


def pilot(a, b, r, v, g):
    """比較 tile=16 對偶讀取與逐步遞推，輸入為 float64 [64,32,4,24]。

    判準：read、dV 各自的 L2 誤差除以 max(參考 L2, 1e-15) 皆 ≤ 1e-12。
    固定 a,b,r，零初態，末態無額外損失；僅驗證線性讀取與其對 v 的
    轉置，不代表全模型梯度、訓練品質或實測加速。假設 stability 的
    exp(-0.5) ≤ r ≤ 1；含零或極小衰減不適用前綴積除法。

    ops 合計前向及 dV，每次乘、加、除各計一，長 n 內積計 2n-1，
    cumprod 計 n-1 乘；含完整稠密乘法、末次邊界更新與反向重算，
    不計遮罩、搬移及誤差統計。carry_bytes 為單方向跨區塊狀態；
    tile_bytes 僅計 P,Q,K,W，非峰值記憶體。無跨訓練步歷史。
    """
    t, batch, heads, d = a.shape
    length = 16
    shape = (batch, heads, d, d)

    def direct(reverse):
        state = np.zeros(shape)
        out = np.empty_like(v)
        for i in (reversed(range(t)) if reverse else range(t)):
            if reverse:
                state += a[i, ..., None] * g[i, ..., None, :]
                out[i] = np.einsum("bhi,bhij->bhj", b[i], state)
                state *= r[i, ..., None]
            else:
                state *= r[i, ..., None]
                state += b[i, ..., None] * v[i, ..., None, :]
                out[i] = np.einsum("bhi,bhij->bhj", a[i], state)
        return out

    def dual(reverse):
        carry = np.zeros(shape)
        out = np.empty_like(v)
        starts = range(0, t, length)
        for start in (reversed(starts) if reverse else starts):
            sl = slice(start, start + length)
            p = np.cumprod(r[sl], axis=0)
            q = (a[sl] * p).transpose(1, 2, 0, 3)
            k = (b[sl] / p).transpose(1, 2, 0, 3)
            w = np.tril(q @ k.swapaxes(-1, -2))
            end = p[-1, ..., None]
            dst = out[sl].transpose(1, 2, 0, 3)
            if reverse:
                upstream = g[sl].transpose(1, 2, 0, 3)
                carry *= end
                dst[:] = w.swapaxes(-1, -2) @ upstream + k @ carry
                carry += q.swapaxes(-1, -2) @ upstream
            else:
                values = v[sl].transpose(1, 2, 0, 3)
                dst[:] = q @ carry + w @ values
                carry += k.swapaxes(-1, -2) @ values
                carry *= end
        return out

    def error(reverse):
        ref = direct(reverse)
        diff = dual(reverse) - ref
        return float(np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-15))

    n = length
    # Per tile, head, sample and direction: factors, scores, read, carry.
    factors = (n - 1) * d + 2 * n * d
    scores = n * n * (2 * d - 1)
    read = n * d * ((2 * d - 1) + (2 * n - 1) + 1)
    update = d * d * ((2 * n - 1) + 2)
    return {
        "read_rel_l2": error(False),
        "dv_rel_l2": error(True),
        "direct_ops": 2 * batch * heads * t * (5 * d * d - d),
        "dual_ops": 2 * batch * heads * (t // n) * (factors + scores + read + update),
        "carry_bytes": 8 * batch * heads * d * d,
        "tile_bytes": 8 * batch * heads * (3 * n * d + n * n),
    }
