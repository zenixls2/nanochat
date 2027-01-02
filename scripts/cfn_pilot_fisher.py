"""第 32 個位置的通道相位幾何；只依賴傳入的 NumPy 陣列。"""

import numpy as np


def pilot(a, b, r, v, g):
    """輸入皆為 float64 [64,32,4,24]，相位通道依 cos、sin 分半。

    每個樣本、每頭各自將複數場 Z 正規化為單位 Frobenius 範數。
    p 為各列能量占比，純態相位 QFI 為 4(diag(p)-ppᵀ)。固定讀取
    係數，比較當下實讀取的 JᵀJ 及從當下到序列末端的損失梯度
    外積。後者使用原場尺度及固定上游 g，僅代表一階局部敏感度。
    global 是單位全域方向 u=1/√12 的 uᵀMu/tr(M)，先逐樣本、
    逐頭計算再等權平均；零跡項略過，無有效項回傳 0 並附計數。

    判準：qfi_global_abs_max < 1e-12、三項控制誤差 < 1e-6，
    且 read_global > 1e-6，支持 QFI 忽略讀取可見的全域相位；
    loss_global > 1e-6 才另支持損失方向也可見。閾值為數值診斷，
    非顯著性檢定。控制以固定種子的獨立通道方向做有限旋轉，
    用純態重疊及前向傳播的讀取差分核對解析式。此為經典場的
    幾何類比，單一位置無法推論量子效應、泛化或訓練收益。
    """
    t = 31
    n = 12
    state = np.zeros((*v.shape[1:3], 2*n, v.shape[-1]))
    for i in range(t + 1):
        state *= r[i, ..., None]
        state += b[i, ..., None] * v[i, ..., None, :]

    z = state[..., :n, :] + 1j * state[..., n:, :]
    norm = np.linalg.norm(z, axis=(-2, -1), keepdims=True)
    psi = z / np.where(norm > 0, norm, 1.)
    p = np.sum(np.abs(psi)**2, axis=-1)
    # 用非對角權重求對角線，避免 p 接近 1 時相減失準。
    weights = 4 * p[..., :, None] * p[..., None, :] * (1 - np.eye(n))
    qfi = weights.sum(-1, keepdims=True) * np.eye(n) - weights
    jac = (a[t, ..., n:, None] * psi.real - a[t, ..., :n, None] * psi.imag)
    read_metric = jac @ jac.swapaxes(-1, -2)

    # 只旋轉此刻已有的場；後續新寫入的值不隨之旋轉。
    adj = np.zeros_like(state)
    for i in range(len(v)-1, t-1, -1):
        if i+1 < len(v):
            adj *= r[i+1, ..., None]
        adj += a[i, ..., None] * g[i, ..., None, :]
    grad = (adj[..., n:, :] * z.real - adj[..., :n, :] * z.imag).sum(-1)
    loss_metric = grad[..., :, None] * grad[..., None, :]

    result = {}
    for name, metric in (("qfi", qfi), ("read", read_metric), ("loss", loss_metric)):
        trace = np.trace(metric, axis1=-2, axis2=-1)
        valid = trace > 0
        share = metric.sum(axis=(-2, -1))[valid] / (n * trace[valid])
        result[name + "_count"] = int(valid.sum())
        result[name + "_global"] = float(share.mean()) if share.size else 0.
        if name == "qfi":
            result["qfi_global_abs_max"] = float(np.max(np.abs(share), initial=0.))

    direction = np.random.default_rng(233).standard_normal(p.shape)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    h = 1e-4
    rotation = np.exp(1j * h * direction[..., None])
    rotated = psi * rotation
    overlap = np.sum(psi.conj() * rotated, axis=(-2, -1), keepdims=True)
    # 正交殘差等於 1-|overlap|²，避免直接相減造成精度損失。
    observed = 4 * np.sum(np.abs(rotated - overlap * psi)**2, axis=(-2, -1)) / h**2
    predicted = np.einsum("...i,...ij,...j->...", direction, qfi, direction)
    result["qfi_control_abs_max"] = float(np.max(np.abs(observed - predicted)))

    dz = (z * rotation - z * rotation.conj()) / (2*h)
    delta = np.concatenate((dz.real, dz.imag), axis=-2)
    slope = np.zeros_like(grad[..., 0])
    for i in range(t, len(v)):
        if i > t:
            delta *= r[i, ..., None]
        dr = np.einsum("bhi,bhij->bhj", a[i], delta)
        if i == t:
            expected_read = np.einsum("bhi,bhij->bhj", direction, jac)
            observed_read = dr / np.where(norm[..., 0] > 0, norm[..., 0], 1.)
            result["read_control_rel_l2"] = float(
                np.linalg.norm(observed_read - expected_read) / max(np.linalg.norm(jac), 1e-100))
        slope += (dr * g[i]).sum(-1)
    expected = (grad * direction).sum(-1)
    result["loss_control_rel_l2"] = float(
        np.linalg.norm(slope - expected) / max(np.linalg.norm(grad), 1e-100))
    return result
