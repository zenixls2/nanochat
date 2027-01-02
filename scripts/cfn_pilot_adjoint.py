"""伴隨法與直接因果核的 FP64 核對；輸入皆為 [64,32,4,24]，r 已展開。

判準：dB、dV 的相對 L2 誤差皆須有限且 ≤ 1e-11（分母下限 1e-30）。
far32_energy_frac 為讀取 t 對寫入 s 的各別梯度平方和中，t-s ≥ 32
所占比例；總能量為零時記 0。先平方再跨時間加總，避免不同讀取互抵。
此比例僅描述本批次的遠距訊號，受可用時間對數及 g 影響，無通過門檻。
固定 a、r，視 b、v 為獨立變數；未含共享參數或正規化的間接梯度，
也無法推論超出視窗的記憶能力。直接核耗時隨序列長度平方成長。
"""
import numpy as np


def pilot(a, b, r, v, g):
    adj = np.zeros((*b.shape[1:], v.shape[-1]), dtype=np.float64)
    db, dv = np.empty_like(b), np.empty_like(v)
    for t in reversed(range(len(a))):
        adj += a[t, ..., :, None] * g[t, ..., None, :]
        db[t] = np.einsum("bhij,bhj->bhi", adj, v[t])
        dv[t] = np.einsum("bhi,bhij->bhj", b[t], adj)
        adj *= r[t, ..., None]

    # K[t,s] = <a[t] * product(r[s+1:t+1]), b[s]>，逐欄計算。
    ref_b, ref_v = np.empty_like(b), np.empty_like(v)
    total = np.zeros(2)
    far = np.zeros(2)
    for s in range(len(a)):
        w = a[s:].copy()
        w[1:] *= np.cumprod(r[s+1:], axis=0)
        gv = np.einsum("tbhd,bhd->tbh", g[s:], v[s])
        kernel = np.einsum("tbhd,bhd->tbh", w, b[s])
        for j, (ref, vec, scale) in enumerate(((ref_b, w, gv), (ref_v, g[s:], kernel))):
            contrib = vec * scale[..., None]
            ref[s] = contrib.sum(axis=0)
            energy = np.einsum("tbhd,tbhd->t", contrib, contrib)
            total[j] += energy.sum()
            far[j] += energy[32:].sum()

    out = {}
    for j, (name, grad, ref) in enumerate((("dB", db, ref_b), ("dV", dv, ref_v))):
        err = np.linalg.norm(grad - ref) / max(np.linalg.norm(ref), 1e-30)
        out[name + "_rel_l2"] = float(err)
        out[name + "_far32_energy_frac"] = float(far[j] / total[j]) if total[j] else 0.0
    return out
