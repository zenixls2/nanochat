"""Causal write-to-read interference diagnostic for a frozen CFN trace."""

import numpy as np


def pilot(a, b, r, v, g):
    """Measure cancellation across write times (forward) and read times (dV).

    Inputs are float64 [time, batch, head, channel], with decay already
    duplicated across real and imaginary channels. Each path sums channels
    before squaring. Pool energies over all endpoints, examples and heads.
    Ratio = energy of the sum / sum of path energies: below 1 indicates net
    cancellation, above 1 reinforcement. Flag pronounced cancellation when
    below both 1 and the 5th percentile of 32 paired random-sign trials.
    Independent signs per causal edge preserve path energies; the expected
    control ratio is 1. The percentile is descriptive, not a significance test.

    Assumes zero initial state and fixed a, b, r and upstream g. Reconstruction
    checks the local recurrence and its value adjoint only. This pooled signal
    can hide head differences and cannot establish an effect on loss.
    """
    steps, batch, heads, width = a.shape
    kernel = np.zeros((batch, heads, steps, steps), dtype=np.float64)
    state = np.zeros((batch, heads, width, width), dtype=np.float64)
    reads = np.empty_like(v)
    for t in range(steps):
        # K[t,s] = sum_i a[t,i] b[s,i] product_{s<u<=t} r[u,i].
        weight = a[t].copy()
        for s in range(t, -1, -1):
            kernel[..., t, s] = np.einsum("bhi,bhi->bh", weight, b[s])
            weight *= r[s]
        state *= r[t, ..., None]
        state += b[t, ..., None] * v[t, ..., None, :]
        reads[t] = np.einsum("bhi,bhij->bhj", a[t], state)

    adj = np.zeros_like(state)
    dv = np.empty_like(v)
    for t in reversed(range(steps)):
        adj += a[t, ..., None] * g[t, ..., None, :]
        dv[t] = np.einsum("bhi,bhij->bhj", b[t], adj)
        adj *= r[t, ..., None]

    rng = np.random.default_rng(233)
    results = {}
    directions = []
    for name, k, source, ref in (
        ("forward", kernel, v, reads),
        ("backward", kernel.swapaxes(-1, -2), g, dv),
    ):
        x = source.transpose(1, 2, 0, 3)
        expected = ref.transpose(1, 2, 0, 3)
        total = k @ x
        np.testing.assert_allclose(total, expected, atol=1e-12, rtol=1e-10,
                                   equal_nan=False)
        energy = np.sum(k**2 * np.sum(x**2, axis=-1)[..., None, :])
        if not np.isfinite(energy) or energy <= 0:
            raise ValueError(f"{name}: undefined path energy ratio")
        results[name + "_path_energy"] = float(energy)
        results[name + "_ratio"] = float(np.sum(total**2) / energy)
        results[name + "_max_abs_error"] = float(np.max(np.abs(total - expected)))
        directions.append((name, x, energy, []))

    for _ in range(32):
        signed = kernel * (2 * rng.integers(2, size=kernel.shape, dtype=np.int8) - 1)
        for (name, x, energy, trials), k in zip(
            directions, (signed, signed.swapaxes(-1, -2))
        ):
            trials.append(np.sum((k @ x)**2) / energy)
    for name, _, _, trials in directions:
        results[name + "_sign_mean"] = float(np.mean(trials))
        results[name + "_sign_p05"] = float(np.quantile(trials, 0.05))
    return results
