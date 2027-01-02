import numpy as np


def pilot(a, b, r, v, g):
    """GRAPE phase-increment check on float64 [64,32,4,24] read fields.

    J(x,y)=(-y,x) acts on paired rows. An increment at t rotates both
    a and b for every s>=t. In coordinates rotated back on this suffix,
    all writes and reads are unchanged; only the incoming state becomes
    R(-delta) r_t S_{t-1}, since paired decay commutes with R. Hence
    P_t = a_t outer g_t + r_{t+1} P_{t+1} and the increment derivative
    per pair is -<P_t, J r_t S_{t-1}>. The independent chain rule sums
    <J a_s, S_s g_s> + <J b_s, P_s v_s> over the suffix.

    Expect suffix_rel64 < 1e-10 and fd_rel64 < 1e-6 for nondegenerate
    signals. FD checks one fixed random direction per batch/head for
    sum(g*read), holding g, amplitudes, offsets, r and v fixed. It does
    not check the phase-logit Jacobian or nonlinear loss away from base.
    cancellation_l1 is total unsigned read/write contribution divided
    by total absolute increment gradient. Compare both float32 paths
    against local float64; these errors include recurrence roundoff.
    The first increment is a pure rotation (zero initial state), so
    first_abs reports absolute suffix residue. Zero norms use a 1e-100
    floor; zero signal cannot validate a derivative or precision gain.
    """
    n = a.shape[-1] // 2
    if not np.array_equal(r[..., :n], r[..., n:]):
        raise ValueError("phase pairs require identical decay")

    def cross(x, y):
        return x[..., :n] * y[..., n:] - x[..., n:] * y[..., :n]

    def gradients(q, k, decay, values, upstream):
        # Store only the incoming states, before the current write.
        incoming = np.empty(q.shape + (values.shape[-1],), dtype=q.dtype)
        state = np.zeros_like(incoming[0])
        read_term = np.empty_like(q[..., :n])
        write_term = np.empty_like(read_term)
        local = np.empty_like(read_term)
        for t in range(len(q)):
            incoming[t] = decay[t, ..., None] * state
            state = incoming[t] + k[t, ..., None] * values[t, ..., None, :]
            read_term[t] = cross(q[t], np.einsum("...ij,...j->...i", state, upstream[t]))
        adj = np.zeros_like(state)
        for t in reversed(range(len(q))):
            adj += q[t, ..., None] * upstream[t, ..., None, :]
            write_term[t] = cross(k[t], np.einsum("...ij,...j->...i", adj, values[t]))
            x = incoming[t]
            local[t] = (adj[..., :n, :] * x[..., n:, :] -
                        adj[..., n:, :] * x[..., :n, :]).sum(-1)
            adj *= decay[t, ..., None]
        suffix = np.cumsum((read_term + write_term)[::-1], axis=0)[::-1]
        unsigned = np.cumsum((abs(read_term) + abs(write_term))[::-1], axis=0)
        return local, suffix, float(unsigned.sum())

    ref, suffix, mass = gradients(a, b, r, v, g)
    local32, suffix32, _ = gradients(*(x.astype(np.float32) for x in (a, b, r, v, g)))
    direction = np.random.default_rng(233).choice([-1., 1.], size=ref.shape)
    phase = np.cumsum(direction, axis=0)

    def reads(step):
        c, s = np.cos(step * phase), np.sin(step * phase)

        def rotate(x):
            u, w = x[..., :n], x[..., n:]
            return np.concatenate((c*u - s*w, s*u + c*w), axis=-1)

        q, k = rotate(a), rotate(b)
        state = np.zeros(a.shape[1:] + (v.shape[-1],))
        out = np.empty_like(v)
        for t in range(len(a)):
            state *= r[t, ..., None]
            state += k[t, ..., None] * v[t, ..., None, :]
            out[t] = np.einsum("...i,...ij->...j", q[t], state)
        return out

    def relative(x, target):
        return float(np.linalg.norm(x - target) / max(np.linalg.norm(target), 1e-100))

    h = 1e-6
    fd = ((reads(h) - reads(-h)) * g).sum(axis=(0, 3)) / (2*h)
    projected = (direction * ref).sum(axis=(0, 3))
    return {
        "grad_l2": float(np.linalg.norm(ref)),
        "fd_rel64": relative(fd, projected),
        "suffix_rel64": relative(suffix, ref),
        "local_rel32": relative(local32, ref),
        "suffix_rel32": relative(suffix32, ref),
        "first_abs": float(abs(suffix[0]).max()),
        "cancellation_l1": float(mass / max(abs(ref).sum(), 1e-100)),
    }
