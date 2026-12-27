"""FP32 5 x 16 row filter. Site likelihoods include the observed factor."""

from functools import cache

import mlx.core as mx


def _shape(pi, A, u):
    if pi.shape != (80,) or A.shape != (80, 80) or u.ndim != 3 or u.shape[2] != 16:
        raise ValueError("expected pi[80], A[80,80], u[T,B,16]")
    T, B, _ = u.shape
    if not T or not B:
        raise ValueError("empty sequence or batch")
    return T, B


def sequence_nll_reference(pi, A, u):
    """Portable recurrence with ordinary MLX autodiff."""
    T, _ = _shape(pi, A, u)
    r = pi
    scales = []
    for t in range(T):
        p = r * mx.tile(u[t], (1, 5))
        c = mx.sum(p, axis=-1, keepdims=True)
        scales.append(c)
        if t + 1 < T:
            r = (p / c) @ A
    return -mx.mean(mx.log(mx.stack(scales)))


_SETUP = """
    const uint a = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.x;
    threadgroup float row[80];
    threadgroup float partial[3];
"""

# All 96 lanes participate, including the 16 zero-padded lanes. The second
# barrier protects readers of partial and of the preceding shared row.
_REDUCE = """
        float subtotal = simd_sum(term);
        if ((a & 31) == 0) partial[a >> 5] = subtotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = partial[0] + partial[1] + partial[2];
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_FORWARD = _SETUP + """
    float r = a < 80 ? initial[a] : 0.0f;
    for (int t = 0; t < steps; ++t) {
        uint n = t * batch + b;
        uint j = 80 * n + a;
        float term = r * sites[16 * n + (a & 15)];
""" + _REDUCE + """
        if (a == 0) scales[n] = total;
        if (a < 80) {
            priors[j] = r;
            row[a] = term / total;
            filtered[j] = row[a];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < steps && a < 80) {
            r = 0.0f;
            for (uint k = 0; k < 80; ++k)
                r += row[k] * trans[80 * k + a];
        }
    }
"""

_BACKWARD = _SETUP + """
    threadgroup float site_grad[80];
    float w = -upstream / float(steps * batch);
    for (int t = int(steps) - 1; t >= 0; --t) {
        uint n = t * batch + b;
        uint j = 80 * n + a;
        float d = 0.0f;
        if (t + 1 < steps && a < 80) {
            for (uint k = 0; k < 80; ++k)
                d += row[k] * transposed[80 * k + a];
        }
        if (a < 80) d += feedback[j];
        float term = a < 80 ? d * filtered[j] : 0.0f;
""" + _REDUCE + """
        if (a < 80) {
            float dp = (d - total + w) / scales[n];
            site_grad[a] = dp * priors[j];
            row[a] = dp * sites[16 * n + (a & 15)];
            dr[j] = row[a];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a < 16) {
            float s = 0.0f;
            for (uint k = 0; k < 5; ++k) s += site_grad[16 * k + a];
            du[16 * n + a] = s;
        }
    }
"""


@cache
def _kernels():
    forward = mx.fast.metal_kernel(
        name="srn_r75_forward", input_names=["initial", "trans", "sites"],
        output_names=["priors", "filtered", "scales"], source=_FORWARD,
    )
    backward = mx.fast.metal_kernel(
        name="srn_r75_backward",
        input_names=["transposed", "sites", "priors", "filtered", "scales", "upstream","feedback"],
        output_names=["dr", "du"], source=_BACKWARD,
    )
    return forward, backward


def _dispatch(kernel, T, B, inputs, shapes):
    return kernel(
        inputs=inputs, template=[("steps", T), ("batch", B)],
        grid=(96 * B, 1, 1), threadgroup=(96, 1, 1),
        output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes),
    )


@mx.custom_function
def _filter(pi, A, u):
    T, B, _ = u.shape
    state = (T, B, 80)
    r, f, c = _dispatch(_kernels()[0], T, B, [pi, A, u], [state, state, (T, B)])
    return -mx.mean(mx.log(c)), r, f, c


@_filter.vjp
def _filter_vjp(primals, cotangents, outputs):
    _, A, u = primals
    _, r, f, c = outputs
    T, B, _ = u.shape
    dr, du = _dispatch(
        _kernels()[1], T, B, [A.T, u, r, f, c, cotangents[0],cotangents[2]], [r.shape, u.shape],
    )
    dA = (f[:-1].reshape(-1, 80).T @ dr[1:].reshape(-1, 80)
          if T > 1 else mx.zeros_like(A))
    return mx.sum(dr[0], axis=0), dA, du


def sequence_nll(pi, A, u):
    """Mean negative log likelihood over time and batch; first-order VJP."""
    _shape(pi, A, u)
    if (not mx.metal.is_available() or mx.default_device().type != mx.gpu
            or any(x.dtype != mx.float32 for x in (pi, A, u))):
        return sequence_nll_reference(pi, A, u)
    # Only the scalar and filtered rows support cotangents.
    return _filter(pi, A, u)[0]


def filtered(pi,A,u):
    _shape(pi,A,u)
    return _filter(pi,A,u)[2]
