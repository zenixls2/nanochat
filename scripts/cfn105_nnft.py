"""python -m scripts.cfn105_nnft DATA {r104,a,b,c,d,e,s} SHA256

Conditional NNFT diagnostic (arXiv:2307.03223). P selects twelve fixed
log-probability differences from two training histories. For parameter block
B, A_B = P J_B D_B, with D scaling each tensor by its checkpoint RMS.
G_B = A_B A_B^T; independent blocks add. Participation rank tr(G)^2/tr(G²)
is bounded by 12 for this projection. Weight spectra use G = W W^T instead.
Layer overlap is the Frobenius cosine of response Grams (uncentered kernel
alignment). Raw gradients include the expansion Jacobian; expanded gradients
describe hypothetical independent dense interventions, even for tied factors.

For iid standard Gaussian z, use raw w+epsilon D z. The connected cumulant
K1122 = E[X²Y²] - E[X²]E[Y²] - 2E[XY]² for centered log odds uses the
unbiased fourth k-statistic below. Bootstrap entire draws across both probes
and scales. Intervals condition on one checkpoint and one history pair;
shared suffixes induce covariance. Neither ranks nor K measure accuracy.
"""
import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import mlx.core as mx
import numpy as np
from nanochat import cfn_wide as wide


def verify(path, pin):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != pin:
        raise ValueError(f"SHA256 mismatch: {path}")


def validate(p, template):
    if p.keys() != template.keys():
        raise ValueError("checkpoint keys")
    for k, v in p.items():
        if (v.shape != template[k].shape or v.dtype != mx.float32
                or not np.isfinite(np.asarray(v)).all()):
            raise ValueError(k)


def rank(g):
    energy = np.sum(g*g)
    return np.trace(g)**2 / energy if energy else 0.


def spectra(label, p):
    for k, v in sorted(p.items()):
        if v.ndim < 2:
            continue
        w = np.asarray(v, dtype=float).reshape(v.shape[0], -1)
        s = np.linalg.svd(w, compute_uv=False)
        power = s*s
        print(label, k, w.shape, "singular top8", s[:8], "rank",
              power.sum()**2 / (power @ power) if power.any() else 0.)


def scales(p):
    return {k: float(np.sqrt(np.mean(np.asarray(v, dtype=float)**2)))
            for k, v in p.items()}


def jacobian(label, p, transform, response):
    # Reverse passes use coordinate projections, never a vocabulary Jacobian.
    grad = mx.grad(lambda w, row: mx.sum(response(transform(w))*row))
    rows = {k: [] for k in p}
    for row in np.eye(12, dtype="f"):
        g = grad(p, mx.array(row))
        mx.eval(g)
        for k in p:
            rows[k].append(np.asarray(g[k]).reshape(-1).copy())
    layers = {}
    total = np.zeros((12, 12))
    for k, scale in sorted(scales(p).items()):
        a = np.asarray(rows.pop(k), dtype=float)*scale
        g = a @ a.T
        if not np.isfinite(g).all():
            raise ValueError(k)
        total += g
        print(label, k, "trace rank", np.trace(g), rank(g))
        if k.startswith("src"):
            # Compare output sensitivities to the four projection columns
            # (q,k,dt,offset) of each channel. Exclude shared value columns.
            parts = a.reshape(12, -1, p[k].shape[1])[:, :, :64].reshape(12,-1,16)
            grams = np.einsum("imc,jmc->cij",parts,parts).reshape(16,-1)
            units = grams / np.maximum(np.linalg.norm(grams,axis=1,keepdims=True),1e-30)
            sim = (units@units.T)[np.triu_indices(16,1)]
            print(label,k,"phase Gram cosine median/max", np.median(sim),sim.max())
        if k[-1] in "0123":
            layer = k[-1]
            layers[layer] = layers.get(layer, 0.) + g
    print(label, "total trace rank", np.trace(total), rank(total))
    for i, g in layers.items():
        print(label, "layer", i, "trace rank", np.trace(g), rank(g))
    for i, j in combinations(sorted(layers), 2):
        a, b = layers[i], layers[j]
        d = np.linalg.norm(a)*np.linalg.norm(b)
        print(label, "overlap", i, j, np.sum(a*b)/d if d else None)
    return total


def moments(z):
    n = len(z)
    x, y = (z-z.mean(0)).T
    xx, yy, xy = (x*x).mean(), (y*y).mean(), (x*y).mean()
    k = n*n*((n+1)*((x*y)**2).mean()-(n-1)*(xx*yy+2*xy*xy))
    return np.array([xx*n/(n-1), yy*n/(n-1), xy*n/(n-1),
                     k/((n-1)*(n-2)*(n-3))])


def ensemble(p, response, gram):
    rng = np.random.default_rng(105)
    fixture = rng.standard_normal((16384, 2))
    np.testing.assert_allclose(moments(fixture), [1, 1, 0, 0], atol=.1)
    np.testing.assert_allclose(moments(fixture[:, ::-1]),
                               moments(fixture)[[1, 0, 2, 3]], atol=1e-12)
    eps = (.002, .004)
    scale = scales(p)
    clean = response(p)
    mx.eval(clean)
    samples = np.empty((256, 2, 2))
    for i in range(len(samples)):
        noise = {k: mx.array(rng.standard_normal(p[k].shape, dtype="f"))*scale[k]
                 for k in sorted(p)}
        for j, e in enumerate(eps):
            w = {k: v+e*noise[k] for k, v in p.items()}
            samples[i, j] = np.asarray(response(w)-clean, dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError("nonfinite response")
    boot = np.empty((1000, 2))
    for i in range(len(boot)):
        pair = samples[rng.integers(len(samples), size=len(samples))]
        boot[i] = [moments(z)[-1] for z in pair.transpose(1, 0, 2)]
    for j, e in enumerate(eps):
        z = samples[:, j]
        m = moments(z)
        np.testing.assert_allclose(m[:3], np.cov(z.T)[[0, 1, 0], [0, 1, 1]])
        if min(m[:2]) <= 1e-14:
            raise ValueError("degenerate ensemble")
        print("epsilon", e, "drift", z.mean(0), "C11 C22 C12 K1122", m,
              "K95", np.quantile(boot[:, j], [.025, .975]),
              "contrast variance", np.var(z[:, 0]-z[:, 1], ddof=1),
              "linear C", e*e*gram[:2, :2])
    print("paired K(.004)-K(.002) 95%",
          np.quantile(boot[:, 1]-boot[:, 0], [.025, .975]))


def main(data, arm, sha):
    # The shared SwiGLU path calls a Metal primitive even in scan mode.
    mx.set_cache_limit(48 << 20)
    assert mx.default_device().type == mx.gpu
    baseline = arm == "r104"
    root = data/("r104full" if baseline else "r105"+arm)/"exits.npz"
    cache = data/"r93control/train.u16"
    if baseline and sha != "379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8":
        raise ValueError("R104 pin")
    verify(root, sha)
    verify(cache, "46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d")
    identity = lambda w: w
    if baseline:
        initial, transform = wide.initial(), identity
    else:
        from nanochat.cfn_compact import initial as compact, expand
        initial, transform = compact(arm), expand
    p = mx.load(str(root))
    validate(p, initial)
    dense = transform(p)
    initial_dense = transform(initial)
    validate(dense, initial_dense)
    print("arm sha", arm, sha, "raw parameters", sum(v.size for v in p.values()))
    a = np.fromfile(cache, "<u2", count=128).reshape(2, 64).astype("i")
    a[:, 0] = 1015
    a[1, -16:] = a[0, -16:]
    x = mx.array(a.T)

    def response(w):
        pr = wide.predict(w, x, "scan")[:, -1]
        return (mx.log(pr[:, 65:77:2])-mx.log(pr[:, 66:78:2])).T.reshape(-1)

    pr = np.asarray(wide.predict(dense, x, "scan"))
    np.testing.assert_allclose(pr, np.asarray(wide.predict(dense, x)), atol=2e-5, rtol=1e-4)
    np.testing.assert_allclose(pr.sum(-1), 1., atol=6e-6)
    np.testing.assert_allclose(pr[:, :29], np.asarray(wide.predict(dense, x[:29], "scan")),
                               atol=2e-5, rtol=1e-4)
    if np.max(np.abs(pr-np.asarray(wide.predict(initial_dense, x, "scan")))) < 1e-5:
        raise ValueError("weight intervention")
    np.testing.assert_allclose(rank(np.eye(3)), 3.)
    np.testing.assert_allclose(rank(np.ones((3, 3))), 1.)
    spectra("wide", dense)
    gram = jacobian("wide", dense, identity, response)
    if not baseline:
        spectra("raw", p)
        gram = jacobian("raw", p, transform, response)
    ensemble(p, lambda w: response(transform(w))[:2], gram)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("arm", choices=["r104", *"abcdes"])
    parser.add_argument("sha")
    main(**vars(parser.parse_args()))
