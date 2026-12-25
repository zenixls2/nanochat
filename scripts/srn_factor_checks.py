"""R60: independent tiny path sum and synthetic MLX kernel timings."""
from itertools import product
from time import perf_counter
import mlx.core as mx
import numpy as np
from nanochat.srn_factor import Factor


def enumerate_stats(net, y):
    pi, a, b, g = [np.asarray(p).astype(float) for p in (net.pi,net.a,net.b,net.g)]
    init, edges, nb, mb, ng, mg = result = [
        np.zeros_like(p) for p in (pi,a,b,b,g,g)]
    states = list(product(range(net.k), repeat=net.f))
    ll = 0.
    for row in y:
        history = [net.bos, *row[:-1]]
        paths = []
        for path in product(states, repeat=len(row)):
            mass = 1.
            probs = []
            for t, (z, h) in enumerate(zip(path,history)):
                p = g[h//net.w]*g[net.w+h%net.w]
                for f, j in enumerate(z):
                    mass *= pi[f,j] if not t else a[f,path[t-1][f],j]
                    p *= b[f,j]
                probs.append(p/p.sum())
                mass *= probs[-1][row[t]]
            paths.append((mass,path,probs))
        total = sum(x[0] for x in paths)
        ll += np.log(total)
        for mass,path,probs in paths:
            w = mass/total
            for t, z in enumerate(path):
                for f,j in enumerate(z):
                    if t:
                        edges[f,path[t-1][f],j] += w
                    else:
                        init[f,j] += w
                    nb[f,j,row[t]] += w
                    mb[f,j] += w*probs[t]
                h = history[t]
                for r in (h//net.w, net.w+h%net.w):
                    ng[r,row[t]] += w
                    mg[r] += w*probs[t]
    return [*result,ll]


def verify():
    rng = np.random.default_rng(60)
    for f,length in [(1,1),(2,3),(3,3),(4,2)]:
        m = Factor(9,2,f,8)
        m.g = mx.array(rng.uniform(.15,1,(6,9)).astype('f'))
        y = np.array([[2,2,7],[2,5,1]],np.int32)[:,:length]
        x = np.roll(y,1,axis=1)
        x[:,0] = m.bos
        ref = enumerate_stats(m,y)
        stats = m.expected(y)
        for v,r in zip(stats,ref,strict=True):
            np.testing.assert_allclose(np.asarray(v),r,atol=3e-6,rtol=1e-5)
        p = np.array(m.predict(x))
        np.testing.assert_allclose(p.sum(-1),1,atol=2e-6)
        ll = np.log(np.take_along_axis(p,y[...,None],axis=-1)).sum()
        np.testing.assert_allclose(ll,ref[-1],atol=4e-6)
        changed = x.copy()
        changed[:,-1] = 4
        np.testing.assert_allclose(np.asarray(m.predict(changed))[:,:-1],p[:,:-1],atol=2e-6)
        old = m.b
        m.b = mx.ones_like(m.b)
        assert np.max(abs(np.asarray(m.predict(x))-p)) > .001
        m.b = old
        for i in range(6):
            m.maximize(stats,eta=1 if i==0 else .5)
            stats = m.expected(y)
            new = stats[-1].item()
            assert new >= ll-5e-6
            p2 = np.asarray(m.predict(x))
            np.testing.assert_allclose(np.log(np.take_along_axis(p2,y[...,None],axis=-1)).sum(),
                                       new,atol=5e-6)
            ll = new
    print("PASS path enumeration 1..4 factors: moments, likelihood, causality, intervention, GEM")


def timed(fn):
    times = []
    for i in range(12):
        t = perf_counter()
        mx.eval(fn())
        times.append(perf_counter()-t)
    return round(np.median(times[3:])*1000,4)


def main():
    mx.set_cache_limit(48<<20)
    verify()
    rng = np.random.default_rng(60)
    for k,f in [(16,2),(8,3),(4,4)]:
        net = Factor(sites=k,factors=f)
        # Dense transition is restricted to this synthetic numerical reference.
        a = np.array([[1.]],np.float32)
        for row in np.array(net.a):
            a = np.kron(a,row)
        a = mx.array(a)
        z = mx.array(rng.random((2048,*net.shape),dtype=np.float32))
        flat = z.reshape(2048,-1)
        dense = lambda: flat @ a
        modes = lambda: net.move(z).reshape(2048,-1)
        np.testing.assert_allclose(np.array(dense()),np.array(modes()),atol=3e-6,rtol=2e-5)
        y = rng.integers(1024,size=(32,64),dtype=np.int32)
        def step():
            net.maximize(net.expected(y),eta=.25)
            return net.a
        before = net.expected(y)[-1].item()
        dense_ms, modes_ms, update_ms = timed(dense), timed(modes), timed(step)
        after = net.expected(y)[-1].item()
        assert after > before
        print(f"{f}x{k} 2048 independent transitions ms dense={dense_ms} factored={modes_ms}; "
              f"32x64 E+GEM ms={update_ms} synthetic ll={before:.2f}->{after:.2f}")
    print("MLX peak MiB",mx.get_peak_memory()/2**20)


if __name__ == "__main__":
    main()
