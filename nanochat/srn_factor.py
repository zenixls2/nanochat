"""R60: full joint factorial SRN on MLX. All arrays are FP32."""
import math
import mlx.core as mx
import numpy as np


def norm(x):
    return x / x.sum(-1, keepdims=True)


def joint(rows):
    out = rows[0]
    for row in rows[1:]:
        out = (out[:, None, :] * row[None, :, :]).reshape(-1, row.shape[-1])
    return out


def axis(x, a, f):
    # x has a leading batch dimension; fold non-active indices into M.
    if f == 0 and x.ndim > 2:
        return (a.T @ x.reshape(len(x), a.shape[0], -1)).reshape(x.shape)
    y = mx.swapaxes(x, f+1, -1)
    return mx.swapaxes((y.reshape(-1, a.shape[0]) @ a).reshape(y.shape), f+1, -1)


def columns(x, f):
    return mx.swapaxes(x, f+1, -1).reshape(-1, x.shape[f+1])


class Factor:
    def __init__(self, vocab=1024, sites=16, factors=2, bos=1015, seed=42):
        self.w = math.isqrt(vocab)
        if self.w**2 != vocab or not 0 <= bos < vocab or min(sites, factors) < 1:
            raise ValueError("invalid dimensions")
        self.v, self.k, self.f, self.bos = vocab, sites, factors, bos
        self.shape = (sites,)*factors
        rng = np.random.default_rng(seed)
        def draw(*shape):
            return norm(mx.array(rng.random(shape, dtype=np.float32)**2 + .05))
        self.pi = draw(factors, sites)
        self.a = draw(factors, sites, sites)
        self.b = draw(factors, sites, vocab)
        self.g = mx.ones((2*self.w, vocab))

    def addresses(self, h):
        return h//self.w, self.w+h%self.w

    def tables(self, x):
        # x contains only consumed inputs. Deduplication is a cache index.
        if (x.ndim != 2 or not x.size or x.dtype.kind not in "iu"
                or x.min()<0 or x.max()>=self.v):
            raise ValueError("invalid inputs")
        unique, ix = np.unique(x, return_inverse=True)
        n = self.k**self.f
        floats = n*(4*self.v + (2*self.f+12)*x.size) + 5*x.size*self.v
        if floats*4 > 512*1024**2:
            raise MemoryError("split batch or reduce joint size before constructing tables")
        h = mx.array(unique.astype(np.int32))
        ix = mx.array(ix.reshape(x.shape).astype(np.int32))
        u = joint(self.b)
        d = mx.ones((len(h),self.v))
        for row in self.addresses(h):
            d = d*self.g[row]
        return u, d, d @ u.T, ix, h

    def prior(self):
        return joint(self.pi[..., None]).reshape(1, *self.shape)

    def move(self, p):
        if self.f > 2:
            if getattr(self, "_cached_a", None) is not self.a:
                def block(lo, hi):
                    a = self.a[lo]
                    for i in range(lo+1, hi):
                        b = self.a[i]
                        n = a.shape[0]*self.k
                        a = (a[:,None,:,None]*b[None,:,None,:]).reshape(n,n)
                    return a
                mid = self.f//2
                self._blocks = block(0, mid), block(mid, self.f)
                self._cached_a = self.a
            l, r = self._blocks
            q = p.reshape(len(p),len(l),len(r))
            return ((l.T @ q).reshape(-1,len(r)) @ r).reshape(p.shape)
        for f in range(self.f):
            p = axis(p, self.a[f], f)
        return p

    def restart(self):
        return None

    def predict(self, x):
        """Batch by time, shifted inputs. No target argument."""
        u, d, z, ix, _ = self.tables(x)
        p, rows = self.prior(), []
        c = self.restart()
        for t in range(x.shape[1]):
            pz = p.reshape(-1, u.shape[0])/z[ix[:, t]]
            rows.append((pz @ u)*d[ix[:, t]])
            if t+1 < x.shape[1]:
                # Shared target gate cancels in the normalized filter.
                obs = u.T[mx.array(x[:, t+1].astype(np.int32))]
                p = norm(pz*obs)
                if c is not None:
                    p = p @ c
                p = self.move(p.reshape(-1, *self.shape))
        return mx.stack(rows, axis=1)

    def expected(self, y, *, collect=False):
        if y.ndim != 2 or not y.size or y.dtype.kind not in "iu" or y.min()<0 or y.max()>=self.v:
            raise ValueError("expected nonempty unpadded token rows")
        x = np.roll(y.astype(np.int32), 1, axis=1)
        x[:, 0] = self.bos
        u, d, z, ix, h = self.tables(x.T)
        ids = mx.array(y.T.copy().astype(np.int32))
        batch, length = y.shape
        obs = (u.T[ids]/z[ix]*d[ix, ids][..., None]).reshape(length, batch, *self.shape)
        p, left, scales = self.prior(), [], []
        loop = self.restart()
        heads, tails = [[] for _ in range(self.f)], [[] for _ in range(self.f)]
        for t in range(length):
            raw = p*obs[t]
            c = raw.reshape(batch,-1).sum(-1).reshape(batch, *(1,)*self.f)
            scales.append(c)
            left.append(raw/c)
            if t+1 < length:
                p = left[-1]
                if loop is not None:
                    p = (p.reshape(batch,-1) @ loop).reshape(p.shape)
                for f in range(self.f):
                    heads[f].append(columns(p, f))
                    p = axis(p, self.a[f], f)
        beta, gamma = mx.ones_like(left[-1]), []
        for t in reversed(range(length)):
            gamma.append(left[t]*beta)
            if t:
                beta = obs[t]*beta/scales[t]
                if loop is not None:
                    beta = (beta.reshape(batch,-1) @ loop.T).reshape(beta.shape)
                for f in reversed(range(self.f)):
                    tails[f].append(columns(beta, f))
                    beta = axis(beta, self.a[f].T, f)
        w = mx.stack(gamma[::-1]).reshape(-1, *self.shape)
        initial = mx.stack([columns(gamma[-1], f).sum(0) for f in range(self.f)])
        edges = mx.zeros_like(self.a)
        if length > 1:
            # Reuse both sweeps. One count GEMM per mode for all edges.
            totals = [mx.concatenate(l).T @ mx.concatenate(r[::-1])
                      for l,r in zip(heads, tails, strict=True)]
            edges = self.a*mx.stack(totals)
            if loop is not None:
                edges = edges/self.rho
        # One row per unique gate context, with no token-state-vocab cube.
        group = mx.zeros_like(z).at[ix.flatten()].add(w.reshape(-1, u.shape[0]))
        if collect:
            self.exposure = (h, group)
        r = group/z
        joint_m = (u*(r.T @ d)).reshape(*self.shape, self.v)
        n, m = [], []
        for f in range(self.f):
            other = tuple(i for i in range(self.f) if i != f)
            marginal = w.sum(tuple(i+1 for i in other)) if other else w
            n.append(mx.zeros((self.v,self.k)).at[ids.flatten()].add(marginal).T)
            m.append(joint_m.sum(other) if other else joint_m)
        mg = d*(r @ u)
        ng = mx.zeros_like(d).at[ix.flatten(), ids.flatten()].add(mx.ones((ids.size,)))
        def gates(values):
            out = mx.zeros_like(self.g)
            for row in self.addresses(h):
                out = out.at[row].add(values)
            return out
        return (initial, edges, mx.stack(n), mx.stack(m), gates(ng), gates(mg),
                mx.log(mx.stack(scales)).sum())

    def maximize(self, stats, eta=1., eps=.001):
        if not 0 < eta <= 1 or eps <= 0:
            raise ValueError("invalid damping")
        def mle(old, counts):
            total = counts.sum(-1, keepdims=True)
            return old*(1-eta) + eta*mx.where(total>0, counts/mx.where(total>0,total,1), old)
        def gis(old, n, m):
            s = mx.log(old) + eta/(self.f+len(self.addresses(0)))*(mx.log(n+eps)-mx.log(m+eps))
            return mx.exp(s-s.max(-1,keepdims=True))
        i, a, nb, mb, ng, mg, ll = stats
        params = mle(self.pi,i), mle(self.a,a), gis(self.b,nb,mb), gis(self.g,ng,mg)
        low = sum(mx.min(mx.log(p)) for p in (params[2][f] for f in range(self.f)))
        low = low + sum(mx.min(mx.log(params[3][row])) for row in self.addresses(mx.arange(self.v)))
        ok = mx.stack([mx.all(mx.isfinite(p) & (p>0)) for p in params]
                      + [mx.isfinite(ll), low > -80])
        if not mx.all(ok).item():
            raise ArithmeticError("invalid update")
        self.pi, self.a, self.b, self.g = params
