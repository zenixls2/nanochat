"""R61 bounded joint restart, with independent FP64 solver references."""
import math
import numpy as np
import mlx.core as mx
from .srn_factor import Factor, norm


@mx.compile
def _double(s,h):
    return s+h@s, h@h


@mx.compile
def _gis(old,n,m,scale,eps):
    # Shift each row inside [-7,7] before clipping. Each increment stays
    # between zero and the GIS proposal, preserving the minorizer.
    z = mx.log(old)
    z = z-.5*(z.max(-1,keepdims=True)+z.min(-1,keepdims=True))
    x = mx.clip(z + scale*(mx.log(n+eps)-mx.log(m+eps)), -7., 7.)
    return mx.exp(x-x.max(-1,keepdims=True))


class Precision(Factor):
    def __init__(self, *args, rho=.5, tol=1e-6, extra=24, **kwargs):
        super().__init__(*args,**kwargs)
        if not (0 < rho <= 1 and 0 < tol < 1 and extra > 0 and self.k**self.f <= 1024):
            raise ValueError("invalid or oversized cached resolvent")
        self.rho, self.tol, self.extra = rho,tol,extra
        self.g = mx.ones((2*self.w+extra,self.v))

    def addresses(self,h):
        return (*super().addresses(h), 2*self.w+h%self.extra)

    def future(self, prefix=()):
        """Snapshot this model and condition on token IDs or None gaps."""
        from .srn_future import Future
        return Future(self).extend(prefix)

    def restart(self):
        if getattr(self,"key",None) == (id(self.a),self.rho,self.tol):
            return self.c
        a = self.a[0]
        for i in range(1,self.f):
            n = len(a)*self.k
            a = (a[:,None,:,None]*self.a[i][None,:,None,:]).reshape(n,n)
        s,h = self.rho*mx.eye(len(a)), (1-self.rho)*a
        depth = 1
        while (1-self.rho)**depth > self.tol:
            s,h = _double(s,h)
            depth *= 2
        self.c = norm(s+h)
        self.key = id(self.a),self.rho,self.tol
        self.owner = self.a
        self.depth = depth
        return self.c

    def maximize(self, stats, eta=.1, eps=.5):
        if not (0<eta<=1 and eps>0):
            raise ValueError("invalid damping")
        i,a,n,m,ng,mg,ll = stats
        def blend(old,c):
            c = c+.001
            total = c.sum(-1,keepdims=True)
            return (1-eta)*old+eta*mx.where(total>0,c/mx.where(total>0,total,1),old)
        scale = mx.array(eta/(self.f+3))
        b = _gis(self.b,n,m,scale,mx.array(eps))
        g = _gis(self.g,ng,mg,scale,mx.array(eps))
        params = blend(self.pi,i),blend(self.a,a),b,g
        low = mx.log(b.min((1,2))).sum()+sum(mx.log(g[j:k].min()) for j,k in
                    [(0,self.w),(self.w,2*self.w),(2*self.w,len(g))])
        ok = mx.stack([mx.all(mx.isfinite(p)&(p>0)) for p in params]+[mx.isfinite(ll),low>-80])
        if not mx.all(ok).item():
            raise ArithmeticError("nonfinite or unsafe dynamic range")
        self.pi,self.a,self.b,self.g = params


def apply(p, matrices):
    for i,a in enumerate(matrices):
        p = np.moveaxis(np.moveaxis(p,i,-1) @ a,-1,i)
    return p


def solve(b, matrices, rho=.5, tol=1e-10, spectral=True):
    """Single probability tensor; report measured restart residual / rho."""
    if not (0<rho<=1 and tol>0):
        raise ValueError("invalid precision")
    q = 1-rho
    def bound(p):
        return np.abs(rho*b+q*apply(p,matrices)-p).sum()/(2*rho)
    if spectral:
        try:
            eig, vec = zip(*(np.linalg.eig(a) for a in matrices))
            if math.prod(np.linalg.cond(v) for v in vec)<1e6:
                lam = eig[0]
                for row in eig[1:]:
                    lam = np.multiply.outer(lam,row)
                p = apply(apply(b,vec)*(rho/(1-q*lam)),[np.linalg.inv(v) for v in vec])
                p = np.maximum(p.real,0)
                p /= p.sum()
                err = bound(p)
                if err <= tol:
                    return p,err,"spectral"
        except np.linalg.LinAlgError:
            pass
    p = b
    for step in range(10000):
        nxt = rho*b + q*apply(p,matrices)
        err = np.abs(nxt-p).sum()/(2*rho)
        if err <= tol:
            return p,err,step
        p = nxt
    raise ArithmeticError("unattained tolerance")


def finite_time(b, matrices, tau, tol):
    """Uniformization for dp/dt=p(P-I); allocate the tail at final depth."""
    if not (0<=tau<=500 and 1e-13<=tol<1):
        raise ValueError("outside FP64 pilot range")
    weight = math.exp(-tau)
    total, out, p = weight,weight*b,b
    for i in range(1,2049):
        if 1-total <= tol:
            return out+max(0,1-total)*p,i-1
        p = apply(p, matrices)
        weight *= tau/i
        total += weight
        out += weight*p
    raise ArithmeticError("tail")


def tt(p,tol):
    """Diagnostic only: reconstruct, rectify and validate against the dense input."""
    if p.ndim<2 or not 0<tol<1:
        raise ValueError("invalid TT request")
    residual,cores,r = p,[],1
    local = tol**2/(p.size*(p.ndim-1))
    for k in p.shape[:-1]:
        u,s,v = np.linalg.svd(residual.reshape(r*k,-1),full_matrices=False)
        tails = np.r_[np.cumsum(s[::-1]**2)[::-1],0.]
        rank = max(1,int(np.argmax(tails<=local)))
        cores.append(u[:,:rank].reshape(r,k,rank))
        residual = s[:rank,None]*v[:rank]
        r = rank
    cores.append(residual.reshape(r,p.shape[-1],1))
    approx = cores[0]
    for c in cores[1:]:
        approx = np.tensordot(approx,c,axes=1)
    approx = np.maximum(0,approx.reshape(p.shape))
    approx /= approx.sum()
    if not np.abs(approx-p).sum()/2<=tol:
        raise ArithmeticError("TV budget failed")
    return cores,approx
