"""R67: compile shared categorical factors to a full-joint MLX filter."""
import math
import numpy as np
import mlx.core as mx
from .srn_factor import Factor, norm, joint
from .srn_precision import _gis


class Shared(Factor):
    def __init__(self, common=16, mode="shared", seed=42):
        super().__init__(sites=256, factors=1, seed=seed)
        self.c, self.p = common, math.isqrt(256//common)
        if common*self.p**2 != 256 or mode not in ("shared","dense","independent","split","tied","write"):
            raise ValueError("invalid layout")
        self.mode = mode
        c,p = self.c,self.p
        rng = np.random.default_rng(seed)
        def draw(*shape):
            return norm(mx.array(rng.random(shape,dtype=np.float32)**2+.05))
        self.g = mx.ones((88,self.v))
        self.l = draw(c,self.v)
        self.r = draw(2,p,self.v) if mode=="split" else draw(p*p,self.v)
        self.fields = ["pi","g","l","r"]
        if mode=="dense":
            self.fields += ["a"]
        else:
            self.kern = draw(c,c)
            self.fields += ["kern","private"]
            if mode=="independent":
                self.private = draw(p*p,p*p)
            else:
                self.private = draw(1 if mode=="tied" else 2,c,p,p)
            if mode=="write":
                self.write = draw(p,p,c)
                self.route = mx.array([[.75,.25]]*c)
                self.fields += ["write","route"]
        self.compile_tables()

    def addresses(self,h):
        return (*super().addresses(h),64+h%24)

    def compile_tables(self):
        r = joint(self.r) if self.mode=="split" else self.r
        self.b = joint([self.l,r])[None]
        if self.mode=="dense":
            return
        if self.mode=="independent":
            t = self.kern[:,None,:,None]*self.private[None,:,None,:]
        else:
            a,b = self.private[0],self.private[-1]
            part = a[:, :, None, :, None]*b[:, None, :, None, :]
            f = self.kern[:,None,None,:]
            if self.mode=="write":
                f = self.route[:,0,None,None,None]*f+self.route[:,1,None,None,None]*self.write[None]
            t = f[...,None,None]*part.transpose(1,2,0,3,4)[None]
        self.a = t.reshape(1,256,256)

    def maximize(self, stats, eta, eps=.5):
        init,edge,n,m,ng,mg,ll = stats
        c,p = self.c,self.p
        def blend(old,counts):
            return (1-eta)*old+eta*norm(counts+.001)
        self.pi = blend(self.pi,init)
        if self.mode=="dense":
            self.a = blend(self.a,edge)
        else:
            e = edge.reshape(c,p,p,c,p,p)
            if self.mode=="write":
                left = (self.route[:,0,None]*self.kern)[:,None,None,:]
                right = self.route[:,1,None,None,None]*self.write[None]
                ratio = e.sum((4,5))/(left+right)
                k,j = ratio*left,ratio*right
                self.kern = blend(self.kern,k.sum((1,2)))
                self.write = blend(self.write,j.sum(0))
                self.route = blend(self.route,mx.stack([k.sum((1,2,3)),j.sum((1,2,3))],axis=1))
            else:
                self.kern = blend(self.kern,e.sum((1,2,4,5)))
            if self.mode=="independent":
                priv = e.sum((0,3)).reshape(p*p,p*p)
            else:
                priv = mx.stack([e.sum((0,2,5)),e.sum((0,1,4))]).transpose(0,2,1,3)
                if self.mode=="tied":
                    priv = priv.sum(0,keepdims=True)
            self.private = blend(self.private,priv)
        def project(x):
            x = x.reshape(c,p,p,self.v)
            r = (mx.stack([x.sum((0,2)),x.sum((0,1))]) if self.mode=="split"
                 else x.sum(0).reshape(p*p,self.v))
            return x.sum((1,2)),r
        nl,nr = project(n)
        ml,mr = project(m)
        def update(w,o,e):
            return _gis(w,o,e,mx.array(eta/(6 if self.mode=="split" else 5)),mx.array(eps))
        self.l,self.r,self.g = update(self.l,nl,ml),update(self.r,nr,mr),update(self.g,ng,mg)
        self.compile_tables()
        # Six active rows with spread 12 keep all products in normal FP32 range.
        if self.mode=="split":
            self.l,self.r,self.g = [mx.maximum(x,math.exp(-12)) for x in (self.l,self.r,self.g)]
            self.compile_tables()
        if not mx.all(mx.stack([mx.isfinite(ll)]+[
                mx.all(mx.isfinite(x)&(x>0)) for x in (self.pi,self.a,self.b,self.g)])).item():
            raise ArithmeticError("nonfinite update")
