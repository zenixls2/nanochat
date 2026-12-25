"""R63. Frozen multi-factor emissions, EM-trained token routing."""
from operator import index
import mlx.core as mx
import numpy as np
from .srn_factor import norm
from .srn_future import Future


def _write(r):
    return (r[0,:,:,None]*r[1,:,None,:]).reshape(len(r[0]),-1)


def _apply(q,m,t,r):
    return m[...,0:1]*q+m[...,1:2]*(q@t)+m[...,2:3]*r*q.sum(-1,keepdims=True)


def _reverse(u,m,t,r):
    return m[...,0:1]*u+m[...,1:2]*(u@t.T)+m[...,2:3]*(r*u).sum(-1,keepdims=True)


class RoutedFuture(Future):
    def __init__(self,model):
        super().__init__(model.base)
        self.m,self.r = model.mix,_write(model.rows)

    def observe(self,token):
        i = self._id(token)
        return self._step(_apply(self.joint()[i:i+1],self.m[i],self.t,self.r[i]),i)

    def skip(self,count=1):
        n = index(count)
        if n<0:
            raise ValueError("negative gap")
        for _ in range(n):
            self._step(_apply(self.joint(),self.m,self.t,self.r),None)
        return self

    def smooth(self,right):
        b = mx.ones_like(self.z)
        for y in reversed(tuple(right)):
            c = self.u.T*_reverse(b,self.m,self.t,self.r)
            if y is None:
                b = self.g@c/self.z
            else:
                i = self._id(y)
                b = self.g[:,i,None]*c[i]/self.z
            b = b/b.max()
            mx.eval(b)
        return norm((self.joint()*_reverse(b,self.m,self.t,self.r)).sum(-1))


class Transport:
    def __init__(self,base,mode="both"):
        if base.f!=2:
            raise ValueError("two factors required")
        self.base,self.bos,self.k = base,base.bos,base.k
        self.op = base.future()
        a,b,c = {"hold":(.1,.9,0.),"write":(0.,.9,.1),"both":(.1,.8,.1)}[mode]
        self.mix = mx.broadcast_to(mx.array([a,b,c]),(base.v,3))
        self.prior = 3*self.mix
        self.rows = mx.ones((2,base.v,base.k))/base.k

    def future(self,prefix=()):
        return RoutedFuture(self).extend(prefix)

    def predict(self,x):
        if x.ndim!=2 or not x.size or x.dtype.kind not in "iu" or (x[:,0]!=self.bos).any() or x.min()<0 or x.max()>=self.base.v:
            raise ValueError("expected shifted rows starting with BOS")
        op = self.op
        p,r,rows = op.w,_write(self.rows),[]
        for i,h in enumerate(mx.array(x.T.copy())):
            if i:
                q = norm(s*op.u.T[h])
                p = _apply(q,self.mix[h],op.t,r[h])
            s = p/op.z[h]
            rows.append((s@op.u)*op.g[h])
        return mx.stack(rows,axis=1)

    def counts(self,y):
        if y.ndim!=2 or y.shape[1]<2 or y.dtype.kind not in "iu" or y.min()<0 or y.max()>=self.base.v:
            raise ValueError("invalid training rows")
        op = self.op
        v = mx.array(y.T.copy())
        h = mx.concatenate([mx.full((1,len(y)),self.bos),v[:-1]])
        e = op.u.T[v]*op.g[h,v][...,None]/op.z[h]
        r,m = _write(self.rows)[v],self.mix[v]
        p,qs,scales = op.w,[],[]
        for i in range(len(v)):
            raw = p*e[i]
            scales.append(raw.sum(-1))
            if i+1<len(v):
                q = norm(raw)
                qs.append(q)
                p = _apply(q,m[i],op.t,r[i])
        u = mx.ones_like(qs[0])
        edges,dests = [],[]
        for i in reversed(range(len(v)-1)):
            u = norm(e[i+1]*u)
            q = qs[i]
            dest = m[i,:,2:3]*r[i]*u
            ut = u@op.t.T
            joint = mx.stack([(q*u).sum(-1)*m[i,:,0],(q*ut).sum(-1)*m[i,:,1],
                              dest.sum(-1)],axis=-1)
            edges.append(norm(joint))
            dests.append(dest/joint.sum(-1,keepdims=True))
            u = m[i,:,0:1]*u+m[i,:,1:2]*ut+dest.sum(-1,keepdims=True)
        ids = v[:-1][::-1]
        g = mx.zeros_like(self.mix).at[ids].add(mx.stack(edges))
        d = mx.stack(dests).reshape(len(ids),len(y),self.k,self.k)
        w = mx.stack([mx.zeros_like(self.rows[0]).at[ids].add(d.sum(axis)) for axis in (-1,-2)])
        return g,w,mx.log(mx.stack(scales)).sum()

    def fit(self,y,batch=64):
        g,w,ll = self.prior,mx.full(self.rows.shape,.05),mx.array(0.)
        for i in range(0,len(y),batch):
            a,b,l = self.counts(y[i:i+batch])
            g,w,ll = g+a,w+b,ll+l
            mx.eval(g,w,ll)
        if not mx.all(mx.stack([mx.isfinite(ll),mx.all(mx.isfinite(g)),mx.all(mx.isfinite(w))])).item():
            raise ArithmeticError("invalid E-step")
        self.mix,self.rows = norm(g),norm(w)
        return ll.item()
