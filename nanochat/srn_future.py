"""Full shifted-token × site predictive state, frozen R61 weights."""
from operator import index
import mlx.core as mx
import numpy as np


class Future:
    def __init__(self, net):
        self.v = net.v
        self.u,self.g,self.z,_,_ = net.tables(np.arange(net.v,dtype=np.int32)[None,:])
        initial = net.restart()
        if initial is None:
            initial = mx.eye(self.u.shape[0])
        self.t = net.move(initial.reshape(-1,*net.shape)).reshape(self.u.shape[0],-1)
        self.w = net.prior().reshape(1,-1)
        self.last = net.bos
        self._joint = None
        mx.eval(self.u,self.g,self.z,self.t,self.w)

    def fork(self):
        # MLX arrays are shared; a step replaces the row, never edits it.
        child = object.__new__(Future)
        child.__dict__ = self.__dict__.copy()
        return child

    def _id(self, token):
        i = index(token)
        if not 0 <= i < self.v:
            raise ValueError("token outside model vocabulary")
        return i

    def joint(self):
        if self._joint is None:
            if self.last is None:
                j = self.u.T*(self.g.T @ (self.w/self.z))
            else:
                j = self.u.T*(self.g[self.last,:,None]*(self.w/self.z[self.last]))
            self._joint = j/j.sum()
        return self._joint

    def next(self):
        return self.joint().sum(1)

    def _step(self, w, token):
        self.w = w/w.sum()
        self.last = token
        self._joint = None
        mx.eval(self.w)  # bound lazy graph size independently of horizon
        return self

    def observe(self, token):
        i = self._id(token)
        if self._joint is not None:
            row = self._joint[i:i+1]
        elif self.last is not None:
            # Common scalar gate cancels for a single known h and v.
            row = (self.w/self.z[self.last])*self.u[:,i]
        else:
            row = (self.g[:,i][None,:] @ (self.w/self.z))*self.u[:,i]
        return self._step((row/row.sum()) @ self.t,i)

    def skip(self, count=1):
        n = index(count)
        if n<0:
            raise ValueError("negative gap")
        for _ in range(n):
            self._step(self.joint() @ self.t,None)
        return self

    def extend(self, evidence):
        for y in evidence:
            self.skip() if y is None else self.observe(y)
        return self

    def horizon(self, k):
        """One-indexed forecast, with no prefix mutation."""
        return self.fork().skip(index(k)-1).next()

    def smooth(self, right):
        """Posterior for the next token given explicit later evidence."""
        b = mx.ones_like(self.z)
        for y in reversed(tuple(right)):
            if y is None:
                b = (self.g @ (self.u.T*(b @ self.t.T)))/self.z
            else:
                i = self._id(y)
                b = self.g[:,i,None]*(self.u[:,i]*(b[i:i+1] @ self.t.T))/self.z
            b = b/b.max()
            mx.eval(b)
        p = (self.joint()*(b @ self.t.T)).sum(-1)
        return p/p.sum()
