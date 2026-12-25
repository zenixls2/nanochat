"""R65: an immutable observed tape and a finite register, with MLX EM."""
import mlx.core as mx
import numpy as np
from .srn_factor import norm
from .srn_precision import _gis
from .srn_register import Register,RegisterFuture,FIELDS as CORE,moments,_apply,_tables,_bank,_flat

FIELDS = CORE+("route","address","content")


def _tape(y,k,v,length,rotate=False):
    a,b = y[:length].T,y[1:length+1].T
    if rotate:
        b = mx.concatenate([b[:,1:],b[:,:1]],axis=1)
    d = norm((k[a]*v[b]).transpose(0,2,1))
    return a,b,d


def _dictionary(b,d,vocab):
    return d@(b[:,:,None]==mx.arange(vocab)).astype(mx.float32)


def expected(params,y,length):
    route,k,v = params[-3:]
    a,b,d = _tape(y,k,v,length)
    h,ids = y[length:-1],y[length+1:]
    q = route[h]
    match = (ids.T[:,:,None]==b[:,None,:]).astype(mx.float32)
    copied = (match@d.transpose(0,2,1)).transpose(1,0,2)*q[:,:,1:]
    start = (length,len(b),1)
    base = mx.concatenate([mx.ones(start),q[:,:,:1]])
    other = mx.concatenate([mx.zeros(start),copied.sum(-1,keepdims=True)])
    stats,inv,mass = moments(params[:-3],y,(base,other))
    resp = copied*inv[length:]
    cq = mx.zeros_like(route).at[h].add(mx.concatenate([mass[length:],resp],axis=-1))
    # Sum posterior weights of equal tape positions without a time x channel x position cube.
    n = d*((q[:,:,1:]*inv[length:]).transpose(1,2,0)@match)
    m = d*resp.sum(0)[:,:,None]
    def credit(table,idx):
        return tuple(mx.zeros_like(table).at[idx].add(x.transpose(0,2,1)) for x in (n,m))
    return (*stats[:-1],cq,*credit(k,a),*credit(v,b),stats[-1])


@mx.compile
def _step(params,y,eta):
    s = expected(params,y,16)
    def blend(p,c):
        return norm((1-eta)*p+eta*norm(c+.001))
    out = [blend(p,c) for p,c in zip(params[:5],s[:5])]
    for j,i in ((5,5),(6,7)):
        out.append(_gis(params[j],s[i],s[i+1],eta/3,mx.array(.5)))
    out.append(blend(params[7],s[9]))
    for j,i in ((8,10),(9,12)):
        out.append(_gis(params[j].T,s[i].T,s[i+1].T,eta/2,mx.array(.01)).T)
    return tuple(out),s[-1]


class EvidenceFuture(RegisterFuture):
    def __init__(self,m,prefix):
        super().__init__(m)
        self.route = None
        self.extend(prefix[:m.length])
        y = mx.array([m.bos,*map(self._id,prefix[:m.length])],dtype=mx.int32)[:,None]
        _,b,d = _tape(y,m.address,m.content,m.length,m.rotate)
        self.dictionary = _dictionary(b,d,m.v)[0]
        self.route = m.route
        self.extend(prefix[m.length:])

    def joint(self):
        if self.route is None:
            return super().joint()
        if self._joint is None:
            if self.last is None:
                base = self.g.T@((self.w/self.z)*self.route[:,:1])
                mem = self.dictionary.T@(self.route[:,1:].T@self.w)
            else:
                h = self.last
                base = self.g[h,:,None]*(self.w/self.z[h])*self.route[h,0]
                mem = (self.route[h,1:]@self.dictionary)[:,None]*self.w
            j = self.u.T*base+mem
            self._joint = j/j.sum()
        return self._joint

    def smooth(self,right):
        b = mx.ones_like(self.z)
        for y in reversed(tuple(right)):
            u = _apply(b,self.key,self.backward)
            if y is None:
                base = (self.g@(self.u.T*u))/self.z
                mem = self.route[:,1:]@(self.dictionary@u)
            else:
                i = self._id(y)
                base = self.g[:,i,None]*(self.u[:,i]*u[i])/self.z
                mem = (self.route[:,1:]@self.dictionary[:,i])[:,None]*u[i]
            b = self.route[:,:1]*base+mem
            b = b/b.max()
            mx.eval(b)
        return norm((self.joint()*_apply(b,self.key,self.backward)).sum(-1))


class Evidence(Register):
    def __init__(self,*args,length=16,channels=11,**kwargs):
        super().__init__(*args,**kwargs)
        self.g = self.g[:2*int(self.v**.5)]
        self.length,self.rotate = length,False
        rng = np.random.default_rng(65)
        def random():
            return mx.array(rng.uniform(.05,1,(self.v,channels)).astype("f"))
        self.address,self.content = random(),random()
        self.route = mx.concatenate([mx.full((self.v,1),.9),.1*norm(random())],axis=1)

    def params(self):
        return tuple(getattr(self,name) for name in FIELDS)

    def future(self,prefix):
        prefix = tuple(prefix)
        if len(prefix)<self.length or any(v is None for v in prefix[:self.length]):
            raise ValueError("full observed evidence prefix required")
        return EvidenceFuture(self,prefix)

    def train(self,ids,eta):
        if self.rotate or self.length!=16 or ids.ndim!=2 or ids.shape[1]<=16 or ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=self.bos or not 0<eta<=1:
            raise ValueError("invalid training rows or rate")
        y = mx.concatenate([mx.full((1,len(ids)),self.bos),mx.array(ids.T.copy())])
        new,ll = _step(self.params(),y,mx.array(eta,dtype=mx.float32))
        mx.eval(new,ll)
        if not np.isfinite(ll.item()):
            raise ArithmeticError("nonfinite likelihood")
        for k,p in zip(FIELDS,new,strict=True):
            setattr(self,k,p)
        return ll.item()

    def predict(self,x):
        if x.ndim!=2 or not x.size or x.dtype.kind not in "iu" or (x[:,0]!=self.bos).any() or x.min()<0 or x.max()>=self.v:
            raise ValueError("expected shifted BOS rows")
        d,z = _tables(self.b,self.g)
        flat = _flat(_bank(self.a,self.value,self.query))
        p,rows = self.pi,[]
        y = mx.array(x.T.copy())
        for i,h in enumerate(y):
            if i:
                like = self.b.T[h]*d[y[i-1],h,None]/prev
                if i>self.length:
                    like = q[:,:1]*like+copy[mx.arange(len(x)),h,None]
                p = _apply(norm(p*mx.repeat(like,self.r,axis=-1)),self.key[h],flat)
            prev = z[h]
            pred = ((p.reshape(-1,self.n,self.r).sum(-1)/prev)@self.b)*d[h]
            if i==self.length:
                _,b,weights = _tape(y,self.address,self.content,self.length,self.rotate)
                table = _dictionary(b,weights,self.v)
            if i>=self.length:
                q = self.route[h]
                copy = (q[:,None,1:]@table)[:,0,:]
                pred = q[:,:1]*pred+copy
            rows.append(pred)
        return mx.stack(rows,axis=1)
