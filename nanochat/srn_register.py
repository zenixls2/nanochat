"""Finite query/register model with an exact joint discrete filter."""
from operator import index
import mlx.core as mx
import numpy as np
from .srn_factor import norm
from .srn_precision import _gis
from .srn_future import Future


FIELDS = ("pi","a","value","key","query","b","g")


def _bank(a,value,query):
    n,r = len(a),len(value)
    i,j = mx.eye(n),mx.eye(r)
    same = j[None,None,:,None,:]
    identity = i[None,:,None,:,None]
    q = query.transpose(2,0,1,3)[...,None,None,:]
    return (q[...,0]*identity*same+q[...,1]*a[None,:,None,:,None]*same+
            q[...,2]*identity*j[:,None,None,None,:]+
            q[...,3]*value[None,None,:,:,None]*same).reshape(r,n*r,n*r)


def _flat(bank):
    return bank.transpose(1,0,2).reshape(len(bank[0]),-1)


def _apply(x,key,flat):
    return ((x@flat).reshape(len(x),key.shape[-1],-1)*key[...,None]).sum(1)


def _gates(g,h,v):
    w = int(v**.5)
    if len(g)==2*w:
        return h//w,w+h%w
    return h//w,w+h%w,2*w+h%(len(g)-2*w)


def _tables(b,g):
    h = mx.arange(len(b[0]))
    i,j,*rest = _gates(g,h,len(h))
    d = g[i]*g[j]
    for k in rest:
        d = d*g[k]
    return d,d@b.T


class RegisterFuture(Future):
    def __init__(self,m):
        self.v,self.last,self._joint = m.v,m.bos,None
        g,z = _tables(m.b,m.g)
        self.u,self.g,self.z = mx.repeat(m.b,m.r,axis=0),g,mx.repeat(z,m.r,axis=1)
        self.key,self.w = m.key,m.pi
        bank = _bank(m.a,m.value,m.query)
        self.forward,self.backward = _flat(bank),_flat(bank.transpose(0,2,1))
        mx.eval(self.u,self.z,self.forward,self.backward)

    def observe(self,token):
        i = self._id(token)
        return self._step(_apply(self.joint()[i:i+1],self.key[i:i+1],self.forward),i)

    def skip(self,count=1):
        n = index(count)
        if n<0:
            raise ValueError("negative gap")
        for _ in range(n):
            self._step(_apply(self.joint(),self.key,self.forward),None)
        return self

    def smooth(self,right):
        b = mx.ones_like(self.z)
        for y in reversed(tuple(right)):
            c = self.u.T*_apply(b,self.key,self.backward)
            if y is None:
                b = self.g@c/self.z
            else:
                i = self._id(y)
                b = self.g[:,i,None]*c[i]/self.z
            b = b/b.max()
            mx.eval(b)
        return norm((self.joint()*_apply(b,self.key,self.backward)).sum(-1))


def moments(params,y,read=None):
    pi,a,value,key,query,b,g = params
    n,r = len(a),len(value)
    ids,h = y[1:],y[:-1]
    d,z = _tables(b,g)
    obs = b.T[ids]*d[h,ids][...,None]/z[h]
    if read is not None:
        weight,retrieved = read
        base = weight*obs
        obs = base+retrieved
    obs = mx.repeat(obs,r,axis=-1)
    bank = _bank(a,value,query)
    fwd,bwd = _flat(bank),_flat(bank.transpose(0,2,1))
    keys = key[ids[:-1]]
    x,p,scale = [],pi,[]
    for i in range(len(ids)):
        raw = p*obs[i]
        scale.append(raw.sum(-1,keepdims=True))
        x.append(raw/scale[-1])
        if i+1<len(ids):
            p = _apply(x[-1],keys[i],fwd)
    beta = mx.ones_like(x[-1])
    gamma,right = [],[]
    for i in reversed(range(len(ids))):
        gamma.append(x[i]*beta)
        if i:
            right.append(beta*obs[i]/scale[i])
            beta = _apply(right[-1],keys[i-1],bwd)
    l = mx.concatenate(x[:-1])
    u = mx.concatenate(right[::-1])
    k = keys.reshape(-1,r)
    ck = k*((l@fwd).reshape(-1,r,n*r)*u[:,None,:]).sum(-1)
    ck = mx.zeros_like(key).at[ids[:-1].flatten()].add(ck)
    mark = ((k.T[:,:,None]*l[None,:,:]).transpose(0,2,1)@u).reshape(r,n,r,n,r)
    same = (mark*mx.eye(r)[None,None,:,None,:]).sum(-1)
    diag = (mark*mx.eye(n)[None,:,None,:,None]).sum(3)
    hold = (same*mx.eye(n)[None,:,None,:]).sum(-1)
    write = (diag*mx.eye(r)[:,None,None,:]).sum(-1)
    move = (same*a[None,:,None,:]).sum(-1)
    read_count = (same*value[None,None,:,:]).sum(-1)
    cq = query*mx.stack([hold,move,write,read_count],-1).transpose(1,2,0,3)
    q = query.transpose(2,0,1,3)
    ca = a*(same*q[...,1,None]).sum((0,2))
    cv = value*(same*q[...,3,None]).sum((0,1))
    post = mx.concatenate(gamma[::-1]).reshape(-1,n,r).sum(-1)
    if read is not None:
        inv = post.reshape(*base.shape)/(base+retrieved)
        memory_scale = inv.sum(-1,keepdims=True)
        post = (inv*base).reshape(-1,n)
    group = mx.zeros_like(z).at[h.flatten()].add(post)/z
    nb = mx.zeros_like(b.T).at[ids.flatten()].add(post).T
    mb = b*(group.T@d)
    mass = mx.ones((ids.size,)) if read is None else post.sum(-1)
    ng = mx.zeros_like(d).at[h.flatten(),ids.flatten()].add(mass)
    mg = d*(group@b)
    def collect(x):
        out = mx.zeros_like(g)
        for row in _gates(g,mx.arange(len(d)),len(d)):
            out = out.at[row].add(x)
        return out
    stats = (gamma[-1].sum(0,keepdims=True),ca,cv,ck,cq,nb,mb,collect(ng),collect(mg),
             mx.log(mx.stack(scale)).sum())
    if read is None:
        return stats
    return stats,memory_scale,mass.reshape(*ids.shape,1)


@mx.compile
def _train(params,y,eta):
    s = moments(params,y)
    new = [(1-eta)*p+eta*norm(c+.001) for p,c in zip(params[:5],s[:5])]
    for p,n,m in ((params[5],s[5],s[6]),(params[6],s[7],s[8])):
        new.append(_gis(p,n,m,eta/4,mx.array(.5)))
    return tuple(new),s[-1]


class Register:
    def __init__(self,v=1024,n=16,r=4,bos=1015):
        assert int(v**.5)**2==v and 0<=bos<v
        self.v,self.n,self.r,self.bos = v,n,r,bos
        rng = np.random.default_rng(64)
        def draw(*dims):
            return norm(mx.array(rng.random(dims,dtype=np.float32)**2+.05))
        self.pi,self.a,self.value = draw(1,n*r),draw(n,n),draw(r,n)
        self.key,self.query = draw(v,r),draw(n,r,r,4)
        self.b,self.g = draw(n,v),mx.ones((3*int(v**.5),v))

    def params(self):
        return tuple(getattr(self,k) for k in FIELDS)

    def future(self,prefix=()):
        return RegisterFuture(self).extend(prefix)

    def train(self,ids,eta):
        if ids.ndim!=2 or ids.shape[1]<2 or ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=self.bos or not 0<eta<=1:
            raise ValueError("invalid training rows or rate")
        y = mx.concatenate([mx.full((1,len(ids)),self.bos),mx.array(ids.T.copy())])
        new,ll = _train(self.params(),y,mx.array(eta,dtype=mx.float32))
        mx.eval(new,ll)
        if not np.isfinite(ll.item()):
            raise ArithmeticError("invalid training likelihood")
        for k,p in zip(FIELDS,new,strict=True):
            setattr(self,k,p)
        return ll.item()

    def predict(self,x):
        if x.ndim!=2 or not x.size or x.dtype.kind not in "iu" or (x[:,0]!=self.bos).any() or x.min()<0 or x.max()>=self.v:
            raise ValueError("expected shifted BOS rows")
        d,z = _tables(self.b,self.g)
        flat = _flat(_bank(self.a,self.value,self.query))
        p,rows = self.pi,[]
        for i,h in enumerate(mx.array(x.T.copy())):
            if i:
                q = norm(p*mx.repeat(self.b.T[h]/prev,self.r,axis=-1))
                p = _apply(q,self.key[h],flat)
            prev = z[h]
            rows.append(((p.reshape(-1,self.n,self.r).sum(-1)/prev)@self.b)*d[h])
        return mx.stack(rows,axis=1)
