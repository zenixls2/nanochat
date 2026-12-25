"""R61 integrity, FP64 reference solves and fixed-batch GEM experiments."""
import itertools
import mlx.core as mx
import numpy as np
from nanochat.srn_precision import Precision,solve,finite_time,tt,_gis
from scripts.srn_factor_checks import verify


def accelerate(net, stats, steps=12, memory=4):
    """Tiny dense diagnostic. Never form this design on the training corpus."""
    h, mass = map(lambda v: np.asarray(v,dtype=float), net.exposure)
    counts = np.concatenate([np.array(stats[2]).reshape(-1,net.v),np.array(stats[4])]).astype(float)
    theta = np.log(np.concatenate([np.array(net.b).reshape(-1,net.v),np.array(net.g)]).astype(float))
    states = np.array(list(itertools.product(range(net.k),repeat=net.f)))
    design = np.zeros((len(h),len(states),len(theta)))
    for f in range(net.f):
        design[:,np.arange(len(states)),states[:,f]+f*net.k] = 1
    for r in net.addresses(h.astype(int)):
        design[np.arange(len(h)),:,r+net.k*net.f] = 1
    design = design.reshape(-1,len(theta))
    mass = mass.ravel()
    def moments(x):
        s = design @ x
        z = np.logaddexp.reduce(s,axis=1)
        p = np.exp(s-z[:,None])
        m = mass[:,None]*p
        return (counts*x).sum()-mass@z, design.T@m, design.T@(m*(1-p))
    def gauge(x):
        return x-x.mean(1,keepdims=True)
    hist = []
    accepted = 0
    for _ in range(steps):
        theta = gauge(theta)
        q,m,fisher = moments(theta)
        base = gauge(theta+np.log((counts+.001)/(m+.001))/(net.f+3))
        qb = moments(base)[0]
        if qb<=q:
            break
        hist = (hist+[(base,base-theta)])[-memory:]
        theta = base
        if len(hist)>1:
            r = np.stack([d.ravel() for _,d in hist])
            dr = r[:-1]-r[-1]
            mat = dr*(fisher.ravel()+1e-8)
            reg = np.eye(len(dr))+1
            w = np.linalg.solve(mat@dr.T+1e-7*reg, -mat@r[-1])
            trial = base+sum(a*(x-base) for a,(x,_) in zip(w,hist[:-1]))
            qa = moments(trial)[0]
            if np.isfinite(qa) and qa>=qb and np.linalg.norm(w)<100:
                theta = trial
                accepted += 1
            else:
                hist = []
        assert moments(theta)[0]>=q
    return moments(theta)[0],accepted


def check():
    verify()
    old = mx.array([[1.,1e-6,.1]])
    n = mx.array([[1e8,0.,1.]])
    m = mx.array([[0.,1e8,1.]])
    out = np.asarray(_gis(old,n,m,mx.array(.2),mx.array(.5)))
    assert out.min()>0 and np.ptp(np.log(out))<=14.00001
    rng = np.random.default_rng(61)
    a = rng.random((3,4,4))
    a /= a.sum(-1,keepdims=True)
    p = np.kron(np.kron(a[0],a[1]),a[2])
    b = rng.random((4,4,4))
    b /= b.sum()
    ref = .5*b.ravel() @ np.linalg.inv(np.eye(64)-.5*p)
    for flag in [True,False]:
        x,err,mode = solve(b,a,spectral=flag)
        tv = abs(x.ravel()-ref).sum()/2
        assert tv <= err+1e-14 and err<=1e-10
        print("restart",mode,"TV",tv,"residual bound",err)
    defective = np.array([[.5,.5,0],[0,.5,.5],[0,0,1.]])
    assert solve(np.array([1.,0,0]),[defective])[2]!="spectral"
    x,depth = finite_time(b,a,4,1e-9)
    # Independent dense time scaling using a small-step Taylor polynomial.
    s = np.eye(64)
    term = s
    for i in range(1,21):
        term = term @ ((p-np.eye(64))*.25)/i
        s = s+term
    tv = abs(x.ravel()-b.ravel()@np.linalg.matrix_power(s,16)).sum()/2
    assert tv<1e-9
    print("ODE depth",depth,"TV",tv)
    low = np.einsum("ia,ja,ka,la->ijkl",*rng.random((4,8,2)))
    for t in [low+rng.random(low.shape)*1e-6,rng.random(low.shape)]:
        t /= t.sum()
        cores,x = tt(t,1e-4)
        print("TT",sum(c.size for c in cores),"/",t.size,"TV",abs(t-x).sum()/2)
        assert x.min()>=0 and abs(x.sum()-1)<1e-12
    net = Precision(9,2,2,8,extra=3)
    net.g = mx.array(rng.uniform(.3,1,net.g.shape).astype("f"))
    y = rng.integers(9,size=(6,5),dtype=np.int32)
    stats = net.expected(y,collect=True)
    x = np.roll(y,1,axis=1)
    x[:,0] = 8
    out = np.array(net.predict(x))
    future = x.copy()
    future[:,3:] = 0
    np.testing.assert_allclose(np.array(net.predict(future))[:,:3],out[:,:3],atol=2e-6)
    np.testing.assert_allclose(out.sum(-1),1,atol=2e-6)
    orig = net.b
    net.b = mx.ones_like(orig)
    assert abs(out-np.array(net.predict(x))).max()>.01
    net.b = orig
    # Independent dense likelihood. Unconstrained marked-edge derivatives
    # count every traversal, including multiple visits within one gap.
    pi,a,b,g = [np.asarray(v,dtype=float) for v in (net.pi,net.a,net.b,net.g)]
    def value():
        p = np.kron(*a)
        d = .5*np.linalg.solve(np.eye(4)-.5*p,p)
        prob = np.kron(*pi)
        u = (b[0,:,None,:]*b[1,None,:,:]).reshape(4,9)
        ll = 0.
        for h,v in zip(x.T,y.T):
            e = u[None]*np.prod([g[r] for r in net.addresses(h)],axis=0)[:,None]
            w = prob*(e/e.sum(-1,keepdims=True))[np.arange(len(h)),:,v]
            ll += np.log(w.sum(-1)).sum()
            prob = (w/w.sum(-1,keepdims=True)) @ d
        return ll
    np.testing.assert_allclose(value(),stats[-1].item(),atol=2e-5)
    np.testing.assert_allclose(value(),np.log(np.take_along_axis(out,y[...,None],-1)).sum(),atol=2e-5)
    for param,moment in [(pi,stats[0]),(a,stats[1]),(b,stats[2]-stats[3]),(g,stats[4]-stats[5])]:
        ref = np.zeros_like(param)
        for j in np.ndindex(param.shape):
            old = param[j]
            param[j] = old*np.exp(1e-5)
            up = value()
            param[j] = old*np.exp(-1e-5)
            ref[j] = (up-value())/2e-5
            param[j] = old
        np.testing.assert_allclose(np.asarray(moment),ref,rtol=2e-5,atol=1e-5)
    print("fixed Q GIS",accelerate(net,stats,memory=1),"Anderson",accelerate(net,stats))
    for _ in range(5):
        prior = lambda: .001*(mx.log(net.a).sum()+mx.log(net.pi).sum()).item()
        before = stats[-1].item()+prior()
        net.maximize(stats)
        next_stats = net.expected(y)
        assert next_stats[-1].item()+prior()>=before-2e-5
        stats = next_stats
    print("PASS R61 causal, intervention, dense prediction, marked edges, emission derivatives, GEM",flush=True)


if __name__=="__main__":
    check()
