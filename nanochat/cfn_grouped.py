"""R107: eight independent channel groups with fixed inter-layer shuffles."""
import numpy as np
import mlx.core as mx
from .cfn_wide import loss,adam_update


def initial(multi=False):
    if isinstance(multi,FrameOutput):
        from .cfn_frames import untie
        return untie(initial(multi[:128]),multi)
    seed=getattr(multi,"init_seed",107)
    rng=np.random.default_rng(seed)
    def w(i,j,s=1.,groups=()):
        return mx.array(rng.normal(0,s/i**.5,(*groups,i,j)).astype("f"))
    def block(i,j,s=1.):
        return w(i,j,s,(8,))
    rank,width=(48,40) if multi=="compact" else (40,48)
    p=dict(E=w(1024,rank,3.2),Eproj=w(rank,96),gate=w(16,5),gateproj=mx.zeros((5,1024)),
           near=w(5,96,.25),route=w(96,2,.2),out=mx.zeros((8,12,12)),other=mx.zeros((8,12,12)))
    if isinstance(multi,bytes) and len(multi)==256:
        gen=np.random.default_rng(107)
        for key,shape in (("head",(128,96)),("E",(424,48)),("tail",(472,16)),("Eproj",(48,96))):
            scale=48**-.5 if key=="Eproj" else .1
            p[key]=mx.array(gen.normal(0,scale,shape).astype("f"))
    elif isinstance(multi,bytes):
        rng_head=np.random.default_rng(seed)
        p["head"]=mx.array(rng_head.normal(0,.1,(224,96)).astype("f"))
        p["E"]=mx.array(rng_head.normal(0,.1,(800,26)).astype("f"))
        p["Eproj"]=mx.array(rng_head.normal(0,26**-.5,(26,96)).astype("f"))
        if isinstance(multi,HeadDelta):
            p["E"]=p["E"][:,:25]
            p["Eproj"]=p["Eproj"][:25]*(26/25)**.5
            p["delta"]=mx.zeros((224,4))
    for s in "0123":
        p["lag"+s]=block(12,12,.35)
        if getattr(multi,"ring207",False):
            p["ring"+s]=w(48,96)
            p["down"+s]=w(96,96,.28)
        elif getattr(multi,"unit_read",False):
            p["global"+s]=w(96,96)
            p["cross"+s]=w(24,24,.5,(4,))
            p["down"+s]=w(24,24,.28/1.25**.5,(4,))
        elif isinstance(multi,FreeDown):
            p["mix"+s]=w(24,48,groups=(4,))
            p["down"+s]=w(96,96,.28)
        elif isinstance(multi,CoordinateGate):
            p["coord"+s]=w(96,96)
            p["down"+s]=w(48,48,.28,(2,))
        elif isinstance(multi,FourFFN):
            p["glu"+s]=w(24,96,groups=(4,))
            p["down"+s]=w(48,24,.28,(4,))
        elif multi=="silu72":
            p["up"+s]=w(96,72)
            p["down"+s]=w(72,96,.28)
        else:
            p["glu"+s]=block(12,2*width)
            p["down"+s]=block(width,12,.28)
            if isinstance(multi,Rotated):
                p["glu"+s]=p["glu"+s].reshape(8,12,2,48)[...,:47].reshape(8,12,94)
                p["down"+s]=p["down"+s][:,:47]
                p["angle"+s]=mx.zeros((3,8,12))
        if s!="0":
            p["src"+s]=block(12,20,.65)
            p["read"+s]=block(12,12,.22)
            p["clock"+s]=mx.linspace(-4.,1.,16)
    if hasattr(multi,"down_base"):
        for k in multi.down_base:
            p[k]=mx.zeros_like(p[k])
    if getattr(multi,"split_down",False):
        for s in "12":
            p["glu"+s]=p["glu"+s].reshape(8,12,2,48)[...,:32].reshape(8,12,64)
            p["down"+s]=p["down"+s][:,:32]*(48/32)**.5
        for s in "03":
            p["second"+s]=p["down"+s]+mx.zeros_like(p["down"+s])
    if multi=="compact":
        p["byte_bias"]=mx.zeros((256,))
    if multi=="hybrid":
        # Reuse the exact seed-107 draws; match per-entry variance after expansion.
        up=p["glu0"].reshape(8,12,2,48)
        p["glu0"]=up[:,:,:,:30].reshape(8,12,60)
        p["free_up"]=up[:,:,:,30:].reshape(96,36)/8**.5
        down=p["down0"]*(384/258)**.5
        p["down0"]=down[:,:30]
        p["free_down"]=down[:,30:].swapaxes(0,1).reshape(18,96)/8**.5
    if getattr(multi,"chart",False):
        for s in "0123":
            a,v=mx.split(p.pop("glu"+s).reshape(96,96),2,1)
            r=mx.sqrt((v*v).sum(0))*mx.where(v[-1]>0,-1.,1.)
            p["gateup"+s]=a
            p["chart"+s]=v[:-1]/(r-v[-1])*8**.5
            p["down"+s]=p["down"+s]*(r/8**.5)[None,:,None]
            p["couple"+s]=mx.full((2,24),.25)
    return p


class SelectiveDecay(bytes):
    """R133 with write-dependent field retention."""


class ByteEnds(SelectiveDecay):
    """The tokenizer and experiment ID determine the two fixed gathers."""
    def __new__(cls,mask,ends):
        obj=super().__new__(cls,mask)
        obj.ends=ends
        return obj


class PastProduct(SelectiveDecay):
    """Two-lag interaction before the down projection."""


class PastMean(SelectiveDecay):
    """Additive control with identical history."""


class Rotated(SelectiveDecay):
    """Independent rotations of each Walsh output group."""


def turn_groups(w,theta):
    # w: 96 rows by 8 groups of 47 columns. One angle per eight rows.
    w=mx.concatenate([w,(w[...,:1]+w[...,1:2])*(.5**.5)],-1)
    a,b=mx.split(w.reshape(12,4,2,8,48),2,2)
    t=theta.T[:,None,None,:,None]
    c,s=mx.cos(t),mx.sin(t)
    return mx.concatenate([a*c-b*s,a*s+b*c],2).reshape(96,8,48)


class FreeDown(SelectiveDecay):
    """R155: Walsh-conjugated blocks and unconstrained output."""


def conjugate(a):
    # H diag(a) H / 4 has block (i,j) equal to Walsh coefficient i XOR j.
    x,y,z,w=mx.split(a,4,axis=0)
    h=mx.concatenate([x+y+z+w,x-y+z-w,x+y-z-w,x-y-z+w],0)*.25
    i=mx.arange(4)
    blocks=h[i[:,None]^i[None,:]]
    return blocks.reshape(4,4,24,2,24).transpose(0,2,3,1,4).reshape(96,192)


class CoordinateGate(SelectiveDecay):
    """R154: dense gates with coordinate values and two output blocks."""


class CounterRotation(SelectiveDecay):
    """Opposite fixed rotations of head and tail decoder coordinates."""


class HeadDelta(SelectiveDecay):
    """Four independent output directions per frequent token."""


class FourFFN(SelectiveDecay):
    """Four Walsh groups in the FFN, eight in all other maps."""


class Interleave(SelectiveDecay):
    """Permute each Walsh block's hidden dimension independently."""


class FrameOutput(SelectiveDecay):
    """Two masks: direct input rows and independently updated output rows."""


class LagPairs(SelectiveDecay):
    """Pre-mix adjacent input pairs in three 96-wide slices."""


class SamePairs(SelectiveDecay):
    """Matched post-mix bypass control."""


class TailEvidence(SelectiveDecay):
    """R140 with two signed views of each tail output."""


class FixedDecay(bytes):
    """R133 with constant field retention."""


class SparseFFN(bytes):
    """R133 partition, independently trainable regular sparse projections."""


def sparse_map(weights,coords):
    flat=mx.array((96*np.arange(384)[:,None]+coords).astype("i").ravel())
    return mx.zeros((384*96,)).at[flat].add(weights.reshape(-1)).reshape(384,96)


def sparse_edges():
    rng=np.random.Generator(np.random.PCG64(139))
    idx=(np.arange(96)[:,None]+np.arange(12))%96
    for _ in range(4):
        perms=np.array([[rng.permutation(96) for _ in range(3)] for _ in range(4)])
        yield perms.transpose(1,0,2)[:,:,idx].reshape(3,384,12)


class ValueWalsh(bytes):
    """R133 partition with a second Walsh sign on the value projection."""


def expand(p,multi=False,*,dense=False):
    chart="chart0" in p
    if chart:
        p=p.copy()
        for s in "0123":
            t=p["chart"+s]/8**.5
            q=(t*t).sum(0,keepdims=True)
            v=mx.concatenate([2*t,q-1],0)*(8**.5/(1+q))
            p["glu"+s]=mx.concatenate([p["gateup"+s],v],1).reshape(8,12,96)
    product_write=getattr(multi,"product_write",False)
    packed=getattr(multi,"packed",False) and not dense
    down_base=getattr(multi,"down_base",None)
    haar=getattr(multi,"haar",None)
    cascade=getattr(multi,"cascade",None)
    inner=getattr(multi,"inner",None)
    independent=getattr(multi,"independent",False)
    pair191=getattr(multi,"pair191",False)
    mix194=getattr(multi,"mix194",False)
    routes=getattr(multi,"routes",None)
    amplitude=getattr(multi,"amplitude",None)
    quartic=getattr(multi,"quartic",False)
    oct_down=getattr(multi,"oct_down",False)
    donors=getattr(multi,"donors",None)
    origins=getattr(multi,"origins",None)
    shifts=getattr(multi,"shifts",None)
    pairs166=getattr(multi,"pairs166",None)
    delayed=getattr(multi,"delayed",False)
    anchored=getattr(multi,"anchored",False)
    ends=multi.ends if isinstance(multi,ByteEnds) else None
    past="past_product" if isinstance(multi,PastProduct) else "past_mean" if isinstance(multi,PastMean) else None
    counter_rotate=isinstance(multi,CounterRotation)
    head_delta=isinstance(multi,HeadDelta)
    interleave=isinstance(multi,Interleave)
    if interleave:
        r,c,j=np.ogrid[:8,:8,:48]
        idx=mx.array(((j+r*c)%48).astype("i"))[:,None,:,None,:]
        def weave(a):
            return mx.take_along_axis(a.reshape(8,12,8,-1,48),idx,axis=-1).reshape(a.shape)
    frame=multi if isinstance(multi,FrameOutput) else None
    if frame:
        from .cfn_frames import frames,decoder
        multi=SelectiveDecay(frame[:128])
    twist=isinstance(multi,ValueWalsh)
    evidence=isinstance(multi,TailEvidence)
    pairs="lag_pairs" if isinstance(multi,LagPairs) else "same_pairs" if isinstance(multi,SamePairs) else None
    retention=("selective" if isinstance(multi,SelectiveDecay) else
               "fixed" if isinstance(multi,FixedDecay) else None)
    sparse=isinstance(multi,SparseFFN)
    edges=sparse_edges()
    if isinstance(multi,bytes) and len(multi)==256:
        h,m=np.unpackbits(np.frombuffer(multi,np.uint8)).reshape(2,1024)
        assert h.sum()==128 and m.sum()==424 and not (h&m).any()
        order=np.argsort(np.argsort(2-2*h-m,kind="stable"))
        table=mx.concatenate([p["head"],p["E"]@p["Eproj"],
                              p["tail"]@p["Eproj"][:16]*3**.5])
        embedding=table[mx.array(order.astype("i"))]
        multi="walsh"
    elif isinstance(multi,bytes):
        mask=np.unpackbits(np.frombuffer(multi,np.uint8))
        assert len(mask)==1024 and mask.sum()==224
        order=np.argsort(np.r_[np.flatnonzero(mask),np.flatnonzero(1-mask)])
        embedding=mx.concatenate([p["head"],p["E"]@p["Eproj"]])[mx.array(order.astype("i"))]
        multi="walsh"
    else:
        embedding=None
    if multi=="silu72":
        multi="walsh"
    if multi=="pair":
        z=expand(p,"walsh")
        c,j=np.indices((8,48))
        cols=mx.array((48*c+(j+c)%48).astype("i").ravel())
        for s in "0123":
            gate,value=mx.split(z["glu"+s],2,-1)
            z["glu"+s]=mx.concatenate([gate,value[:,cols]],-1)
        return z
    if multi=="hybrid":
        z=expand(p,"walsh")
        a,b=mx.split(z["glu0"],2,-1)
        c,d=mx.split(p["free_up"],2,-1)
        z["glu0"]=mx.concatenate([a,c,b,d],-1)
        z["down0"]=mx.concatenate([z["down0"],p["free_down"]],0)
        return z
    if multi=="signed":
        z=expand(p,"walsh")
        signs=mx.array([[1,1,1],[1,-1,1],[1,1,-1],[1,-1,-1]],mx.float32)
        z["E"]=(z["E"].reshape(256,4,3,32)*signs[None,:,:,None]).reshape(1024,96)
        return z
    if multi in ("bilateral","left"):
        z=expand(p,"walsh")
        z[multi]=mx.array(.25)
        return z
    if multi in ("metal","oct","xor8"):
        layout="plain" if multi=="metal" else multi
        if dense:
            z=expand(p,"walsh")
            if layout!="plain":
                from .cfn_walsh_metal import signs
                r,c=np.indices((8,8))
                d=r^c
                sign=np.array(signs())[d,r] if layout=="oct" else np.array(
                    [[(-1)**((i&j).bit_count()) for j in range(8)] for i in range(8)])
                for k in ("read1","read2","read3"):
                    blocks=p[k][mx.array(d.astype("i"))]*mx.array((sign/np.sqrt(8)).astype("f"))[:,:,None,None]
                    z[k]=blocks.swapaxes(1,2).reshape(96,96)
            return z
        from .cfn_walsh_metal import expand_fast
        z=expand_fast(p,layout)
        z["decoder"]=p["E"]
        for k in ("out","other"):
            z[k]=z[k]@p["Eproj"].T
        return z
    # Assemble block diagonals once per update; residual coordinates stay fixed.
    def diag(a):
        g,i,j=a.shape
        if multi in ("cyclic","lift","heads","local","walsh","compact"):
            delta=np.arange(g)[None,:]-np.arange(g)[:,None]
            signs=np.where(delta<0,-1.,1.).astype("f")
            if multi in ("walsh","compact"):
                signs=np.array([[(-1)**((r&c).bit_count()) for c in range(g)]
                                for r in range(g)],dtype="f")
            sign=mx.array(signs/np.float32(g**.5))
            blocks=a[mx.array((delta%g).astype("i"))]*sign[:,:,None,None]
            return blocks.swapaxes(1,2).reshape(g*i,g*j)
        return (a[:,:,None,:]*mx.eye(g)[:,None,:,None]).reshape(g*i,g*j)
    def shuffle(a,n):
        for _ in range(n):
            a=a.reshape(8,12,-1).swapaxes(0,1).reshape(96,-1)
        return a
    z=dict(E=p["E"]@p["Eproj"] if embedding is None else embedding,gate=p["gate"]@p["gateproj"],near=p["near"],
           route=p["route"],out=diag(p["out"]),other=diag(p["other"]))
    if multi=="compact":
        z["gate"]=z["gate"]+mx.pad(p["byte_bias"],[(0,768)])
        if not dense:
            z["decoder"]=p["E"]
            for key in ("out","other"):
                z[key]=z[key]@p["Eproj"].T
    if multi=="local":
        z["local_gate"]=p["gate"]
        z["gate"]=p["gateproj"]
    if multi is True or multi=="lift":
        e=z["E"]
        sq=e*e
        mean=sq.mean(0)
        z["decoder"]=e+.15*(sq-mean)*mx.rsqrt(mean+1e-6)
    if multi is True:
        h=np.array([[1]],dtype="f")
        for _ in range(3):
            h=np.block([[h,h],[h,-h]])
        rotate=mx.array(np.kron(h,np.eye(12,dtype="f"))*(8**-.5))
    for i,s in enumerate("0123"):
        z["lag"+s]=shuffle(diag(p["lag"+s]),i)
        if "ring"+s in p:
            r,c=np.indices((96,96))
            lag=(r-c-1)%96
            ids=mx.array(np.where(lag<48,lag*96+c,4608).astype("i"))
            gate=mx.pad(p["ring"+s].reshape(-1),[(0,1)])[ids]
            z["glu"+s]=mx.concatenate([gate,mx.eye(96)],1)
            z["down"+s]=p["down"+s]
        elif "global"+s in p:
            # Rows are inputs, columns hidden units. Reuse each diagonal
            # coefficient for the corresponding input in the next group.
            r,c=np.indices((96,96))
            same=r//24==c//24
            index=24*c+r%24
            def gather(a,mask):
                ids=mx.array(np.where(mask,index,2304).astype("i"))
                return mx.pad(a.reshape(-1),[(0,1)])[ids]
            value=mx.eye(96)+gather(p["cross"+s],(same&(r!=c))|(r==(c+24)%96))
            z["glu"+s]=mx.concatenate([p["global"+s],value],1)
            z["down"+s]=gather(p["down"+s],same).T
        elif pair191:
            a,b=np.indices((8,8)).reshape(2,-1).repeat(6,axis=1)
            def coords(g):
                return g[:,None]*12+np.arange(12)
            gate,value=mx.split(p["glu"+s],2,-1)
            z["glu"+s]=mx.concatenate([sparse_map(w.swapaxes(1,2),coords(g)).T
                                       for w,g in ((gate,a),(value,b))],1)
            h=np.array([[(-1)**((r&c).bit_count()) for c in range(8)] for r in range(8)])
            if mix194:
                mix=mx.array((h[:,b]/np.sqrt(8)).astype("f"))
                mixed_value=(mix[:,None,:]*value.transpose(1,0,2).reshape(1,12,384)).reshape(96,384)
                z["glu"+s]=mx.concatenate([z["glu"+s][:,:384],mixed_value],1)
            signs=mx.array((h[(a+b)%8]/np.sqrt(8)).astype("f"))
            z["down"+s]=(p["down"+s].reshape(384,1,12)*signs[:,:,None]).reshape(384,96)
        elif sparse:
            coords=next(edges)
            gate,value=mx.split(p["glu"+s],2,-1)
            z["glu"+s]=mx.concatenate([sparse_map(w,coords[j]).T
                                       for j,w in enumerate((gate,value))],1)
            z["down"+s]=sparse_map(p["down"+s],coords[2])
        elif "angle"+s in p:
            angles=p["angle"+s]
            raw=diag(p["glu"+s]).reshape(96,8,2,47)
            up=mx.concatenate([turn_groups(raw[:,:,j],angles[j]) for j in range(2)],1)
            z["glu"+s]=shuffle(up.reshape(96,768),i)
            back=diag(p["down"+s]).T.reshape(96,8,47)
            z["down"+s]=turn_groups(back,angles[2]).reshape(96,384).T
        elif "mix"+s in p:
            z["glu"+s]=shuffle(conjugate(p["mix"+s]),i)
            z["down"+s]=p["down"+s]
        elif "coord"+s in p:
            z["coord"+s],z["down"+s]=p["coord"+s],p["down"+s]
        elif "up"+s in p:
            z["up"+s],z["down"+s]=p["up"+s],p["down"+s]
        else:
            upcoef,backcoef=p["glu"+s],p["down"+s]
            if donors is not None:
                gate,value=mx.split(upcoef,2,-1)
                donor=backcoef if s=="2" else value
                diff=donor.reshape(576,8)[:,:1]-donors[s]
                moved=mx.pad(diff,[(0,0),(0,7)])
                fixed=mx.concatenate([donors[s],donor.reshape(576,8)[:,1:]],1).reshape(donor.shape)
                if s=="2":
                    backcoef=fixed
                else:
                    upcoef=mx.concatenate([gate,fixed],-1)
            up=diag(upcoef).reshape(96,p["glu"+s].shape[0],2,-1)
            if donors is not None and s=="2":
                delta=diag(moved.reshape(8,12,48)).reshape(96,8,48)
                sign=mx.array([1.]*4+[-1.]*4)[None,:,None]
                up=mx.stack([up[:,:,0]+delta*sign,up[:,:,1]],2)
            if interleave:
                up=weave(up)
            if twist:
                signs=np.array([[(-1)**((r%12&c).bit_count()) for c in range(8)]
                                for r in range(96)],dtype="f")
                up=up*mx.array(np.stack([np.ones_like(signs),signs],2))[...,None]
            up=up.swapaxes(1,2).reshape(96,-1)
            z["glu"+s]=shuffle(rotate@up if multi is True else up,i)
            z["down"+s]=mx.array(frames()[i].astype("f")) if frame else diag(backcoef)
            if down_base is not None:
                if haar is not None:
                    update=(backcoef.reshape(384,1,12)@haar[i]).reshape(384,96)
                elif independent:
                    r=np.arange(384)[:,None]
                    cols=12*((2*(r//48)+r%48)%8)+np.arange(12)
                    update=sparse_map(backcoef,cols)
                else:
                    update=z["down"+s]
                z["down"+s]=diag(down_base["down"+s])+update
            if donors is not None and s!="2":
                delta=diag(moved.reshape(8,48,12))
                z["down"+s]=z["down"+s]+mx.concatenate([delta[:,:48],-delta[:,48:]],1)
            if "second"+s in p:
                z["down"+s]=mx.concatenate([z["down"+s][:,:48],diag(p["second"+s])[:,48:]],1)
            if origins is not None:
                a=origins["down"+s]
                sigma=.28/48**.5
                t=(p["down"+s]-a)/sigma
                center=a+sigma*mx.arcsinh(t)
                bend=sigma*t*t/(1+mx.sqrt(1+t*t))
                z["down"+s]=mx.concatenate([diag(center+bend)[:,:48],diag(center-bend)[:,48:]],1)
            if interleave:
                z["down"+s]=weave(z["down"+s].T).T
        if i:
            src=diag(p["src"+s]).reshape(96,8,20)
            z["src"+s]=shuffle(mx.concatenate([a.reshape(96,-1)
                for a in mx.split(src,[2,4,6,8],-1)],-1),i)
            z["read"+s]=diag(p["read"+s])
            z["clock"+s]=p["clock"+s].reshape(4,4) if multi in (True,"heads") else p["clock"+s]
    if frame:
        z["decoder"]=decoder(embedding,p["emit"],frame)
    if pairs166 is not None:
        i,j=pairs166.T
        mate=np.arange(1024,dtype="i")
        mate[i],mate[j]=j,i
        c=1-745/(16*pairs166.size)
        a=np.ones(1024,"f")
        b=np.zeros(1024,"f")
        a[i]=a[j]=c
        b[i],b[j]=-np.sqrt(1-c*c),np.sqrt(1-c*c)
        z["decoder"]=embedding
        z["E"]=mx.array(a[:,None])*embedding+mx.array(b[:,None])*embedding[mx.array(mate)]
    elif ends is not None:
        first,last=ends
        z["decoder"]=embedding
        z["E"]=embedding+.25*(embedding[mx.array(first)]-embedding[mx.array(last)])
        if shifts is not None:
            tail=p["E"][:,:24]@p["Eproj"][:24]
            cols=(np.arange(96)[None,:]-shifts[:,None])%96
            tail=mx.take_along_axis(tail,mx.array(cols.astype("i")),axis=1)
            z["decoder"]=mx.concatenate([p["head"],tail])[mx.array(order.astype("i"))]
    if counter_rotate:
        sign=mx.array((2*mask.astype("f")-1)[:,None])
        a,b=embedding[:,::2],embedding[:,1::2]
        z["decoder"]=mx.stack([63*a-16*sign*b,63*b+16*sign*a],-1).reshape(1024,96)/65
    if head_delta:
        basis=np.cos(np.pi/96*np.arange(1,5)[:,None]*(np.arange(96)+.5))/np.sqrt(48)
        change=p["delta"]@mx.array(basis.astype("f"))
        z["decoder"]=embedding+mx.pad(change,[(0,800),(0,0)])[mx.array(order.astype("i"))]
    if past:
        z[past]=mx.array(.25)
    if retention:
        z[retention]=mx.array(1.)
    if delayed:
        z["delayed"]=mx.array(1.)
    if anchored:
        z["anchor"]=mx.concatenate([mx.zeros((384,)),mx.full((384,),.125)])
    if routes is not None:
        z["routes"]=routes
    if amplitude:
        z[amplitude]=mx.array(0.19634954084936207)
    if cascade is not None:
        z["cascade"]=mx.array(cascade)
        if chart:
            for s in "0123":
                z["couple"+s]=p["couple"+s]
        if product_write:
            z["product_write"]=mx.array(.25)
        if packed:
            from .cfn_walsh_metal import mapping
            assert inner is None
            z["packed"]=mx.array(1)
            for s in "0123":
                z["glu"+s]=mapping(12,96,int(s),"splitup")(p["glu"+s])
                z["down"+s]=mapping(48,12,0,"splitdown")(p["down"+s])
        if inner is not None:
            z["inner"]=mx.array(inner)
    if quartic:
        z["quartic"]=mx.array(1/16)
    if oct_down:
        from .cfn_walsh_metal import mapping,signs
        if dense:
            r,c=np.indices((8,8))
            factor=np.array(signs())[r^c,r]/np.sqrt(8)
            blocks=p["down0"][mx.array((r^c).astype("i"))]*mx.array(factor.astype("f"))[:,:,None,None]
            z["down0"]=blocks.swapaxes(1,2).reshape(384,96)
        else:
            z["down0"]=mapping(48,12,0,"oct")(p["down0"])
    if pairs:
        z[pairs]=mx.array(.5)
    if evidence:
        z["tail_mask"]=mx.array((1-mask).astype("f"))
    return z


def objective(p,x,y,multi=False):
    return loss(expand(p,multi),x,y)


def rate(lr,cool):
    if cool=="higher":
        return .38*lr*(.3+70*lr)
    if cool=="lower":
        return .28*lr*(.3+70*lr)
    return .32*lr*(.3+70*lr) if cool else .5*lr


def decay(params,updated,lr):
    return {k:v-.1*lr*params[k] if v.ndim>=2 else v for k,v in updated.items()}


class Grouped:
    def __init__(self,multi=False,cool=False,adamw=False):
        self.multi=multi
        self.cool=cool
        self.adamw=adamw
        self.params=initial(multi)
        self.m={k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v=self.m.copy()

    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            l,g=mx.value_and_grad(lambda w:objective(w,x,y,self.multi))(p)
            eta=rate(lr,self.cool)
            new,first,second=adam_update(p,m,v,g,eta,c1,c2)
            if self.adamw:
                new=decay(p,new,eta)
            return l,new,first,second
        return step
