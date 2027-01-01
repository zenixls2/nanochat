"""R107 fixed 48k language endpoint. Independent FP64 grouped reference."""
import sys
from pathlib import Path
import torch
import numpy as np
import mlx.core as mx
from scripts.cfn105_train import shared,train,score,shifted,compare,predict
from nanochat.cfn_grouped import Grouped,initial,expand,objective


from nanochat.cfn_grouped import ValueWalsh,SparseFFN,sparse_edges,sparse_map,SelectiveDecay,FixedDecay,TailEvidence
from nanochat.cfn_grouped import LagPairs,SamePairs,FrameOutput,Interleave,FourFFN,HeadDelta,CounterRotation,CoordinateGate


def sparse_reference(p):
    rng=np.random.default_rng(139)
    out={}
    for s in "0123":
        mats=np.zeros((3,384,96))
        weights=np.stack([w.reshape(384,12) for w in
                          (*np.split(p["glu"+s],2,-1),p["down"+s])])
        for group in range(4):
            for j in range(3):
                perm=rng.permutation(96)
                for i in range(96):
                    row=group*96+i
                    mats[j,row,np.roll(perm,-i)[:12]]=weights[j,row]
        out["glu"+s]=mats[:2].reshape(768,96).T
        out["down"+s]=mats[2]
    return out


def basis(mode):
    # Independent Cayley-Dickson reference, basis vectors stored as rows.
    def product(a,b):
        if len(a)==1:
            return a*b
        def conj(v):
            return np.r_[v[0],-v[1:]]
        x,y=np.split(a,2)
        u,v=np.split(b,2)
        return np.r_[product(x,u)-product(conj(v),y),product(v,x)+product(y,conj(u))]
    eye=np.eye(8)
    if mode=="oct":
        return np.array([[product(a,b) for b in eye] for a in eye])
    h=np.ones((1,1))
    for _ in range(3):
        h=np.block([[h,h],[h,-h]])
    return np.array([eye[np.arange(8)^d]*h for d in range(8)])


from nanochat.cfn_grouped import FreeDown,conjugate,Rotated,turn_groups
from nanochat.cfn_grouped import PastProduct,PastMean,ByteEnds


def gf_routes():
    # Powers of the primitive element z modulo z^3+z+1.
    powers=[1,2,4,3,6,7,5]
    def product(a,b):
        return powers[(powers.index(a)+powers.index(b))%7] if a and b else 0
    return mx.array([[i^product(r,i//48) for i in range(384)] for r in range(8)])


def oracle(params,x,multi=False,features=None,inputs=None):
    condition=multi
    if isinstance(multi,bytes) or multi in ("bilateral","left","signed","hybrid","pair","silu72"):
        multi="walsh"
    if multi in ("oct","xor8"):
        matrices=basis(multi)
    p={k:np.asarray(v,dtype=np.float64) for k,v in params.items()}
    if getattr(condition,"chart",False):
        for s in "0123":
            t=p["chart"+s].T/np.sqrt(8.)
            d=2/(1+np.linalg.norm(t,axis=1)**2)
            v=np.column_stack([t*d[:,None],1-d]).T*np.sqrt(8.)
            p["glu"+s]=np.hstack([p["gateup"+s],v]).reshape(8,12,96)
    exchange={}
    if hasattr(condition,"donors"):
        for s in "0123":
            donor,recipient=("down"+s,"glu"+s) if s=="2" else ("glu"+s,"down"+s)
            src=p[donor] if s=="2" else p[donor][:,:,48:]
            delta=np.zeros_like(p[recipient])
            dst=delta[:,:,:48] if s=="2" else delta
            origin=np.asarray(condition.donors[s]).ravel()
            dst.flat[::8]=src.flat[::8]-origin
            src.flat[::8]=origin
            exchange[recipient]=delta
    sparse=sparse_reference(p) if isinstance(condition,SparseFFN) else {}
    def soft(a):
        e=np.exp(a-a.max(-1,keepdims=True))
        return e/e.sum(-1,keepdims=True)
    def sig(a):
        return 1/(1+np.exp(-a))
    def norm(a):
        return a/np.sqrt((a*a).mean(-1,keepdims=True)+1e-5)
    def mul(a,k,n=0):
        if k=="down0" and getattr(condition,"oct_down",False):
            return np.einsum("btri,drc,dij->btcj",a.reshape(*a.shape[:2],8,48),
                             basis("oct"),p[k],optimize=True)/np.sqrt(8)
        if isinstance(condition,FrameOutput) and k.startswith("down"):
            from nanochat.cfn_frames import frames
            return a.reshape(*a.shape[:2],384)@frames()[int(k[-1])]
        if k in sparse:
            v=a.reshape(*a.shape[:2],-1)@sparse[k]
            if k.startswith("glu"):
                v=v.reshape(*a.shape[:2],2,8,48).swapaxes(2,3)
            return v.reshape(*a.shape[:2],8,-1)
        if multi=="dense131":
            return a@p[k]
        for _ in range(n):
            a=a.reshape(*a.shape[:2],12,8).swapaxes(-1,-2)
        if multi in ("oct","xor8") and k.startswith("read"):
            return np.einsum("btri,drc,dij->btcj",a.reshape(*a.shape[:2],8,12),
                             matrices,p[k],optimize=True)/np.sqrt(8)
        if multi in ("walsh","compact","metal","oct","xor8"):
            h=np.ones((1,1))
            for _ in range(3):
                h=np.block([[h,h],[h,-h]])
            if isinstance(condition,FourFFN) and k.startswith(("glu","down")):
                blocks=a.reshape(*a.shape[:2],4,-1)
                return np.stack([sum((blocks[:,:,r]@p[k][(c-r)%4])*h[r,c]
                                     for r in range(4)) for c in range(4)],2)/2
            groups=a.reshape(*a.shape[:2],8,-1)
            if hasattr(condition,"down_base") and k.startswith("down"):
                start=np.asarray(condition.down_base[k],dtype=float)
                base=start if condition.independent or hasattr(condition,"haar") else start+p[k]
                result=np.stack([sum(h[r,c]*(groups[:,:,r]@base[(c-r)%8])
                                     for r in range(8)) for c in range(8)],2)/np.sqrt(8)
                if hasattr(condition,"haar"):
                    qt=np.asarray(condition.haar[int(k[-1])],dtype=float).reshape(8,48,12,96)
                    extra=np.einsum("btgj,gjd,gjdo->bto",groups,p[k],qt,optimize=True)
                    result+=extra.reshape(result.shape)
                elif condition.independent:
                    for r in range(8):
                        for c in range(8):
                            take=slice((c-2*r)%8,None,8)
                            result[:,:,c]+=groups[:,:,r,take]@p[k][r,take]
                return result
            if k in exchange:
                return np.stack([sum(h[r,c]*(groups[:,:,r]@
                    (p[k][(c-r)%8]+(1 if c<4 else -1)*exchange[k][(c-r)%8]))
                    for r in range(8)) for c in range(8)],2)/np.sqrt(8)
            if hasattr(condition,"origins") and k.startswith("down"):
                start=np.asarray(condition.origins[k],dtype=float)
                std=.28/np.sqrt(48)
                t0=(p[k]-start)/std
                base=start+std*np.arcsinh(t0)
                curve=std*(np.hypot(1,t0)-1)
                return np.stack([sum(h[r,c]*(groups[:,:,r]@
                    (base+curve if c<4 else base-curve)[(c-r)%8]) for r in range(8))
                    for c in range(8)],axis=2)/np.sqrt(8)
            if getattr(condition,"split_down",False) and k in ("down0","down3"):
                return np.stack([sum(h[r,c]*(groups[:,:,r]@
                    p[k if c<4 else "second"+k[-1]][(c-r)%8]) for r in range(8))
                    for c in range(8)],axis=2)/np.sqrt(8)
            if isinstance(condition,Rotated) and k.startswith(("glu","down")):
                up=k.startswith("glu")
                pieces=[]
                for c in range(8):
                    w=np.vstack([h[r,c]*(p[k][(c-r)%8] if up else p[k][(r-c)%8].T)
                                 for r in range(8)])/np.sqrt(8)
                    parts=[]
                    for j,v in enumerate(np.split(w,2 if up else 1,axis=1)):
                        t=p["angle"+k[-1]][j if up else 2,c].repeat(4)
                        u=(v[::2]+1j*v[1::2])*np.exp(1j*t[:,None])
                        v=np.stack([u.real,u.imag],1).reshape(96,47)
                        parts.append(np.column_stack([v,(v[:,0]+v[:,1])/np.sqrt(2)]))
                    pieces.append(np.hstack(parts))
                mat=np.hstack(pieces)
                return (a.reshape(*a.shape[:2],-1)@(mat if up else mat.T)).reshape(*a.shape[:2],8,-1)
            if isinstance(condition,Interleave) and k.startswith(("glu","down")):
                mat=np.empty((96,8,2 if k.startswith("glu") else 1,48))
                for r in range(8):
                    for c in range(8):
                        w=p[k][(c-r)%8] if k.startswith("glu") else p[k][(r-c)%8].T
                        mat[12*r:12*r+12,c]=h[r,c]*np.roll(w.reshape(12,-1,48),-r*c,-1)
                mat=mat.reshape(96,-1)/np.sqrt(8)
                out=groups.reshape(*a.shape[:2],-1)@(mat if k.startswith("glu") else mat.T)
                return out.reshape(*a.shape[:2],8,-1)
            if isinstance(condition,ValueWalsh) and k.startswith("glu"):
                out=[]
                for c in range(8):
                    v=sum(groups[:,:,r]@p[k][(c-r)%8][:,:48]*h[r,c] for r in range(8))
                    u=sum((groups[:,:,r]*h[np.arange(12)%8,c])@p[k][(c-r)%8][:,48:]*h[r,c]
                          for r in range(8))
                    out.append(np.concatenate([v,u],-1))
                return np.stack(out,2)/np.sqrt(8)
            return sum((np.roll(groups,r,axis=2)@p[k][r])*
                       h[(np.arange(8)-r)%8,np.arange(8)][:,None]
                       for r in range(8))/np.sqrt(8)
        if multi in ("cyclic","lift","heads","local"):
            xg=a.reshape(*a.shape[:2],8,-1)
            extended=np.concatenate([-xg,xg],axis=2)
            return sum(extended[:,:,8-r:16-r]@p[k][r] for r in range(8))/np.sqrt(8)
        if multi and k.startswith("glu"):
            h=np.array([[(-1)**((i&j).bit_count()) for j in range(8)] for i in range(8)])
            a=(h@a.reshape(*a.shape[:2],8,12))/np.sqrt(8)
        return np.einsum("btgi,gij->btgj",a.reshape(*a.shape[:2],8,-1),p[k])
    def lag(a):
        return np.roll(a,1,1)*(np.arange(a.shape[1])>0)[None,:,None]
    e=p["E"] if multi=="dense131" else p["E"]@p["Eproj"]
    if isinstance(condition,FrameOutput):
        mask,chosen=np.unpackbits(np.frombuffer(condition,np.uint8)).reshape(2,1024).astype(bool)
        table=np.empty((1024,96))
        table[mask],table[~mask]=p["head"],e
        e=table
        p["decoder"]=e.copy()
        p["decoder"][chosen]=p["emit"]
    elif isinstance(condition,bytes) and len(condition)==256:
        head,mid=np.unpackbits(np.frombuffer(condition,np.uint8)).reshape(2,-1).astype(bool)
        table=np.empty((1024,96))
        table[head],table[mid]=p["head"],e
        table[~(head|mid)]=(p["tail"]*np.sqrt(3))@p["Eproj"][:16]
        e=table
    elif isinstance(condition,bytes):
        mask=np.unpackbits(np.frombuffer(condition,np.uint8)).astype(bool)
        table=np.empty((1024,96))
        table[mask],table[~mask]=p["head"],e
        e=table
    if condition=="signed":
        e[1::2,32:64]*=-1
        e[np.arange(len(e))&2!=0,64:]*=-1
    h=e[x]
    if hasattr(condition,"pairs166"):
        i,j=condition.pairs166.T
        angle=np.arccos(1-745/(16*1014))
        zz=(e[i]+1j*e[j])*np.exp(1j*angle)
        rotated=e.copy()
        rotated[i],rotated[j]=zz.real,zz.imag
        h=rotated[x]
    elif isinstance(condition,ByteEnds):
        first,last=condition.ends
        h=h+(e[first[x]]-e[last[x]])/4
    b,t,d=h.shape
    for i,s in enumerate("0123"):
        u=norm(h)
        h=h+mul(lag(u),"lag"+s,i).reshape(b,t,d)
        if i==0:
            for j in range(5):
                h[:,6-j:]+=u[:,:t-6+j]*p["near"][j]
        else:
            cuts=[16,32,48,64] if multi=="dense131" else [2,4,6,8]
            q,k,dt,o,v=[a.reshape(b,t,-1) for a in np.split(mul(u,"src"+s,i),cuts,-1)]
            chunks=[]
            for qq,kk,delta,off,val,bias in zip(*[np.split(a,4 if multi in (True,"heads") else 1,-1)
                    for a in (q,k,dt,o,v,p["clock"+s])]):
                kk=sig(kk)
                if isinstance(condition,(SelectiveDecay,FixedDecay)):
                    rate=np.exp(-.5*kk**4) if isinstance(condition,SelectiveDecay) else np.full_like(kk,np.exp(-1/32))
                    angle=3.12*sig(delta+bias)
                    state=np.zeros((b,16,96),complex)
                    energy=np.zeros((b,16))
                    rows=[]
                    for j in range(t):
                        rot=np.exp(1j*angle[:,j])
                        delayed=getattr(condition,"delayed",False)
                        mag=(kk[:,j-1] if j else np.zeros_like(kk[:,0])) if delayed else kk[:,j]
                        key=mag*rot if delayed else mag
                        state=state*(rate[:,j]*rot)[...,None]+key[...,None]*val[:,j,None,:]
                        energy=energy*rate[:,j]**2+mag**2
                        w=soft(qq[:,j])*np.exp(1j*3.14159265*np.tanh(off[:,j]))/np.sqrt(1+energy)
                        rows.append((state*w[...,None]).real.sum(1))
                    chunks.append(np.stack(rows,1))
                    continue
                qq=soft(qq)/np.sqrt(1+np.cumsum(kk*kk,1))
                theta=np.cumsum(3.12*sig(delta+bias),1)
                phi=theta+3.14159265*np.tanh(off)
                kernel=np.tril((qq[:,:,None]*kk[:,None]*np.cos(phi[:,:,None]-theta[:,None])).sum(-1))
                chunks.append(kernel@val)
            z=np.concatenate(chunks,-1)
            if condition in ("bilateral","left"):
                z*=1+.25*lag(np.tanh(u))
                b_gate=1+.25*np.tanh(u)
                if condition=="left":
                    z*=b_gate
            readout=mul(z,"read"+s).reshape(b,t,d)
            if condition=="bilateral":
                readout*=b_gate
            h=h+readout
        before=norm(h)
        if inputs is not None:
            inputs.append(before.copy())
        if getattr(condition,"pair191",False):
            mix=np.zeros((b,t,8,12))
            values=before.reshape(b,t,8,12)
            if getattr(condition,"mix194",False):
                for stride in (1,2,4):
                    pairs=values.reshape(b,t,-1,2,stride,12)
                    one,two=pairs[:,:,:,0],pairs[:,:,:,1]
                    values=np.stack([one+two,one-two],3).reshape(b,t,8,12)
                values=values/np.sqrt(8)
            for r,u in enumerate(np.split(before,8,-1)):
                for c,v in enumerate(np.split(values.reshape(b,t,96),8,-1)):
                    idx=slice(6*c,6*c+6)
                    g=u@p["glu"+s][r,:,idx]
                    val=v@p["glu"+s][r,:,48+idx.start:48+idx.stop]
                    mix[:,:,(r+c)%8]+=(g*sig(g)*val)@p["down"+s][r,idx]
            for stride in (1,2,4):
                pairs=mix.reshape(b,t,-1,2,stride,12)
                one,two=pairs[:,:,:,0],pairs[:,:,:,1]
                mix=np.stack([one+two,one-two],3).reshape(b,t,8,12)
            h=h+mix.reshape(b,t,96)/np.sqrt(8)
            if i==0:
                local=norm(h)
            continue
        if "ring"+s in p:
            a=sum(np.roll(before,-j,-1)*w for j,w in enumerate(p["ring"+s],1))
            h=h+(before*a*sig(a))@p["down"+s]
            if i==0:
                local=norm(h)
            continue
        if "global"+s in p:
            a=before@p["global"+s]
            chunks=np.split(before,4,-1)
            updates=[]
            for j,(part,w,down_block,g) in enumerate(zip(chunks,p["cross"+s],p["down"+s],np.split(a,4,-1))):
                diag=np.diag(w)
                value=part+part@(w-np.diag(diag)).T+chunks[(j+1)%4]*diag
                updates.append((value*g*sig(g))@down_block)
            h=h+np.concatenate(updates,-1)
            if i==0:
                local=norm(h)
            continue
        if isinstance(condition,FreeDown):
            for _ in range(i):
                before=before.reshape(b,t,12,8).swapaxes(-1,-2).reshape(b,t,96)
            basis4=np.kron(np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2,np.eye(24))
            parts=np.split(before@basis4,4,-1)
            mixed=np.stack([v@m for v,m in zip(parts,p["mix"+s])],-2)
            a,c=[v.reshape(b,t,96)@basis4.T for v in np.split(mixed,2,-1)]
            hidden=a*sig(a)*c
            if features is not None:
                features.append(hidden)
            h=h+hidden@p["down"+s]
            if i==0:
                local=norm(h)
            continue
        if isinstance(condition,CoordinateGate):
            a=before@p["coord"+s]
            v=before*a*sig(a)
            h=h+np.concatenate([side@w for side,w in zip(np.split(v,2,-1),p["down"+s])],-1)
            if i==0:
                local=norm(h)
            continue
        if condition=="silu72":
            a=before@p["up"+s]
            h=h+(a*sig(a))@p["down"+s]
            if i==0:
                local=norm(h)
            continue
        a,c=np.split(mul(before,"glu"+s,i),2,-1)
        if i==0 and hasattr(condition,"routes"):
            from scripts.cfn172 import mul as field_mul
            rid=(before[:,:,:3]>=0).astype(int)@np.array([1,2,4])
            idx=np.array([[[j^field_mul(r,g) for j in range(48)] for g in range(8)] for r in range(8)])
            a,c=(np.take_along_axis(v,idx[rid],axis=-1) for v in (a,c))
        if getattr(condition,"anchored",False):
            c=c+1/8
        if isinstance(condition,(LagPairs,SamePairs)):
            a,c=a.copy(),c.copy()
            for slot in range(6):
                dst=(a,c)[slot%2]
                shift=slot if isinstance(condition,LagPairs) else 0
                src=u if isinstance(condition,LagPairs) else before
                if shift<t:
                    j=2*(slot//2)
                    dst[:,shift:,j:j+2]+=.5*src[:,:t-shift].reshape(b,t-shift,2,48)
        if condition=="pair":
            c=np.stack([np.roll(c[:,:,g],-g,axis=-1) for g in range(8)],axis=2)
        hidden=a*sig(a)*c
        if hasattr(condition,"cascade"):
            if hasattr(condition,"inner"):
                part=np.zeros_like(hidden)
                part[...,::4]=hidden[...,::4]
                stage=before+condition.inner*mul(part,"down"+s).reshape(b,t,d)
                gate,value=np.split(mul(stage,"glu"+s,i),2,-1)
                hidden[...,2::4]=(gate*sig(gate)*value)[...,2::4]
            first=hidden.copy()
            first[...,1::2]=0
            mid=before+condition.cascade*mul(first,"down"+s).reshape(b,t,d)
            ag,cv=np.split(mul(mid,"glu"+s,i),2,-1)
            if getattr(condition,"chart",False):
                diff=mul(first,"down"+s).reshape(b,t,d)
                da,dc=np.split(mul(diff,"glu"+s,i),2,-1)
                g,v=p["couple"+s]
                ag[...,1::2]=a[...,1::2]+g*da[...,1::2]
                cv[...,1::2]=c[...,1::2]+v*dc[...,1::2]
            hidden[...,1::2]=(ag*sig(ag)*cv)[...,1::2]
        if i==0 and getattr(condition,"quartic",False):
            hidden+=a**2*c**2/16
        if i==0 and hasattr(condition,"amplitude"):
            theta=np.tanh(before[...,:4])*np.pi/16
            if condition.amplitude=="fixed_gain":
                theta.fill(np.pi/16)
            for g in range(8):
                hidden[:,:,g]*=np.sqrt(2)*np.cos(theta[:,:,g//2,None]-(-1)**g*np.pi/4)
        if isinstance(condition,(PastProduct,PastMean)):
            orig=np.tanh(hidden)
            for j in range(2,t):
                l,r=orig[:,j-2],orig[:,j-1]
                hidden[:,j]+=.25*(l*r if isinstance(condition,PastProduct) else (l+r)/2)
        update=mul(hidden,"down"+s).reshape(b,t,d)
        if getattr(condition,"product_write",False):
            u=mul(first,"down"+s).reshape(b,t,d)
            update+=u*(update-u)/4
        h=h+update
        if condition=="hybrid" and i==0:
            ag,cg=np.split(before@p["free_up"],2,-1)
            h=h+(ag*sig(ag)*cg)@p["free_down"]
        if i==0:
            local=norm(h)
    f=norm(h)
    ab=.0001+.9998*sig(f@p["route"])
    if multi=="dense131":
        bias=p["gate"][x%16]
    elif multi=="local":
        pooled=sum(local[...,i:i+16] for i in range(0,96,16))/np.sqrt(96)
        bias=pooled@(p["gate"]@p["gateproj"])
    else:
        bias=(p["gate"]@p["gateproj"])[x%16]
    if multi=="compact":
        bias[...,:256]+=p["byte_bias"]
    if multi is True or multi=="lift":
        e=e+.15*(e**2-(e**2).mean(0))/np.sqrt((e**2).mean(0)+1e-6)
    decoder=p.get("decoder",e)
    if hasattr(condition,"shifts"):
        decoder=e.copy()
        for s in np.unique(condition.shifts):
            ix=condition.shifts==s
            decoder[np.flatnonzero(~mask)[ix]]=p["E"][ix,:24]@np.roll(p["Eproj"][:24],int(s),axis=1)
    if isinstance(condition,CounterRotation):
        q=np.kron(np.eye(48),np.array([[63.,16.],[-16.,63.]])/65)
        decoder=e.copy()
        decoder[mask]=e[mask]@q
        decoder[~mask]=e[~mask]@q.T
    if isinstance(condition,HeadDelta):
        decoder=e.copy()
        for j in range(4):
            phase=(2*np.arange(96)+1)*(j+1)*np.pi/192
            decoder[mask]+=p["delta"][:,j,None]*np.cos(phase)/np.sqrt(48)
    def emission(a,k):
        q=mul(a,k).reshape(b,t,-1)
        logits=q@decoder.T+bias
        if isinstance(condition,TailEvidence):
            rows=decoder[~mask]
            d=q[...,::2]@rows[:,::2].T-q[...,1::2]@rows[:,1::2].T
            logits[...,~mask]+=.5*np.log(np.cosh(d))
        return soft(logits)
    n,r=[emission(local,"out"),emission(f,"other")]
    u=.5
    result=[]
    for j in range(t):
        prior=(1-u)*ab[:,j,0]+u*(1-ab[:,j,1])
        prob=(1-prior[:,None])*n[:,j]+prior[:,None]*r[:,j]
        result.append(prob)
        if j+1<t:
            idx=np.arange(b),x[:,j+1]
            u=prior*r[:,j][idx]/prob[idx]
    return np.stack(result,1)


def fixture():
    return shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(107)))


def precision(p,x,multi=False):
    ref=oracle(p,np.asarray(x.T),multi)
    pr=np.asarray(predict(expand(p,multi),x))
    tv=.5*np.abs(ref-pr).sum(-1).max()
    assert tv<1e-4,tv
    print("FP64 grouped max TV",tv,"argmax changes",(ref.argmax(-1)!=pr.argmax(-1)).sum(),flush=True)


def check(multi=False,cool=False,adamw=False):
    if cool:
        from nanochat.cfn_grouped import rate
        from nanochat.srn_backprop import schedule
        rates=np.array([rate(schedule(i),cool) for i in range(1,48001)])
        scale={"lower":.875,"higher":1.1875}.get(cool,1.)
        assert rates.min()>0 and rates.argmax()==511 and np.isclose(rates.max(),.0032*scale)
        assert np.all(np.diff(rates[511:])<0) and .000118*scale<rates[-1]<.00012*scale
        print("PASS schedule peak/end",rates.max(),rates[-1],flush=True)
    p=initial(multi)
    assert sum(v.size for v in p.values())==122144
    if getattr(multi,"chart",False):
        from nanochat.cfn_wide import feed
        old=ByteEnds(multi,multi.ends)
        old.cascade=.25
        old.packed=True
        old.init_seed=getattr(multi,"init_seed",107)
        base,new=expand(initial(old),old),expand(p,multi)
        vec=mx.array(np.random.default_rng(208).normal(size=(2,16,96)).astype("f"))
        for s in "0123":
            compare(feed(base,vec,s,vec),feed(new,vec,s,vec),5e-6,1e-4)
        print("PASS R208 stereographic chart reproduces R204 FFNs",flush=True)
    assert all(v.dtype==mx.float32 for v in p.values())
    mx.random.seed(107)
    if hasattr(multi,"down_base"):
        base=initial(bytes(multi))
        before=expand(p,multi)
        for k in multi.down_base:
            assert mx.array_equal(base[k],multi.down_base[k]).item()
            assert mx.array_equal(before[k],expand(base,bytes(multi))[k]).item()
            assert mx.abs(p[k]).max().item()==0
            p[k]=.02*mx.random.normal(p[k].shape)
            def norm2(q):
                return mx.square(expand({**p,k:q},multi)[k]-before[k]).sum()
            compare(mx.grad(norm2)(p[k]),2*p[k],1e-6,1e-5)
            if hasattr(multi,"haar"):
                qt=np.asarray(multi.haar[int(k[-1])],dtype=float).reshape(8,48,12,96)
                rows=qt.transpose(1,0,2,3).reshape(48,96,96)
                assert np.max(np.abs(rows@rows.transpose(0,2,1)-np.eye(96)))<2e-7
                expected=np.einsum("gjd,gjdo->gjo",np.asarray(p[k]),qt).reshape(384,96)
                compare(expand(p,multi)[k]-before[k],mx.array(expected.astype("f")),2e-7,1e-5)
                print("PASS orthogonal output subspaces",k,flush=True)
            elif multi.independent:
                mask=np.asarray(expand({**p,k:mx.ones_like(p[k])},multi)[k]-before[k])!=0
                assert (mask.sum(1)==12).all() and (mask.sum(0)==48).all()
        print("PASS seed-107 frozen down, equal start, delta adjoint, independent",multi.independent,flush=True)
    if isinstance(multi,Rotated):
        for s in "0123":
            assert mx.max(mx.abs(p["angle"+s])).item()==0
            p["angle"+s]=.3*mx.random.normal((3,8,12))
        w=mx.random.normal((96,8,47))
        def gram(t):
            z=turn_groups(w,t).swapaxes(0,1)
            return z.swapaxes(1,2)@z
        compare(gram(p["angle0"][0]),gram(mx.zeros((8,12))),1e-4,1e-5)
        print("PASS R156 zero angles and group Gram invariance",flush=True)
    for k in ("out","other","gateproj"):
        p[k]=.12*mx.random.normal(p[k].shape)
    if multi=="compact":
        p["byte_bias"]=.1*mx.random.normal((256,))
    x,_,y=fixture()
    if adamw:
        net=Grouped(multi,cool,True)
        _,new,m,v=net.build(4)(p,net.m,net.v,x,mx.array(0),y,mx.array(.01),mx.array(.1),mx.array(.001))
        grad=mx.grad(lambda w:objective(w,x,y,multi))(p)
        for k,w in p.items():
            compare(m[k],.1*grad[k],2e-6,2e-4)
            compare(v[k],.001*grad[k]**2,2e-6,2e-4)
            expected=w*(1-.00032 if w.ndim>=2 else 1)-.0032*(m[k]/.1)/(mx.sqrt(v[k]/.001)+1e-8)
            compare(new[k],expected,2e-6,2e-5)
        print("PASS decoupled AdamW and unmodified moments",flush=True)
    if isinstance(multi,HeadDelta):
        init=expand(p,multi)
        assert mx.array_equal(init["E"],init["decoder"]).item()
        p["delta"]=.1*mx.random.normal((224,4))
    precision(p,x,multi)
    z=expand(p,multi)
    if isinstance(multi,(PastProduct,PastMean)):
        from nanochat.cfn_wide import past_mix
        product=isinstance(multi,PastProduct)
        def ref_mix(v):
            rows=[v[:,0],v[:,1]]
            for j in range(2,8):
                l,r=mx.tanh(v[:,j-2]),mx.tanh(v[:,j-1])
                rows.append(v[:,j]+.25*(l*r if product else (l+r)/2))
            return mx.stack(rows,1)
        v=mx.random.normal((2,8,384))
        f=lambda a:past_mix(a,product,.25)
        compare(f(v),ref_mix(v),1e-6,0)
        for n in range(1,9):
            compare(f(v[:,:n])[:,-1],f(v)[:,n-1],1e-6,0)
        grad=lambda fun:mx.grad(lambda a:(fun(a)**2).sum())(v)
        compare(grad(f),grad(ref_mix),2e-6,1e-5)
        print("PASS two-lag prefix and adjoint", "product" if product else "mean",flush=True)
    if isinstance(multi,bytes):
        mask=np.unpackbits(np.frombuffer(multi[:128],np.uint8)).astype(bool)
        if isinstance(multi,FrameOutput):
            from nanochat.cfn_frames import check_frames
            check_frames(p,z,multi,expand)
        if isinstance(multi,(LagPairs,SamePairs)):
            from nanochat.cfn_wide import feed
            u=z["E"][x.T]
            h=mx.roll(u,1,axis=-1)
            whole=feed(z,h,"0",u)
            steps=[feed(z,h[:,max(0,j-5):j+1],"0",u[:,max(0,j-5):j+1])[:,-1] for j in range(12)]
            compare(whole[:,:12],mx.stack(steps,1),5e-6,1e-4)
            other=expand(p,(SamePairs if isinstance(multi,LagPairs) else LagPairs)(multi))
            assert mx.abs(whole-feed(other,h,"0",u)).max().item()>1e-5
            print("PASS pair FFN rolling six-input replay and placement",flush=True)
        table=np.asarray(z["E"])
        if getattr(multi,"pair191",False):
            for s in "0123":
                assert sum(p[k+s].size for k in ("glu","down"))==13824
                g,v=np.split(np.asarray(z["glu"+s]).astype(float),2,1)
                mixed=getattr(multi,"mix194",False)
                assert (np.count_nonzero(g,axis=0)==12).all()
                assert (np.count_nonzero(v,axis=0)==(96 if mixed else 12)).all()
                if mixed:
                    cross=g[:12,None]*v[None,12:24]+v[:12,None]*g[None,12:24]
                    rank=np.linalg.matrix_rank(cross.reshape(144,384)@np.asarray(z["down"+s]))
                    assert rank==96,rank
                    print("PASS R194 cross-group rank",s,rank,flush=True)
                for k in ("glu"+s,"down"+s):
                    def energy(q):
                        w=expand({**p,k:q},multi)[k]
                        return (w*w).sum()
                    compare(mx.grad(energy)(p[k]),2*p[k],1e-6,1e-5)
            print("PASS R191 pair budget, support and isometric adjoints",flush=True)
        if getattr(multi,"ring207",False):
            eye=np.eye(96)
            pairs=eye+np.roll(eye,1,axis=1)
            for s in "0123":
                q=p["ring"+s]
                assert q.size+p["down"+s].size==13824
                gate,value=np.split(np.asarray(z["glu"+s]),2,axis=1)
                np.testing.assert_array_equal(value,eye)
                np.testing.assert_array_equal((pairs@gate)*pairs,np.diag(np.asarray(q)[0]))
                assert np.all(np.asarray(q)[0]!=0)
                def energy(w):
                    g=expand({**p,"ring"+s:w},multi)["glu"+s][:,:96]
                    return (g*g).sum()
                compare(mx.grad(energy)(q),2*q,1e-6,0)
            print("PASS R207 ring support, interpolation and adjoint",flush=True)
        if getattr(multi,"unit_read",False):
            for s in "0123":
                assert sum(p[k+s].size for k in ("global","cross","down"))==13824
                mat=np.asarray(z["glu"+s][:,96:])
                assert (np.diag(mat)==1).all() and (np.count_nonzero(mat,axis=0)==25).all()
                def total(q):
                    u=expand(dict(p,**{"cross"+s:q}),multi)["glu"+s][:,96:]
                    return (u*u).sum()
                q=p["cross"+s]
                compare(mx.grad(total)(q),2*q,1e-6,0)
            print("PASS R188 fixed diagonal, cross-group isometric adjoint and budget",flush=True)
        if hasattr(multi,"pairs166"):
            plain=expand(p,SelectiveDecay(multi))
            source=np.asarray(z["decoder"])
            np.testing.assert_array_equal(source,np.asarray(plain["E"]))
            fixed=np.setdiff1d(np.arange(1024),multi.pairs166)
            np.testing.assert_array_equal(table[fixed],source[fixed])
            a,b=table.astype(float),source.astype(float)
            np.testing.assert_allclose(a.T@a,b.T@b,atol=3e-6,rtol=2e-6)
            np.testing.assert_allclose(((a-b)**2).sum(),745/(8*1014)*(b[multi.pairs166]**2).sum(),rtol=2e-6)
            assert mx.max(mx.abs(predict(plain,x)-predict(z,x))).item()>1e-7
            table=source
            print("PASS rotation Gram, fixed rows, perturbation norm, unchanged decoder",flush=True)
        elif isinstance(multi,ByteEnds):
            first,last=multi.ends
            source=np.asarray(z["decoder"])
            plain=expand(p,SelectiveDecay(multi))
            if hasattr(multi,"shifts"):
                base=expand(p,ByteEnds(multi,multi.ends))
                np.testing.assert_array_equal(table,np.asarray(base["E"]))
                np.testing.assert_array_equal(source[mask],np.asarray(base["decoder"])[mask])
                rank=96 if multi.shifts.any() else 24
                assert np.linalg.matrix_rank(source[~mask])==rank
                assert mx.max(mx.abs(predict(base,x)-predict(z,x))).item()>1e-7
                print("PASS unchanged input and head; tail decoder rank",rank,flush=True)
                source=np.asarray(base["decoder"])
            np.testing.assert_array_equal(source,np.asarray(plain["E"]))
            np.testing.assert_array_equal(table[first],source[first])
            np.testing.assert_array_equal(table[last],source[last])
            np.testing.assert_allclose(table-.25*(table[first]-table[last]),source,atol=1e-7)
            assert np.linalg.matrix_rank(table)==96 and np.max(abs(table-source))>.01
            assert mx.max(mx.abs(predict(plain,x)-predict(z,x))).item()>1e-7
            table=source
            print("PASS byte ends inverse, unchanged decoder and active input",flush=True)
        np.testing.assert_array_equal(table[mask],np.asarray(p["head"]))
        assert np.linalg.matrix_rank(table)==96
        if isinstance(multi,CounterRotation):
            dec=np.asarray(z["decoder"],float)
            src=table.astype(float)
            for sel in (mask,~mask):
                np.testing.assert_allclose(dec[sel]@dec[sel].T,src[sel]@src[sel].T,atol=1e-6)
            np.testing.assert_allclose((src*dec).sum(1),(src*src).sum(1)*63/65,rtol=2e-6)
            plain=expand(p,SelectiveDecay(multi))
            assert mx.array_equal(z["E"],plain["E"]).item()
            assert mx.max(mx.abs(predict(plain,x)-predict(z,x))).item()>1e-7
            print("PASS R153 opposite rotations, partition Grams, cosine and intervention",flush=True)
        if isinstance(multi,HeadDelta):
            assert mx.array_equal(z["E"],init["E"]).item()
            assert np.linalg.matrix_rank(table[~mask])==25
            diff=np.asarray(z["decoder"])-table
            assert not diff[~mask].any()
            coef=np.asarray(p["delta"])
            np.testing.assert_allclose(diff[mask]@diff[mask].T,coef@coef.T,atol=2e-7)
            assert mx.max(mx.abs(predict(init,x)-predict(z,x))).item()>1e-7
            print("PASS R152 rank 25, decoder-only intervention and DCT isometry",flush=True)
        if isinstance(multi,TailEvidence):
            from nanochat.cfn_wide import heads
            old=heads(expand(p,SelectiveDecay(multi)),x)[1]
            diff=np.asarray(heads(z,x)[1]-old)
            assert np.all(diff[...,mask]==0) and diff[...,~mask].max()>1e-6
            assert diff.min()>-1e-6
            print("PASS R142 tail-only logit intervention",flush=True)
        if getattr(multi,"oct_down",False):
            from nanochat.cfn_walsh_metal import mapping
            op=mapping(48,12,0,"oct")
            v=np.random.default_rng(181).normal(size=(8,48))
            j=np.einsum("ri,drc->cdi",v,basis("oct")).reshape(8,-1)/np.sqrt(8)
            np.testing.assert_allclose(j@j.T,np.eye(8)*(v*v).sum()/8,atol=1e-12)
            u=np.arange(96,dtype="f").reshape(8,12)/96
            grad=mx.grad(lambda w:((mx.array(v.reshape(1,384).astype("f"))@op(w))*
                                   mx.array(u.reshape(1,96))).sum())(p["down0"])
            np.testing.assert_allclose(np.asarray(grad).reshape(384,12),j.T@u,atol=1e-6)
            compare(z["down0"],expand(p,multi,dense=True)["down0"],1e-7,0)
            print("PASS R181 octonion Gram, Metal forward and adjoint",flush=True)
        if hasattr(multi,"cascade"):
            from nanochat.cfn_wide import feed
            vec=mx.random.normal((2,8,96))
            if getattr(multi,"chart",False):
                plain={k:v for k,v in z.items() if not k.startswith("couple")}
                for s in "0123":
                    compare(feed(z,vec,s,vec),feed(plain,vec,s,vec),5e-6,1e-4)
                    test=dict(z,**{"couple"+s:mx.random.normal((2,24))})
                    assert mx.max(mx.abs(feed(test,vec,s,vec)-feed(z,vec,s,vec))).item()>1e-6
                print("PASS R208 separate gate/value coupling intervention",flush=True)
            ordinary={k:v for k,v in z.items() if k not in ("cascade","inner")}
            def f(t,scale):
                return feed(dict(ordinary,cascade=mx.array(scale)),t,"0",t)
            if hasattr(multi,"inner"):
                assert z["inner"].item()==multi.inner==.25
                def reset(t):
                    return feed(dict(z,inner=mx.array(0.)),t,"0",t)
                compare(reset(vec),f(vec,.25),4e-6,1e-4)
                compare(mx.grad(lambda t:reset(t).sum())(vec),
                        mx.grad(lambda t:f(t,.25).sum())(vec),6e-6,1e-4)
                assert mx.max(mx.abs(feed(z,vec,"0",vec)-reset(vec))).item()>1e-6
                print("PASS inner zero recovers R200 output and input gradient; active intervention",flush=True)
            if getattr(multi,"packed",False):
                assert "packed" in z
                ref=expand(p,multi,dense=True)
                for s in "0123":
                    compare(feed(z,vec,s,vec),feed(ref,vec,s,vec),4e-6,1e-4)
                if getattr(multi,"product_write",False):
                    assert z["product_write"].item()==.25
                    plain={k:v for k,v in z.items() if k!="product_write"}
                    zero=dict(z,product_write=mx.array(0.))
                    compare(feed(plain,vec,"0",vec),feed(zero,vec,"0",vec),1e-6,0)
                    assert mx.abs(feed(z,vec,"0",vec)-feed(zero,vec,"0",vec)).max().item()>1e-6
                    compare(mx.grad(lambda t:feed(z,t,"0",t).sum())(vec),
                            mx.grad(lambda t:feed(ref,t,"0",t).sum())(vec),6e-6,1e-4)
                    print("PASS R206 write product intervention and input gradient",flush=True)
                ordinary={k:v for k,v in ref.items() if k not in ("cascade","product_write")}
                ordinary={k:v for k,v in ordinary.items() if not k.startswith("couple")}
                print("PASS R204 packed parity vs original all layers",flush=True)
            base=feed(ordinary,vec,"0",vec)
            compare(f(vec,0.),base,3e-6,1e-4)
            compare(mx.grad(lambda t:f(t,0.).sum())(vec),
                    mx.grad(lambda t:feed(ordinary,t,"0",t).sum())(vec),4e-6,1e-4)
            assert mx.max(mx.abs(f(vec,.25)-base)).item()>1e-5
            print("PASS split FFN zero-coupling function, input gradient and intervention",multi.cascade,flush=True)
        if getattr(multi,"quartic",False):
            from nanochat.cfn_wide import fourth
            u=np.cos(np.arange(8)*np.pi/4).astype("f")
            v=mx.array(u)
            for scale,want in [(0.,0.),(1/16,1/128)]:
                y4=np.asarray(fourth(v,v,scale))
                np.testing.assert_allclose(y4@((-1.)**np.arange(8))/8,want,atol=1e-7)
            sig4=1/(1+np.exp(-u))
            g4=mx.grad(lambda t:fourth(t,t,z["quartic"]).sum())(v)
            np.testing.assert_allclose(np.asarray(g4),2*u*sig4+u*u*sig4*(1-sig4)+u**3/4,atol=3e-7)
            plain=expand(p,ByteEnds(multi,multi.ends))
            assert mx.max(mx.abs(predict(z,x)-predict(plain,x))).item()>1e-7
            print("PASS R180 fourth harmonic, derivative and intervention",flush=True)
        if hasattr(multi,"amplitude"):
            from nanochat.cfn_wide import gains
            v=np.array([[0.,1.,-1.,3.],[1.,-1.,2.,-3.]])
            angle=z[multi.amplitude]
            def pair(t):
                return gains(t,angle,False)[...,0]
            theta=np.tanh(v)*np.pi/16
            amp=np.asarray(pair(mx.array(v.astype("f"))),float)
            gram=np.cos(theta[:,None]-theta).mean(-1)
            np.testing.assert_allclose(amp@amp.T/8,gram,atol=2e-7)
            assert amp.min()>0 and gram.min()>=np.cos(np.pi/8)
            d=mx.full((1,4),1e-5)
            assert mx.abs(pair(d)-pair(-d)).max().item()<5e-6
            grad=mx.grad(lambda t:pair(t)[:,::2].sum())(mx.array(v.astype("f")))
            np.testing.assert_allclose(np.asarray(grad),np.pi/16*(1-np.tanh(v)**2)*
                                       (np.cos(theta)-np.sin(theta)),atol=1e-7)
            plain=expand(p,ByteEnds(multi,multi.ends))
            assert mx.max(mx.abs(predict(z,x)-predict(plain,x))).item()>1e-7
            print("PASS",multi.amplitude,"Gram, continuity, input gradient and intervention",flush=True)
        if hasattr(multi,"routes"):
            from nanochat.cfn_wide import route_id
            ids=np.asarray(multi.routes)
            for r,row in enumerate(ids):
                np.testing.assert_array_equal(row[row],np.arange(384))
                for other in ids[:r]:
                    diff=(row^other).reshape(8,48)
                    np.testing.assert_array_equal(np.sort(diff,axis=0),np.broadcast_to(np.arange(8)[:,None],diff.shape))
            probes=mx.array([[1. if r&(1<<i) else -1. for i in range(3)] for r in range(8)])
            np.testing.assert_array_equal(np.asarray(route_id(probes)),np.arange(8))
            assert route_id(mx.zeros((1,3))).item()==7
            plain=expand(p,ByteEnds(multi,multi.ends))
            assert mx.max(mx.abs(predict(z,x)-predict(plain,x))).item()>1e-7
            print("PASS R175 GF(8) intersections, sign routes, FP64 permutation and intervention",flush=True)
        if hasattr(multi,"donors"):
            baseline=expand(p,ByteEnds(multi,multi.ends))
            for k in baseline:
                compare(z[k],baseline[k],1e-7,0)
            for s in "0123":
                key=("down" if s=="2" else "glu")+s
                v=np.array(p[key]).copy()
                src=v if s=="2" else v[:,:,48:]
                src.flat[::8]+=.03125
                p[key]=mx.array(v)
            z=expand(p,multi)
            for s in "0123":
                for k in ("down","glu"):
                    d=z[k+s]-baseline[k+s]
                    expected=0 if (k=="down")==(s=="2") else 576*.03125**2
                    assert abs(mx.sum(d*d).item()-expected)<1e-5
            precision(p,x,multi)
            print("PASS R174 initial replay, donor freeze, transfer norm and FP64 signs",flush=True)
        if hasattr(multi,"origins"):
            plain=ByteEnds(multi,multi.ends)
            original=expand(p,plain)
            for key in original:
                compare(original[key],z[key],1e-7,0)
            for s in "0123":
                k="down"+s
                a=p[k]
                assert mx.array_equal(a,multi.origins[k]).item()
                def mapping(v,mode=multi):
                    return expand({**p,k:v},mode)[k]
                probe=mx.random.normal(z[k].shape)
                def grad(v,mode):
                    return mx.grad(lambda w:(mapping(w,mode)*probe).sum())(v)
                compare(grad(a,multi),grad(a,plain),2e-6,2e-6)
                std=.28/np.sqrt(48)
                v=a+2*std*mx.random.normal(a.shape)
                t0=(np.asarray(v,float)-np.asarray(a,float))/std
                def curve(x):
                    return np.stack([np.arcsinh(x),np.hypot(1,x)-1])
                deriv=(curve(t0+1e-5)-curve(t0-1e-5))/2e-5
                np.testing.assert_allclose((deriv**2).sum(0),1,atol=1e-8)
                lo,hi=mx.split(probe,2,-1)
                flipped=mx.concatenate([lo,-hi],1)
                adj=mx.grad(lambda w:(mapping(w,plain)*flipped).sum())(a)
                ref=deriv[0]*np.asarray(grad(a,plain))+deriv[1]*np.asarray(adj)
                np.testing.assert_allclose(np.asarray(grad(v,multi)),ref,atol=4e-6)
                p[k]=v
            z=expand(p,multi)
            precision(p,x,multi)
            print("PASS R171 seed and tangent replay, FP64 differential isometry and adjoint",flush=True)
        if getattr(multi,"split_down",False):
            base=initial(ByteEnds(multi,multi.ends))
            orig=expand(base,ByteEnds(multi,multi.ends))
            for k in base:
                if not k.startswith(("glu","down","other","out","gateproj")):
                    assert mx.array_equal(p[k],base[k]).item()
            for s in "12":
                assert z["glu"+s].shape==(96,512) and z["down"+s].shape==(256,96)
            for s in "03":
                name="down"+s
                assert mx.array_equal(z[name],orig[name]).item()
                changed=expand({**p,"second"+s:-p["second"+s]},multi)[name]
                assert mx.array_equal(changed[:,:48],z[name][:,:48]).item()
                assert mx.array_equal(changed[:,48:],-z[name][:,48:]).item()
                p["second"+s]=.04*mx.random.normal((8,48,12))
            z=expand(p,multi)
            precision(p,x,multi)
            print("PASS R170 split output halves, independent FP64 and seed replay",flush=True)
        if getattr(multi,"anchored",False):
            from nanochat.cfn_wide import feed
            original=expand(p,ByteEnds(multi,multi.ends))
            assert set(z)-set(original)=={"anchor"}
            for key in original:
                assert mx.array_equal(z[key],original[key]).item()
            # Scale every tied value column and reciprocally scale its down row.
            # The finite output change must match the 48 analytic directions.
            scale=mx.linspace(.6,1.4,48)
            h=mx.random.normal((2,64,96))
            for s in "0123":
                q=dict(p)
                a,b=mx.split(p["glu"+s],2,-1)
                q["glu"+s]=mx.concatenate([a,b*scale],-1)
                q["down"+s]=p["down"+s]/scale[None,:,None]
                changed=expand(q,multi)
                plain={k:v for k,v in changed.items() if k!="anchor"}
                compare(feed(plain,h,s,h),feed(original,h,s,h),3e-6,1e-5)
                u=np.asarray(h,dtype=np.float64).reshape(-1,96)
                u/=np.sqrt((u*u).mean(1,keepdims=True)+1e-5)
                gate=u@np.asarray(z["glu"+s])[:,:384]
                directions=np.einsum("tgj,gjd->tdj",(gate/(1+np.exp(-gate))).reshape(-1,8,48),
                                     np.asarray(z["down"+s]).reshape(8,48,96))/8
                assert np.linalg.matrix_rank(directions.reshape(-1,48))==48
                expected=directions@(1/np.asarray(scale,dtype=np.float64)-1)
                diff=feed(changed,h,s,h)-feed(z,h,s,h)
                np.testing.assert_allclose(np.asarray(diff).reshape(-1,96),expected,atol=3e-6)
            print("PASS R168 reciprocal scaling and 48 independent responses per FFN",flush=True)
        if getattr(multi,"delayed",False):
            from nanochat.cfn_wide import read
            original=expand(p,ByteEnds(multi,multi.ends))
            assert set(z)-set(original)=={"delayed"}
            for key in original:
                np.testing.assert_array_equal(np.asarray(z[key]),np.asarray(original[key]))
            assert mx.max(mx.abs(predict(original,x)-predict(z,x))).item()>1e-7
            probe=mx.ones((1,3,160))
            def field(a):
                return read(a,z["clock1"],"phase","selective",delayed=True)
            answer=field(probe)
            assert mx.max(mx.abs(answer[:,0])).item()==0
            # First value has no previous key and must never enter the field.
            alt=mx.concatenate([probe[:,:1,:64],mx.zeros((1,1,96))],-1)
            compare(answer,field(mx.concatenate([alt,probe[:,1:]],1)),1e-7,0)
            assert mx.max(mx.abs(answer[:,1])).item()>1e-6
            print("PASS delayed phase key, zero first write, unchanged weights",flush=True)
        if isinstance(multi,(SelectiveDecay,FixedDecay)):
            plain={k:v for k,v in z.items() if k not in ("selective","fixed")}
            assert mx.max(mx.abs(predict(plain,x)-predict(z,x))).item()>1e-7
            print("PASS FP64 recurrent field and retention intervention",type(multi).__name__,flush=True)
        if isinstance(multi,FreeDown):
            h4=mx.array([[1.,1.,1.,1.],[1.,-1.,1.,-1.],[1.,1.,-1.,-1.],[1.,-1.,-1.,1.]])*.5
            def ref(w):
                blocks=mx.einsum("ia,akl,ja->ikjl",h4,w,h4)
                return mx.concatenate([v.reshape(96,96) for v in mx.split(blocks,2,-1)],1)
            probe=mx.random.normal((96,192))
            for s in "0123":
                w=p["mix"+s]
                compare(conjugate(w),ref(w),1e-6,1e-5)
                def grad(fn):
                    return mx.grad(lambda a:(fn(a)*probe).sum())(w)
                compare(grad(conjugate),grad(ref),2e-6,1e-5)
            print("PASS R155 conjugation and adjoint",flush=True)
        if isinstance(multi,CoordinateGate):
            from nanochat.cfn_wide import coordinate_feed
            rng=np.random.default_rng(154)
            u=rng.uniform(.5,1.5,96)
            direction=rng.normal(size=(96,96))
            k=u[:,None]*direction+np.diag(direction@u)
            recovered=(k-np.diag((k@u)/(2*u)))/u[:,None]
            np.testing.assert_allclose(recovered,direction,atol=1e-12)
            v=mx.array(rng.normal(size=(2,7,96)).astype("f"))
            def ref(v,a,b):
                g=v@a
                sides=mx.split(v*(g*mx.sigmoid(g)),2,-1)
                return mx.concatenate([sides[j]@b[j] for j in range(2)],-1)
            for s in "0123":
                args=(v,p["coord"+s],p["down"+s])
                compare(coordinate_feed(*args),ref(*args),2e-6,1e-5)
                def grads(fn):
                    return mx.grad(lambda *w:mx.sum(v*fn(*w)),argnums=[0,1,2])(*args)
                for a,b in zip(grads(coordinate_feed),grads(ref)):
                    compare(a,b,6e-6,1e-4)
            print("PASS R154 Jacobian inverse and block forward/backward",flush=True)
        if isinstance(multi,FourFFN):
            base=initial(SelectiveDecay(multi))
            for k,w in initial(multi).items():
                if not k.startswith(("glu","down")):
                    assert mx.array_equal(base[k],w).item()
                    continue
                up=k.startswith("glu")
                assert z[k].shape==((96,384) if up else (192,96))
                np.testing.assert_allclose(np.asarray(w,float).ravel(),
                    np.asarray(base[k],float).ravel()/(np.sqrt(2) if up else 1),atol=1e-7)
                def energy(a):
                    return .5*mx.square(expand(dict(p,**{k:a}),multi)[k]).sum()
                compare(mx.grad(energy)(w),w,1e-6,1e-6)
            print("PASS R150 FFN width, fan-in, matched draws and adjoint",flush=True)
        if isinstance(multi,Interleave):
            for sign in (1,-1):
                signatures={tuple((j+c*((c-sign*d)%8))%48 for d in range(8))
                            for c in range(8) for j in range(48)}
                assert len(signatures)==384
            for s in "0123":
                for k in ("glu"+s,"down"+s):
                    np.testing.assert_allclose(np.linalg.norm(np.asarray(z[k],float)),
                                               np.linalg.norm(np.asarray(p[k],float)),rtol=1e-6)
                    def energy(w):
                        return .5*mx.square(expand(dict(p,**{k:w}),multi)[k]).sum()
                    compare(mx.grad(energy)(p[k]),p[k],1e-6,1e-6)
            print("PASS R148 distinct coefficient sets, isometry and adjoint",flush=True)
        if isinstance(multi,SparseFFN):
            expected=sparse_reference({k:np.asarray(v) for k,v in p.items()})
            for k,w in expected.items():
                np.testing.assert_array_equal(np.asarray(z[k]),w)
            probe=mx.arange(384*96,dtype=mx.float32).reshape(384,96)
            for maps in sparse_edges():
                for idx in maps:
                    assert np.all(np.bincount(idx.ravel())==48)
                    assert (np.diff(np.sort(idx),axis=1)>0).all()
                    g=mx.grad(lambda w:(sparse_map(w,idx)*probe).sum())(mx.ones((384,12)))
                    np.testing.assert_array_equal(np.asarray(g),96*np.arange(384)[:,None]+idx)
            print("PASS sparse degrees, independent coordinate replay and adjoint",flush=True)
        if isinstance(multi,ValueWalsh):
            plain=expand(p,bytes(multi))
            for s in "0123":
                k="glu"+s
                a,b=np.split(np.asarray(z[k],float),2,axis=1)
                np.testing.assert_array_equal(a,np.asarray(plain[k])[:,:384])
                np.testing.assert_array_equal(abs(b),abs(np.asarray(plain[k])[:,384:]))
                traces=(a*b).sum(0).reshape(8,48)
                assert np.linalg.matrix_rank(traces)==8
            print("PASS value Walsh, unchanged gates, magnitudes and trace rank",flush=True)
        if "tail" in p:
            mid=np.unpackbits(np.frombuffer(multi[128:],np.uint8)).astype(bool)
            assert np.linalg.matrix_rank(table[mid])==48
            assert np.linalg.matrix_rank(table[~(mask|mid)])==16
        for key in (("head","E","tail") if "tail" in p else ("head","E")):
            alt=expand(dict(p,**{key:mx.zeros_like(p[key])}),multi)
            assert mx.abs(predict(alt,x)-predict(z,x)).max().item()>1e-7
        print("PASS tied embedding partition, rank, interventions",flush=True)
    if multi=="silu72":
        base=initial("walsh")
        for k,v in initial(multi).items():
            if not k.startswith(("up","down")):
                assert mx.array_equal(v,base[k]).item(),k
        for s in "0123":
            assert z["up"+s].shape==(96,72) and z["down"+s].shape==(72,96)
            alt=dict(z)
            alt["up"+s]=mx.zeros_like(z["up"+s])
            assert mx.max(mx.abs(predict(alt,x)-predict(z,x))).item()>1e-7
        print("PASS independent SiLU interventions and matched non-FFN draws",flush=True)
    if multi=="pair":
        plain=expand(p,"walsh")
        assert mx.abs(predict(z,x)-predict(plain,x)).max().item()>1e-7
        for s in "0123":
            for model,paired in ((plain,False),(z,True)):
                gate,value=np.split(np.asarray(model["glu"+s],dtype=float),2,axis=1)
                trace=(gate*value).sum(0).reshape(8,48)
                ga,va=np.split(np.asarray(p["glu"+s],dtype=float).reshape(96,96),2,1)
                gram=ga.T@va/8
                expected=np.stack([np.diag(np.roll(gram,-g if paired else 0,axis=1)) for g in range(8)])
                np.testing.assert_allclose(trace,expected,atol=2e-7,rtol=2e-6)
        print("PASS all four Walsh gate-value trace identities and intervention",flush=True)
    if multi=="hybrid":
        assert z["glu0"].shape==(96,516) and z["down0"].shape==(258,96)
        zero=expand(dict(p,free_down=mx.zeros_like(p["free_down"])),multi)
        assert mx.abs(predict(z,x)-predict(zero,x)).max().item()>1e-7
        print("PASS independent local units and intervention",flush=True)
    if multi=="signed":
        plain=expand(p,"walsh")
        assert mx.array_equal(mx.abs(z["E"]),mx.abs(plain["E"])).item()
        assert mx.abs(predict(z,x)-predict(plain,x)).max().item()>1e-7
        assert np.linalg.matrix_rank(np.asarray(z["E"]))==96
        print("PASS signed tied embedding magnitudes, rank and intervention",flush=True)
    pr=predict(z,x)
    if multi in ("bilateral","left"):
        plain=expand(p,"walsh")
        compare(pr,predict(z,x,"scan"),5e-6,1e-4)
        compare(predict(dict(z,**{multi:mx.array(0.)}),x),predict(plain,x),5e-6,0)
        other="left" if multi=="bilateral" else "bilateral"
        assert mx.abs(pr-predict(expand(p,other),x)).max().item()>1e-7
        print("PASS conditional gate zero and placement interventions",multi,flush=True)
    if multi in ("walsh","compact","metal","oct","xor8"):
        direct=expand(p,multi,dense=True)
        for k,v in p.items():
            if v.ndim==3:
                compare(mx.sum(direct[k]**2),mx.sum(v**2),1e-5,2e-6)
        if multi in ("compact","metal","oct","xor8"):
            compare(pr,predict(direct,x),5e-6,1e-4)
            rank=48 if multi=="compact" else 40
            assert z["decoder"].shape==(1024,rank) and z["out"].shape==(96,rank)
            if multi in ("metal","oct","xor8"):
                from nanochat.cfn_walsh_metal import expand_fast
                actual=expand_fast(p,"plain" if multi=="metal" else multi)
                if multi!="metal":
                    s=basis(multi)
                    cross=s[:,None].swapaxes(-1,-2)@s[None]
                    err=np.max(abs(cross+cross.swapaxes(0,1)-2*np.eye(8)[:,:,None,None]*np.eye(8)))
                    assert (err==0)==(multi=="oct")
                    for k in ("read1","read2","read3"):
                        expected=np.einsum("drc,dij->ricj",s,np.asarray(p[k])).reshape(96,96)/np.sqrt(8)
                        np.testing.assert_allclose(np.asarray(actual[k]),expected,atol=1e-7)
                    print("PASS independent read maps; Hurwitz residual",err,flush=True)
                for k,v in direct.items():
                    compare(actual[k],v,1e-7,1e-6)
                print("PASS Metal Walsh maps vs MLX",flush=True)
            print("PASS factorized logits vs dense tied decoder",flush=True)
        print("PASS Walsh expansion preserves squared norms",flush=True)
    if multi=="local":
        zero=dict(z,local_gate=mx.zeros_like(z["local_gate"]))
        assert mx.max(mx.abs(pr-predict(zero,x))).item()>1e-7
        print("PASS local bias intervention",flush=True)
    compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
    compare(pr,predict(z,x,"scan"),5e-6,1e-4)
    assert mx.max(mx.abs(pr-predict(z,x,"static"))).item()>1e-7
    for cut in (1,7,29,51):
        alt=mx.concatenate([x[:cut],(x[cut:]+47)%1015])
        compare(pr[:,:cut],predict(z,alt)[:,:cut],5e-6,0)
    def ref(w):
        return -mx.log(mx.take_along_axis(predict(expand(w,multi,dense=True),x,"scan"),y.T[...,None],-1)).mean()
    a,g=mx.value_and_grad(lambda w:objective(w,x,y,multi))(p)
    b,h=mx.value_and_grad(ref)(p)
    compare(a,b,2e-5,0)
    for k in p:
        compare(g[k],h[k],8e-6,3e-3)
        assert mx.abs(g[k]).max().item()>0,k
    if isinstance(multi,FrameOutput):
        print("PASS R146 causal scan, phase intervention, gradients; learned 122144",flush=True)
        return
    if isinstance(multi,bytes) and len(multi)==256:
        print("PASS R136 causal scan, phase intervention, gradients; learned 122144",flush=True)
        return
    name="R133/134" if isinstance(multi,bytes) else {"silu72":"R132","pair":"R130","hybrid":"R129","signed":"R127","bilateral":"R125","left":"R126","oct":"R121","xor8":"R122","metal":"R118","compact":"R117","walsh":"R115","local":"R114","heads":"R112","lift":"R111","cyclic":"R110" if cool else "R109",True:"R108",False:"R107"}[multi]
    if cool=="higher":
        name="R119"
    if multi=="metal" and cool is True:
        name="R120"
    print("PASS","R113" if adamw else name,"causal scan, phase intervention, gradients; learned 122144 expanded",
          sum(v.size for v in z.values()),flush=True)


def measure(p,*args,multi=False):
    precision(p,fixture()[0],multi)
    return score(expand(p,multi),*args)


def config(name):
    if name=="r132":
        return "silu72",True,False
    if name=="r130":
        return "pair",True,False
    if name=="r129":
        return "hybrid",True,False
    if name=="r127":
        return "signed",True,False
    if name in ("r125","r126"):
        return ("bilateral" if name=="r125" else "left"),True,False
    if name in ("r121","r122"):
        return ("oct" if name=="r121" else "xor8"),True,False
    if name=="r120":
        return "metal",True,False
    if name=="r119":
        return "metal","higher",False
    if name=="r118":
        return "metal","lower",False
    mode={"r107":False,"r108":True,"r109":"cyclic","r110":"cyclic","r111":"lift",
          "r112":"heads","r113":"cyclic","r114":"local","r115":"walsh","r117":"compact"}[name]
    return mode,name in ("r110","r111","r112","r113","r114","r115","r117"),name=="r113"


REPLICAS={"r202a":"r200","r202b":"r201","r202c":"r161"}


def partition(data,name):
    if name in REPLICAS:
        mode=partition(data,REPLICAS[name])
        old=initial(mode)
        mode.init_seed=202
        p=initial(mode)
        for k in ("head","E","glu0","down3"):
            assert not mx.array_equal(p[k],old[k]).item()
        ref=ByteEnds(mode,mode.ends)
        ref.init_seed=202
        for k,v in initial(ref).items():
            assert mx.array_equal(v,p[k]).item()
        print("PASS matched R202 initialization",name,REPLICAS[name],mode.init_seed,flush=True)
        return mode
    from scripts.srn_r93_control import digest
    if name=="r208":
        mode=partition(data,"r204full")
        mode.chart=True
        return mode
    if name=="r206":
        mode=partition(data,"r204full")
        mode.product_write=True
        return mode
    if name=="r204full":
        mode=partition(data,"r200")
        mode.packed=True
        return mode
    if name=="r203":
        mode=partition(data,"r200")
        mode.inner=.25
        return mode
    if name in ("r200","r201"):
        mode=partition(data,"r161")
        mode.cascade=.25 if name=="r200" else 0.
        return mode
    if name=="r198":
        mode=partition(data,"r197")
        rng=np.random.default_rng(198)
        mode.haar=[]
        for _ in range(4):
            q,r=np.linalg.qr(rng.standard_normal((48,96,96)))
            qt=q.transpose(0,2,1)*np.sign(np.diagonal(r,axis1=1,axis2=2))[...,None]
            blocks=qt.reshape(48,8,12,96).transpose(1,0,2,3)
            mode.haar.append(mx.array(np.ascontiguousarray(blocks.reshape(384,12,96),dtype="f")))
        return mode
    if name in ("r196","r197"):
        mode=partition(data,"r161")
        mode.down_base={k:v for k,v in initial(mode).items() if k.startswith("down")}
        mode.independent=name=="r196"
        return mode
    if name in ("r191","r194"):
        mode=partition(data,"r161")
        mode.pair191=True
        mode.mix194=name=="r194"
        return mode
    if name=="r207":
        mode=partition(data,"r161")
        mode.ring207=True
        return mode
    if name=="r188":
        mode=partition(data,"r161")
        mode.unit_read=True
        return mode
    if name=="r181":
        mode=partition(data,"r161")
        mode.oct_down=True
        return mode
    if name=="r180":
        mode=partition(data,"r161")
        mode.quartic=True
        return mode
    if name in ("r176","r177"):
        mode=partition(data,"r161")
        mode.amplitude="adaptive_gain" if name=="r176" else "fixed_gain"
        return mode
    if name=="r175":
        mode=partition(data,"r161")
        mode.routes=gf_routes()
        return mode
    if name=="r174":
        mode=partition(data,"r161")
        p=initial(mode)
        mode.donors={s:mx.array(np.asarray(p["down"+s] if s=="2" else p["glu"+s][:,:,48:]).ravel()[::8,None].copy()) for s in "0123"}
        return mode
    if name=="r171":
        mode=partition(data,"r161")
        mode.origins={k:v for k,v in initial(mode).items() if k.startswith("down")}
        return mode
    if name=="r170":
        mode=partition(data,"r161")
        mode.split_down=True
        return mode
    if name=="r168":
        mode=partition(data,"r161")
        mode.anchored=True
        return mode
    if name=="r167":
        mode=partition(data,"r161")
        mode.delayed=True
        return mode
    if name=="r166":
        mode=partition(data,"r161")
        assert np.count_nonzero(mode.ends[0]!=mode.ends[1])==745
        mode.pairs166=np.random.default_rng(166).permutation(1015)[:-1].reshape(-1,2)
        assert np.unique(mode.pairs166).size==1014 and mode.pairs166.max()<1015
        return mode
    if name in ("r164","r165"):
        mode=partition(data,"r161")
        groups=np.random.default_rng(164).permutation(800)%4
        assert np.all(np.bincount(groups)==200)
        mode.shifts=groups*(24 if name=="r164" else 0)
        return mode
    if name in ("r160","r161","r163"):
        import json
        from scripts.srn_bpe import restore
        path=data/"r95full/bpe.json"
        assert digest(path)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
        ranks=list(map(bytes.fromhex,json.loads(path.read_text())))
        tok=restore(path)
        assert len(ranks)==1015 and all(r and tok.decode_single_token_bytes(i)==r for i,r in enumerate(ranks))
        singles=np.array([ranks.index(bytes([b])) for b in range(256)],dtype="i")
        assert len(set(singles))==256
        if name!="r160":
            original=singles
            singles=np.random.default_rng(int(name[1:])).permutation(original)
            assert np.array_equal(np.sort(singles),np.sort(original))
            if name=="r163":
                assert not np.array_equal(singles,np.random.default_rng(161).permutation(original))
        ends=np.zeros((2,1024),dtype="i")+singles[0]
        for i,r in enumerate(ranks):
            ends[:,i]=singles[r[0]],singles[r[-1]]
        assert all((ends[0,i]!=ends[1,i])==(r[0]!=r[-1]) for i,r in enumerate(ranks))
        assert np.all(ends[0,1015:]==ends[1,1015:])
        print(name,"BPE rows changed",np.count_nonzero(ends[0]!=ends[1]),flush=True)
        return ByteEnds(partition(data,"r133"),ends)
    if name in ("r157","r158"):
        return (PastProduct if name=="r157" else PastMean)(partition(data,"r133"))
    if name=="r156":
        return Rotated(partition(data,"r133"))
    if name=="r155":
        return FreeDown(partition(data,"r133"))
    if name=="r154":
        return CoordinateGate(partition(data,"r133"))
    if name=="r153":
        return CounterRotation(partition(data,"r133"))
    if name=="r152":
        return HeadDelta(partition(data,"r133"))
    if name=="r150":
        return FourFFN(partition(data,"r133"))
    if name=="r148":
        return Interleave(partition(data,"r133"))
    if name in ("r144","r145"):
        return (LagPairs if name=="r144" else SamePairs)(partition(data,"r133"))
    if name=="r142":
        return TailEvidence(partition(data,"r133"))
    if name in ("r140","r141"):
        return (SelectiveDecay if name=="r140" else FixedDecay)(partition(data,"r133"))
    if name=="r139":
        return SparseFFN(partition(data,"r133"))
    if name=="r138":
        return ValueWalsh(partition(data,"r133"))
    assert name in ("r133","r134","r136","r146")
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    ids=np.fromfile(cache,"<u2",count=512*2048).reshape(-1,64)
    assert ids.max()<1015
    counts=np.bincount(ids[:,:-1].ravel(),minlength=1024)
    counts[1015]+=len(ids)
    assert counts.sum()==512*2048
    if name=="r146":
        head=partition(data,"r133")
        chosen=np.isin(np.arange(1024),np.argsort(-counts,kind="stable")[:192])
        assert chosen.sum()==192 and counts[chosen].min()>=counts[~chosen].max()
        return FrameOutput(head+np.packbits(chosen).tobytes())
    if name=="r136":
        rank=np.argsort(np.argsort(-counts,kind="stable"))
        h,m=rank<128,(rank>=128)&(rank<552)
        assert counts[h].min()>=counts[m].max() and counts[m].min()>=counts[rank>=552].max()
        print(name,"input shares",[counts[s].sum()/counts.sum() for s in (h,m,rank>=552)],flush=True)
        return np.packbits(np.stack([h,m])).tobytes()
    chosen=np.argsort(-counts,kind="stable")[:224] if name=="r133" else np.random.default_rng(107).permutation(1024)[:224]
    mask=np.isin(np.arange(1024),chosen)
    if name=="r133":
        assert counts[mask].min()>=counts[~mask].max()
    print(name,"train prefix input coverage",counts[mask].sum()/counts.sum(),flush=True)
    return np.packbits(mask).tobytes()


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    multi,cool,adamw=(partition(data,out.name),True,False) if out.name in REPLICAS or out.name in ("r133","r134","r136","r138","r139","r140","r141","r142","r144","r145","r146","r148","r150","r152","r153","r154","r155","r156","r157","r158","r160","r161","r163","r164","r165","r166","r167","r168","r170","r171","r174","r175","r176","r177","r180","r181","r188","r191","r194","r196","r197","r198","r200","r201","r203") else config(out.name)
    train(data,out,lambda:Grouped(multi,cool,adamw),lambda:check(multi,cool,adamw),48000,
          lambda p,*args:measure(p,*args,multi=multi),prepare_data=shared)
    if isinstance(multi,bytes):
        (out/"head.bits").write_bytes(multi)
