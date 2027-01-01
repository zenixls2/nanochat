"""Measure compact excess bits relative to independent R122-shaped weights."""
from pathlib import Path
import sys
import torch
import numpy as np
import mlx.core as mx
from scripts import cfn107 as cfn, cfn131 as dense, cfn_r104 as wide
from scripts.cfn107_audit import load
from scripts.srn_r102_audit import validation, evaluate, graphs, restore, report, outcomes


def relative(a,b):
    ids=np.random.default_rng(96).integers(45,size=(10000,45))
    def totals(x):
        return x.reshape(45,-1).sum(1)[ids].sum(1)
    return 100*(a.sum()/b.sum()-1),np.quantile(100*(totals(a)/totals(b)-1),[.025,.975])


def main(data,*extras):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    dense.check()
    wide.check()
    cfn.check(*cfn.config("r115"))
    modes={}
    for name,pin in extras:
        aliases={"r135":"r133","r149":"r140","r159":"r140","r185":"r161","r186":"r161","r190":"r161","r191":"r191","r194":"r194"}
        aliases.update(r196="r196",r197="r197",r198="r198",r200="r200",r201="r201")
        aliases.update({k:k for k in cfn.REPLICAS})
        aliases["r203"]="r203"
        aliases["r204full"]="r204full"
        aliases["r206"]="r206"
        aliases["r207"]="r207"
        aliases["r208"]="r208"
        if name in aliases or name in ("r133","r134","r136","r138","r139","r140","r141","r142","r144","r145","r146","r148","r150","r152","r153","r154","r155","r156","r157","r158","r160","r161","r163","r164","r165","r166","r167","r168","r170","r171","r174","r175","r176","r177","r180","r181","r188"):
            mask=cfn.partition(data,aliases.get(name,name))
            assert mask==(data/name/"head.bits").read_bytes()
            assert len(mask)==(256 if name in ("r136","r146") else 128)
            modes[name]=mask
            cfn.check(mask,True,False)
        else:
            cfn.check(*cfn.config(name))
    sample=np.arange(1.,91.)
    avg,ci=relative(sample*1.01,sample)
    np.testing.assert_allclose([avg,*ci],1.,atol=1e-10)
    vocab,choice=outcomes(np.array([[.1,.6,.3],[.4,.4,.2],[.6,.1,.3]]),
                          np.array([[0,1],[1,2],[1,2]]),np.array([1,0,1]))
    assert vocab.tolist()==[True,False,False] and choice.all()
    val,lengths=validation(data)
    fixture=graphs(restore(data/"r95full/bpe.json"))
    x=wide.shifted(val[:8])[0]
    bits={}
    for name,pin in [
        ("r131","14d0f25b0a6d6a14ea439346559418d143047177ed96a2b5c0f0c575a0ace3b4"),
        ("r122","f9c08279ffbe5b9711448846d216c8dadc6af32be82baab891cd0fb97b4dc408"),
        ("r115","a9d61e3e55c53bc4dcc1fc029829c27cfc49ae18948d73ae3bde1b230ec311dc"),
        *extras,
        ("r104full","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8")]:
        if name=="r131":
            z=load(data,name,pin,dense.initial())
            ref=cfn.oracle(z,np.asarray(x.T),"dense131")
            actual=np.asarray(wide.predict(z,x))
            tv=.5*np.abs(actual-ref).sum(-1).max()
            assert tv<1e-4
            print("FP64 dense max TV",tv,"argmax changes",(ref.argmax(-1)!=actual.argmax(-1)).sum())
        elif name=="r104full":
            z=load(data,name,pin,wide.initial())
        else:
            mode=modes[name] if name in modes else cfn.config(name)[0]
            p=load(data,name,pin,cfn.initial(mode))
            assert sum(v.size for v in p.values())==122144
            cfn.precision(p,x,mode)
            if name=="r155":
                from scripts.srn_r93_control import blocks,digest
                cache=data/"r93control/train.u16"
                assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
                last=next(blocks(cache,47999,48000,torch.Generator()))[0]
                feats=[]
                cfn.oracle(p,np.asarray(last.T[:2]),mode,features=feats)
                assert len(feats)==4
                for j,h in enumerate(feats):
                    rows=h.reshape(128,96)
                    np.testing.assert_allclose(rows[0],rows[64],atol=1e-10)
                    for label,v in (("first96",rows[:96]),("skip_second_BOS",np.delete(rows,64,0)[:96])):
                        sv=np.linalg.svd(v,compute_uv=False)
                        print("R155",j,label,"rank",np.linalg.matrix_rank(v),"ratio",sv[-1]/sv[0])
            z=cfn.expand(p,mode)
        if name=="r175":
            from nanochat.cfn_wide import norm,route_id
            counts=np.zeros(8,dtype=int)
            flips=0
            for batch in val.split(32):
                inputs=wide.shifted(batch)[0]
                h=z["E"][inputs.T]
                padded=mx.pad(norm(h),[(0,0),(6,0),(0,0)])
                a=h+padded[:,5:-1]@z["lag0"]
                for j in range(5):
                    a=a+padded[:,j:j+64]*z["near"][j]
                ids=np.asarray(route_id(norm(a)))
                counts+=np.bincount(ids.ravel(),minlength=8)
                b=np.asarray(h,float)
                u=b/np.sqrt(np.mean(b*b,-1,keepdims=True)+1e-5)
                b[:,1:]+=u[:,:-1]@np.asarray(z["lag0"],float)
                for j in range(5):
                    b[:,6-j:]+=u[:,:j-6]*np.asarray(z["near"][j])
                flips+=np.count_nonzero(ids!=((b[:,:,:3]>=0).astype(int)@[1,2,4]))
            assert counts.sum()==103680
            print("R175 route counts",counts,"FP64 expanded-weight route flips",flips)
        if name in ("r164","r165","r161"):
            tail=np.unpackbits(np.frombuffer(modes[name],np.uint8))==0
            print(name,"tail decoder rank",np.linalg.matrix_rank(np.asarray(z["decoder"])[tail]))
        bits[name]=evaluate(name,lambda a:wide.predict(z,a),val,fixture)
        assert abs(bits[name].sum()/lengths.sum()-wide.score(z,val,3,16)[0])<2e-6
        arm=cfn.REPLICAS.get(name,name)
        if name=="r206":
            assert z["product_write"].item()==.25 and mode.cascade==.25
            plain={k:v for k,v in z.items() if k!="product_write"}
            zero=dict(z,product_write=mx.array(0.))
            tv=.5*mx.abs(wide.predict(plain,x)-wide.predict(zero,x)).sum(-1).max().item()
            assert tv<1e-4,tv
            control=evaluate(name+" frozen product removed",lambda a:wide.predict(plain,a),val,fixture)
            print("product removal BPB change",(control-bits[name]).sum()/lengths.sum())
        if name=="r203":
            assert mode.inner==mode.cascade==.25
            reset=dict(z,inner=mx.array(0.))
            two={k:v for k,v in z.items() if k!="inner"}
            tv=.5*mx.abs(wide.predict(reset,x)-wide.predict(two,x)).sum(-1).max().item()
            assert tv<1e-4,tv
            print(name,"inner zero vs two stages max TV",tv)
        if name in cfn.REPLICAS:
            assert mode.init_seed==202 and ("cascade" in z)==(arm!="r161")
        if arm in ("r200","r201"):
            assert mode.cascade==(.25 if arm=="r200" else 0.)
            plain={k:v for k,v in z.items() if k!="cascade"}
            zero=dict(z,cascade=mx.array(0.))
            # Check the complete distribution at zero against the unsplit FFN.
            u=wide.predict(plain,x)
            v=wide.predict(zero,x)
            tv=.5*mx.abs(u-v).sum(-1).max().item()
            assert tv<1e-4,tv
            print(name,"zero vs unsplit max TV",tv)
            if arm=="r200":
                control=evaluate(name+" zero coupling",lambda a:wide.predict(zero,a),val,fixture)
                assert abs(control.sum()/lengths.sum()-wide.score(zero,val,3,16)[0])<2e-6
                print(name,"zero minus trained coupling")
                report(control-bits[name],lengths)
        if name in ("r157","r158"):
            plain=cfn.expand(p,cfn.SelectiveDecay(mode))
            baseline=wide.predict(plain,x)
            actual=wide.predict(z,x)
            wide.compare(actual[:,:2],baseline[:,:2],6e-6,0)
            assert mx.max(mx.abs(actual[:,2:]-baseline[:,2:])).item()>1e-6
            print(name,"PASS no effect before two past positions, active afterwards")
        if name=="r156":
            angles=[v for k,v in p.items() if k.startswith("angle")]
            assert len(angles)==4 and all(mx.max(mx.abs(v)).item()>0 for v in angles)
            print("rotation RMS radians",[mx.sqrt((v*v).mean()).item() for v in angles])
            zero={k:mx.zeros_like(v) if k.startswith("angle") else v for k,v in p.items()}
            cfn.precision(zero,x,mode)
            flat=cfn.expand(zero,mode)
            control=evaluate("R156 zero angles",lambda a:wide.predict(flat,a),val,fixture)
            assert abs(control.sum()/lengths.sum()-wide.score(flat,val,3,16)[0])<2e-6
            print("zero minus learned angles")
            report(control-bits[name],lengths)
        if name!="r131":
            print(name,"relative excess % and paired 95%",*relative(bits[name],bits["r131"]))
            report(bits[name]-bits["r131"],lengths)
    for extra in extras:
        for other in ("r115","r104full"):
            print(extra[0],"minus",other)
            report(bits[extra[0]]-bits[other],lengths)
    for i,(a,_) in enumerate(extras):
        for b,_ in extras[i+1:]:
            print(a,"minus",b)
            report(bits[a]-bits[b],lengths)
            if a=="r176" and b in ("r161","r177"):
                assert modes[a]==modes[b]
                ids=np.random.default_rng(96).integers(45,size=(10000,45))
                diff=(bits[a]-bits[b]).reshape(45,-1).sum(1)
                denom=lengths.reshape(45,-1).sum(1)
                assert denom.sum()==262007 and (denom>0).all()
                print("Bonferroni paired 97.5%",np.quantile(
                    diff[ids].sum(1)/denom[ids].sum(1),[.0125,.9875]))
            if (a in ("r152","r153") and b=="r140") or (a=="r164" and b in ("r165","r161")):
                assert modes[a]==modes[b]
                head=np.unpackbits(np.frombuffer(modes[a],np.uint8))[val.numpy()].astype(bool)
                assert head.any() and not head.all()
                for label,sel in (("head",head),("tail",~head)):
                    print(a.upper(),"minus",b,label,"contribution, all bytes")
                    report((bits[a]-bits[b])*sel,lengths)
            if (a,b)==("r146","r140"):
                assert modes[a][:128]==modes[b]
                selected=np.unpackbits(np.frombuffer(modes[a][128:],np.uint8)).astype(bool)
                assert selected.sum()==192
                print("R146 minus R140 selected contribution, all bytes")
                report((bits[a]-bits[b])*selected[val.numpy()],lengths)
            if (a,b)==("r142","r140"):
                assert modes[a]==modes[b]
                tail=np.unpackbits(np.frombuffer(modes[a],np.uint8))[val.numpy()]==0
                assert tail.any() and not tail.all()
                print("R142 minus R140 tail contribution, all bytes")
                report((bits[a]-bits[b])*tail,lengths)


if __name__=="__main__":
    assert len(sys.argv) in (2,4,6,8)
    main(Path(sys.argv[1]),*zip(sys.argv[2::2],sys.argv[3::2]))
