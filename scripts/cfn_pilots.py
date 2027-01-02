"""Six read-only diagnostics of one frozen model and one training suffix batch."""
import json
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn_stability import build,check,digest,fields,predict,objective
from scripts import (cfn_pilot_adjoint,cfn_pilot_unitary,cfn_pilot_dual,
                     cfn_pilot_control,cfn_pilot_fisher,cfn_pilot_paths)


def inspect(layer,*args):
    for a in args:
        assert a.shape==(64,32,4,24) and a.dtype==np.float64 and np.isfinite(a).all()
        a.setflags(write=False)
    for module in (cfn_pilot_adjoint,cfn_pilot_unitary,cfn_pilot_dual,
                   cfn_pilot_control,cfn_pilot_fisher,cfn_pilot_paths):
        result=module.pilot(*args)
        print(layer,module.__name__,json.dumps(result,default=float,allow_nan=False),flush=True)
        if module is cfn_pilot_adjoint:
            assert max(result["dB_rel_l2"],result["dV_rel_l2"])<=1e-11
        if module is cfn_pilot_dual:
            assert max(result["read_rel_l2"],result["dv_rel_l2"])<=1e-12
        if module is cfn_pilot_control:
            assert result["grad_l2"]>0 and result["fd_rel64"]<1e-6 and result["suffix_rel64"]<1e-10
        if module is cfn_pilot_fisher:
            assert result["qfi_global_abs_max"]<1e-12
            assert max(v for k,v in result.items() if "_control_" in k)<1e-6


def main(data):
    mx.set_cache_limit(48<<20)
    src=data/"r236a/exits.npz"
    cache=data/"r93control/train.u16"
    assert digest(src)=="c2d442d5683cf4b48e15a402c0bc9231b904ec7eb30b549294dbba0acc794dc9"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p,decode=build(233)
    check(p,decode)
    raw=mx.load(str(src))
    assert {k:(v.shape,v.dtype) for k,v in raw.items()}=={k:(v.shape,v.dtype) for k,v in p.items()}
    z=decode(raw)
    ids=np.fromfile(cache,dtype="<u2",offset=2*(48000*2048+4096),count=2048)
    assert ids.size==2048 and ids.max()<1015
    y=mx.array(ids.reshape(32,64).T.astype("i"))
    x=mx.concatenate([mx.full((1,32),1015,mx.int32),y[:-1]])
    assert mx.array_equal(x[1:],y[:-1]).item()
    pr=predict(z,x)
    ref=-mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean().item()
    assert abs(ref-objective(z,x,y).item())<2e-5
    alt=mx.concatenate([x[:32],(x[32:]+47)%1015])
    assert mx.max(mx.abs(pr[:,:32]-predict(z,alt)[:,:32])).item()<1e-5
    assert mx.max(mx.abs(pr-predict(dict(z,read1=mx.zeros_like(z["read1"])),x))).item()>1e-5
    print("PASS pinned weights, shifted training suffix CE, causal and read intervention",flush=True)
    fields(z,x,y,inspect)
    assert digest(src)=="c2d442d5683cf4b48e15a402c0bc9231b904ec7eb30b549294dbba0acc794dc9"
    print("PASS six pilots across all three layers",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
