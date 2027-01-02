"""Fixed final estimator for R262 Adam; no evaluation or data access."""
import mlx.core as mx
import numpy as np


def sample_index(i):
    return (i-45952)//16 if 45952<i<=48000 and i%16==0 else 0


@mx.compile
def update(mean,current,count):
    return mean+(current-mean)/count


def check_average(flat,view,p):
    steps=[i for i in range(1,48001) if sample_index(i)]
    assert steps==list(range(45968,48001,16))
    assert list(map(sample_index,steps))==list(range(1,129))
    recovered=view(flat(p))
    assert recovered.keys()==p.keys()
    assert all(mx.array_equal(v,recovered[k]).item() for k,v in p.items())
    rows=np.random.default_rng(107).standard_normal((128,37)).astype("f")
    mean=mx.array(rows[0])
    for i,row in zip(steps[1:],rows[1:],strict=True):
        mean=update(mean,mx.array(row),mx.array(sample_index(i),mx.float32))
    np.testing.assert_allclose(np.asarray(mean),rows.mean(0,dtype=np.float64),atol=2e-7,rtol=0)
    print("PASS tail schedule, FP32 layout and independent FP64 mean",flush=True)
