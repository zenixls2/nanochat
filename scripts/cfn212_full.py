"""Fixed 48k endpoint for the R212 free96 capacity control."""
from pathlib import Path
import sys
import mlx.core as mx
from scripts import cfn212 as screen
from scripts.cfn105_train import shared, train, score
from nanochat.cfn_wide import loss, adam_update
from nanochat.cfn_grouped import rate


def setup():
    return screen.setup("xor8","free96",None)


class Free:
    def __init__(self):
        self.params,self.unpack=setup()
        self.m={k:mx.zeros_like(a) for k,a in self.params.items()}
        self.v=self.m.copy()

    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            a,g=mx.value_and_grad(lambda w:loss(self.unpack(w),x,y))(p)
            return a,*adam_update(p,m,v,g,rate(lr,True),c1,c2)
        return step


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    _,unpack=setup()
    train(data,out,Free,screen.check,48000,lambda p,*args:score(unpack(p),*args),prepare_data=shared)
