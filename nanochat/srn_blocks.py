"""Small exact-algebra reference for replay with known evidence factors."""
import torch


def combine(left,right):
    a,s = left
    b,t = right
    product = a@b
    scale = product.max()
    if not torch.isfinite(scale) or scale <= 0:
        raise ArithmeticError("unrepresentable block likelihood")
    return product/scale,s+t+scale.log()


def compile_block(factors):
    if not factors:
        raise ValueError("empty block")
    level = [(m,m.new_zeros(())) for m in factors]
    while len(level)>1:
        pairs = [combine(a,b) for a,b in zip(level[::2],level[1::2])]
        level = pairs + (level[-1:] if len(level)%2 else [])
    return level[0]


def power(factor,steps):
    if steps < 1:
        raise ValueError("positive integer required")
    block = factor,factor.new_zeros(())
    out = None
    while steps:
        if steps & 1:
            out = block if out is None else combine(out,block)
        steps >>= 1
        if steps:
            block = combine(block,block)
    return out
