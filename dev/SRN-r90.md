# R90: retaining scale in a shared evidence loop

For width d, r²=mean(h²)+ε, u=h/r. In exact arithmetic with ε>0,
h=u sqrt(ε/(1−mean(u²))). The radial derivative ε/r³ compared with the
tangential 1/r gives a condition number r²/ε. Near the unit RMS sphere
rounding can destroy the inverse. Keep the pre-normalization radius instead:
s(h)=tanh(log(r)/4). For h≠0 the direction plus s determines h in real
arithmetic. The derivative with respect to log r is (1−s²)/4.

In the shared block add s times a learned 16-vector to Q,K; leave V
directional. Keep the first read's causal evidence and use only that bank
for later reads. Continue to commit LastKV for the next chunk. For each
of four depths and two views retain the direction and add s times one
shared 32-vector before R88 moment fusion. The routing probabilities use
directions only. Every depth/site joint mass survives to fusion. This is
exact for the specified two-moment readout, not arbitrary path recovery.
Zero lifts recover R89 fixed reads at identical damping. No identity
Jacobian guarantee follows: the residual update still depends on attention
and the FFN. Measure local singular values separately.

Train all weights from scratch on the R89 stream. Predeclare frozen
interventions: full, zero QK lift, zero answer lift, zero both. They test
dependence, not the performance of separately retrained model families.

## Results

122,051 parameters, 48,000 updates / 98,304,000 targets, identical R89
start 3.9571462 BPB. Training took 871.54 s at 113,037 warm targets/s,
536.3 MiB sampled peak RSS. Replayed `exits.npz` SHA256
`b87a87738411c12c5d50fa87b2a7429f3e07d57de1e7671705f9c96b4a3ac024`.
On the reused 262,007 validation bytes the four interventions score
2.111461 / 2.123139 / 13.494896 / 13.568895. R89 scored 2.111192.

Follow-up `scripts/srn_r90_bias.py` holds QK intact, replaces output
scalars with depth/view means from 32,768 training positions. Intact /
only short varying / only plain varying / neither varying:
2.111461 / 2.112354 / 2.111600 / 2.112484. Short branch mean rises from
.97029 to .98821, SD falls .01228 to .00178. Most zeroing damage reflects
loss of an offset. This control does not separate Q from K.

`scripts/srn_r90_pairs.py`: conditional last-row Jacobian median
(smallest, median, largest) singular values D1 (.044,1.219,13.12),
D4 (.597,.998,1.673), eight random sequences × four chunks. Four-hop
destination edits change bounded radius by 9.85e−6 at D1 and 1.93e−6 at
D4. Frozen / NLL / paired: 491 / 786 / 745 hits of 2048; strict groups
0 / 6 / 7 of 512, reworded 0 / 1 / 0, original full vocabulary strict
0 / 1 / 0. No robust transfer. Guarded integrity checks passed including
gradient, suffix, immutable evidence, token replay and graph separation.
Single seed, synthetic groups and repeated validation limit inference.
