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
