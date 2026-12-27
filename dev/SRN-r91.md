# R91: scalar memory alongside an orthogonal skip

Start from the same causal stem, data, four exits and two transported
probabilities as R90. For each position set L0 = log RMSε(stem), then
use s_i=(L_i−c_i)/4. The five centers are trainable on training data only;
the fixed divisor replaces a batch standard deviation to avoid batch
dependence and small-variance amplification. No tanh. The shared update
with u=RMSNorm(h) is

    [q,k] = u Wqk + s_i bqk;  v = u Wv
    L' = L + u w / sqrt(32)
    h' = R(a) h + λ_i (block(h,attention) − h)

R is sixteen planar rotations with cos=(1−a²)/(1+a²), sin=2a/(1+a²).
λ is one on the first read and learned on subsequent reads. L records
the original log radius plus learned innovations; it need not equal the
log radius of h'. Both directional views receive s' b_out before fusion.
No projected-out direction is discarded from the residual stream.
Direct scalar derivative is one at fixed h. Indirect dependencies via
attention and the next direction preclude a global stability guarantee.

Test zero Q lift, zero K lift, zero readout lift, no innovations and identity
rotation separately with frozen weights. Compare to a matched fresh R90
run; none of these interventions estimates retrained performance. Keep
all four depths and both masses. No enumeration claim beyond finite
endpoint transport. Review graph transfer and local stability independently.
