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

## Results

122,104 parameters; 48,000 × 2048 targets; training 841.32 s, warm
117,371 targets/s, sampled RSS 548.1 MiB. Initial 3.9571462 BPB. Replayed
`exits.npz` SHA256 `f1d3aa15eb7013f27f2ec4003f4088427486fde9658868a681b81346e68c0d23`.
Intact / remove Q lift / K lift / answer lift / writes / turn:
2.114024 / 2.126533 / 2.114884 / 2.421619 / 2.128952 / 2.242708.
R90 scored 2.111461. Interventions measure dependence, not net gains.

Conditional last-row 33D Jacobian, vector co-ordinates in units of
incoming RMS on both sides and scalar in log units. Median min/mid/max
over 8 random sequences × 4 chunks: D1 .029/1.330/21.260, D2
.295/.994/3.251, D3 .541/.998/1.777, D4 .664/.999/1.480.
Direct scalar finite difference .99993. These are not the spectrum of
the end-to-end map. R90 measured only 32 coordinates.

On frozen graph queries scalar SD grows .000518→.001610. Four-hop
destination swap absolute scalar effect .0000479→.0000763; irrelevant
edit .0000299→.0000364. Directional swap RMS falls .000126→.0000754.
One-hop irrelevant edits still have larger mean scalar effects than swaps.
Original / NLL / paired: 498/649/644 correct of 2048, 0/4/6 strict of
512, reworded strict 0/5/6, original full-vocabulary strict 0/1/0,
reworded full-vocabulary strict all zero. No robust binding evidence.
Guarded integrity passed including causal replay, gradient checks, split
and graph disjointness, batch permutation, and checkpoint reload. Single
seed and reused validation; no claim of statistical superiority.
