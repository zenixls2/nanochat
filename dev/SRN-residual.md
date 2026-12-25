# R56: residual reads with an EM-compatible evidence tilt

Retain the R55 four forced filters, Gibbs weights and training-only
calibration. Use a fixed read probability a=1/8 throughout. With prefix
table H and site queries Q, the additive read is B=(1-a)I+aQH. Three
steps retain at least (7/8)^3 of the original site through identity paths.

For the multiplicative experiment let s_j be a learned Bernoulli
probability indexed by the last visible input and destination j.
Use P_ij=B_ij s_j / Z_i, Z=B s. This applies softmax(log B_i + log s)
to each source separately. A global tilt of the mixed belief would
renormalize across sources, breaking linear HMM propagation. The two
tilts agree for a point source but generally differ. This variant adds
vocab × sites parameters. Both branches retain the same prefix query.

Draw from B until accepted with probability s_j. For source message f
and likelihood u on the next state, the accepted joint mass is
`(f_i/Z_i) B_ij s_j u_j`. Source occupancy is `m=f*(P u)`.
Conditional on source i, the expected number of rejected proposals
to j before success is `B_ij (1-s_j)/Z_i`, independent of the accepted
destination (geometric sum). Thus the two sufficient-statistic passes
use outer factors `(f/Z,s*u)` and `(m/Z,1-s)`. For either pair (l,r),
add `a Q * outer(l,Hr)` to query credit and `a outer(lQ,r)` to the
H adjoint; destination totals are `(l B)*r`. Only accepted paths
propagate to the next depth. Use the R54 reverse prefix sums on the
combined adjoint. Fit s by smoothed accepted / proposed counts clipped
to [.1,.9], bounding expected proposals by ten. All rejection counts
are integrated analytically. No sampling or dense site matrices.
Online averaging, conditional key updates and GIS retain R55's lack of
a monotonic training guarantee.

Compare matched WikiText-2 runs, full forced-depth filters, the same
trained weights with the residual disabled, and remote pair swaps.

## Results

`MODEL=srn-mac bash runs/speedrun.sh --data DATA --output NEW --bpe
--steps 1024 --emission both --loop additive` or `--loop multiplicative`.
Local runs went through the workspace integrity and memory guards.
Same 2,097,152 training targets, 65,405 validation bytes, one seed.
Forced columns rerun the full filter at one depth throughout.

|variant|weights|calibrated BPB|0|1|2|3|SRN seconds|sampled RSS MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|additive|288064|2.85500|2.83410|2.85127|2.86864|2.88541|56.54|643|
|multiplicative|386368|2.76121|2.79327|2.77164|2.75918|2.75128|75.10|618|

Depth usage (%) was 31/27/23/19 and 11/21/30/38 respectively.
With the same predictive prior, successive reads saved .03823, .02225,
.01394 BPB for the tilted model. Neutralizing s at inference gave 2.83575;
also setting a=1 gave 3.03072. These interventions do not control for the
extra 98,304 learned local coefficients. Both mixtures scored 0/512 on
paired two-hop flips. Lag-32 swap cost was .000129 ± .000239 and
.000062 ± .000645 BPB (one block jackknife SE). Additional reads improve
the tilted model's prediction; evidence for long-range composition is absent.
R15 (2.73385) and paired GPT (2.34614) remain ahead.

Checks include independent dense powers, shifted targets, finite differences
for Q/K/V and acceptance logits, causal prefix intervention, isolation from
GPT and checkpoint replay. Tiny fixtures do not certify every input.
