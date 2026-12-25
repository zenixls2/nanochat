# R57: certify a fixed-depth optimum on a finite corpus

At each observed prefix t, P_t is fixed independently of inner depth.
Let u_t be the column of site emission probabilities for the observed
target. The depth-d observation vector is v_td=P_t^d u_t. For every
n>=d, every component of v_tn lies between min(v_td) and max(v_td),
by row stochasticity. This is true even if the predictive site prior
changes completely. Thus all deeper models' BPB is bounded below by
`-sum_t log2(max(v_td))/bytes`. A tighter bound propagates the
componentwise envelope through the entire positive outer HMM.
If the lower bound exceeds the best measured BPB, no unseen integer
depth can beat that depth. This statement concerns one frozen model,
one corpus and a common forced depth. It does not select a depth
for unseen data or certify adaptive policies. FP64 checks are numerical,
not outward-rounded interval proofs.

For a distribution-free smoothing estimate use common row mass
`c=sum_j min_i P_ij`. Every pair of initial beliefs contracts in TV
by at most `(1-c)^d` after d steps. This bound gives a sufficient
depth for forgetting initial differences at the same prefix, not an
optimal number of useful reads. Changing the prefix changes P itself.

## Frozen R56-M, WikiText-2

`scripts/srn_horizon.py` restores the reviewed tokenizer and tilted
checkpoint, evaluates 414 rows (65,405 bytes), and computes all integer
depths 0–144. The minimum is 2.74059361 at 8 (7: 2.74075751,
9: 2.74084029). From 102 onward the lower bound is 2.74117558 or
higher. Depth 144 scores 2.75261016. For TV ≤ .01 the sufficient
depths across positions are 38 / 87 / 109 / 171 (min/median/p90/max).
The 0–3 trained depths are extrapolated with the same read operator.
The minimum is selected on validation. Adjacent differences are tiny;
this does not imply an optimal depth of eight on new sequences.
