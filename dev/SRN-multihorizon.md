# R62: conditional multi-horizon training

For a fixed observed prefix x and offsets H=(1,2,4,8,16,32,64) maximize
the **mean of separate log probabilities** log p(y_k | x). No y_j is
fed into a different horizon. The shared predictive sweep is the R62-B
kernel. EM's missing-data identity gives the conditional score as the
posterior expected complete score given x,y_k minus that given x. This
subtraction rules out the ordinary positive-count M-step. We use signed
expected statistics and a damped log-weight update. This is conditional
score learning, not an EM monotonicity claim, and uses no autograd.

Write J=U.T*(G.T@(W/Z)), Wnext=JT. B is the derivative of later log
probabilities with respect to Wnext, initially zero. In reverse order:

    H_T += J.T @ B
    L = B @ T.T + onehot(y_k)[:,None]/(|H| p_k)  [second term only at k in H]
    Bprev = G @ (U.T*L) / Z
    empirical_U += (J*L).T
    empirical_G += G*((W/Z) @ (U.T*L).T)
    exposure += W*Bprev

Subtract model counts once, as in R60, using total exposure. To carry the
score through an observed prefix token v, write r=p*e_v, c=sum r,
p'=rT/c. Given column b for p', use d=(b-p'b)/c; add outer(r,d) to H_T,
and r*(Td) to observed emission credit and exposure; bprev=e_v*(Td).
This centering accounts for the conditional prefix denominator. For T=CP
the marked base transition counts are P*(C.T@H_T@C.T)/rho, reduced over
the other factors and projected onto each stochastic row's logits. Use
the same logit projection for pi. Joint beliefs and outer products here
refer to the existing finite R61 model; differentiation through the
geometric sum uses its infinite limit, within the R61 cutoff precision.

The pilot compares two fresh loads of R61 on identical anchor windows,
with either H={1} or the seven offsets. Freeze the candidate step schedule
before validation. All windows are additionally drawn from training
material already seen during R61. Validation has been used for research
and is not an untouched benchmark.

See [conditional cancellation](SRN-horizon-conditional.md) and
[shared reverse sweep](SRN-horizon-adjoint.md). Run the guarded
`nano_research.py r62climb` and `nano_research.py r62control` entries.
The latter is a post-hoc step-size check. Each loads the same hash-pinned
R61, verifies R59 stream and tokenizer digests and uses the same 512
random non-overlapping 80-token training windows (seed 62). Each window
gives one update after 16 prefix tokens; intermediate labels are never
consumed. Rate decays as initial / sqrt(1+step/256). Both arms use the
same update rule, with different numbers of supervised offsets. No
automatic differentiation. The linear sweep stores 64 pairs of messages;
training storage grows with depth, unlike streaming inference.

| Offsets | Initial rate | Full validation BPB | Mean bits/endpoint |
|---|---:|---:|---:|
| R61 unchanged | — | 3.089545 | 8.826859 |
| 1 | .2 | 3.252631 | 9.180272 |
| seven | .2 | 3.128609 | 8.911156 |
| 1 | .2/7 | 3.106758 | 8.865929 |
| 1 | .01 | 3.095087 | 8.839355 |
| seven | .01 | 3.091475 | 8.831097 |

BPB uses 262,007 bytes. The endpoint metric uses every tenth disjoint
80-token validation window (130 anchors) and equal weight over offsets.
Seven beats one at equal initial rates, but loses against unchanged R61
at every offset. A single-offset rate matched to the direct first term
(.2/7) beats the seven-offset .2 run. This does not demonstrate better
long-range reasoning. Keep R61. Training plus save/reload took about
60.5 s vs 3.15 s, peak MLX 245 MiB and worker RSS at most 521 MiB.
Integrity gates passed before each run; dense FP64 finite differences
across all four parameter blocks on a tiny case differed by at most
1.32e-7. Single shared scores also matched the mean of independent scores.
This pilot has one seed and reused validation; no claim of full retraining.
