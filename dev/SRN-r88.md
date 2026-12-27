# R88: fuse reasoning states before reading the answer

Fix the R85 weights schema, initialization, depth schedule and LastKV
commit rule. Replace its depth mixture objective with ordinary likelihood
of two fused branches. Let `v[d,b]` be the normalized short-corrected
state for branch zero, or normalized recurrent state for branch one.
Let `a[d,b] = pi[d] r[d,b]` where r is the unpruned two-state Markov
propagation through round d. Write `m[b]=sum_d a[d,b]` and
`w[d,b]=a[d,b]/m[b]`. For each branch form

    t[d] = w[d,b] v[d,b]
    h = sum_d t[d]
    f = h + 0.125 (h² − sum_d t[d]²).

The correction is twice a sum of coordinatewise pair products times
0.125. Evaluate it in linear work in depth. Project f with the existing
branch matrix and tied embedding, add the same token gate, normalize
inside each branch, then marginalize with m. At zero interaction this
is a logarithmic pool within each branch. For logits (0,1,-3) and
(0,-3,1), every probability mixture loses on class one to at least
one other class, but mean logits win on class one. This removes a
specific geometric obstruction and does not imply universal dominance.

The reasoning states and cache never consume the fused answer. All
two-state path masses at each depth are retained up to floating point.
The fusion defines a new model, not an exact marginal of R85's output
distributions or a merger of distinct future caches. Use gradient
checks against explicit pairs and standard softmax, perturb future
inputs and compare final trained weights with the interaction disabled.

## Protocol

`scripts/srn_r88.py` reports BPB in order **trained gain +.125, zero,
−.125**, all with D4 commit. The interventions use the same trained
weights; they do not estimate the best separately trained additive model.
The first 1,024 steps yielded 2.571078 / 2.572281 / 2.578382 from
3.957146, with warm throughput 116,650 targets/s. Initialization uses
the R85 constructor, no checkpoint. This jointly changes the prediction
rule and objective: the prior floor stays, the posterior loss floor is
gone. See [separation and limits](SRN-r88-fusion.md).

Follow-up `scripts/srn_r88_pairs.py` uses two independent copies of the
completed language weights with the same 8,192 generated four-prompt
training groups (1,024 updates of eight groups), Adam at .001 and
either full-vocabulary CE alone or CE plus .25 times the paired softplus
with margin 1 from the [evidence proposal](SRN-r88-evidence.md).
No model input contains the external candidate set or identifies which
prompts form pairs. Report both R87 prompts and a fresh query wording
with fresh graph draws. Same edge syntax and hop range throughout.
Measure signed odds changes and hidden RMS changes at the query boundary.
An edit changes two destinations while the irrelevant control changes
one; distances alone cannot establish reasoning.
