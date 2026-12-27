# R73: changing the optimizer while holding R72-W inference fixed

Baseline tag `r72w-em-baseline` (97f2e7f). The original EM trainer,
model, inference and scoring stay in place. BP is a separate opt-in
trainer; both export the same `Vector(32)` state dict. Use `r72wide`
for the previous run and `r73bp` for BP. Never overwrite an existing run.
To inspect the exact prior tree independently:
`git worktree add --detach ../nanochat-r72w r72w-em-baseline`.

For observed token y, prefix gate G and base B, let
e_j = B[j,y] G[y] / sum_v B[j,v]G[v]. Compute
u = P_0 ... P_(D-1) e with the original signed-vector updates. Given
the outer prior p over 5×16 states, the scale is z=p·tile(u,5).
Update p'=normalize(p*tile(u,5)) A with A[(k,i),(l,j)]=T[k,i,j]S[j,k,l].
Minimize -mean(log z) by reverse-mode differentiation through all
64 positions, all D inner steps, and the prefix scans. In particular,
du_l=(dP_l)u_(l+1)+P_l du_(l+1) includes derivatives through the
recurrent vector offsets that were fixed during the EM surrogate.
No estimated states, hard path selections, auxiliary targets or task heads.

Parameterize stochastic rows by softmax, accept by .1+.8 sigmoid and
positive gate rows by shifted exponentials (row scale cancels). Use
Adam, no decay, peak LR .01, 512-update warmup and cosine to .001.
This compares training recipes; it does not isolate each optimizer choice.
The inactive clock and history remain unchanged. Require likelihood and
gradient agreement with PyTorch autograd on the original prediction path
at nonconstant acceptance, plus causal and checkpoint tests before scoring.
Validation uses only the original prediction path. Same split, initial
probabilities within FP32 tolerance, depth draws and fixed-16 evaluation.

## R73 completed

At 48,397 updates the R72-W architecture reached 2.61983341 BPB with BP
vs 3.00255973 with its EM recipe (12.75% lower). The final checkpoint was
also the best recorded. Both replays passed. Update time 2,089.43 s,
sampled peak RSS 561.9 MiB. Remote permutation changed predictions by TV
.0400825 but changed loss by −.00006244 bits/token. Sensitivity increased;
the perturbation gives no evidence of useful remote prediction on average.

## R59 BP control

`r59bp` keeps Q, K and V static across rounds **at each prefix**.
Use u=P^D e, differentiating every occurrence of P, including through
prefix sums and acceptance normalization. D=0 gives identity. The original
R59 `run` assumes positive depth, so the gradient check uses it at
1, 4, 16 and explicit identity at zero. The matrix-power evaluation
must reproduce that recurrent readout under asymmetric weights.
The checkpoint uses R59 `Residual` keys, with no vector table or history.
Do not call its default clock mixture for fixed-depth scores; use
`scripts.srn_adaptive.run(m,x,16)[0]`. The training and export schedules
match R73. Compare terminal BPB at the same target count. R59 EM used
running sufficient statistics while R72-W used a damped batch surrogate,
so the two EM results alone cannot isolate the effect of the vector loop.

## R59 BP result

Guarded split, gradient, causal, EM-switch and replay checks passed.
At 99,117,056 targets, best and final coincide at 2.62007748 BPB vs
2.770771 for R59 EM. Update time 461.76 s (4.53× the update throughput
of R73, excluding validation and preparation); sampled peak RSS 545.2 MiB.
Remote permutation Δ +.00066911 bits/token, TV .0378299. The R73 advantage
is .00024408 BPB on this single seed. This does not establish statistical
equivalence, a decoding speedup or a general result about dynamic attention.

## R73 training review and compiled path

The dynamic loop was rebuilding the autodiff graph and optimizer in Python
on every batch. It read the same base key/value rows each round, built
three separate reductions of every 32-vector and expanded the posterior
likelihood separately at each of 64 positions. The forced depths change,
but the production shapes and the set of depths (0–16) are fixed.

`CompiledAdam` caches a pure forward/backward/update graph per depth.
Parameters, first/second moments, learning rate and bias corrections are
explicit inputs. `packed_inputs` constructs time-major FP32 features without
Torch one-hot allocation. `prefix_kernel`, `read_kernels`, `loss` and
`adam_update` separate the causal memory, path transport, normalized
sequence objective and optimizer. Keep the FP32, full BPTT and synchronized
finite-loss check. There is no truncation or reuse of a previous layer's
dynamic kernel. The zero vector at round zero avoids a redundant product.

For eight banks b of four coordinates, let E stack eight I4 blocks and
F stack gain[b] I4. One matrix product h [E,F]/8 gives the query offsets
and the weighted offsets for the key. The mean over the four query
coordinates also gives the value offset. The drive expands via Fᵀ.
These constant matrices introduce no trained parameters. Regrouping sums
can change FP32 rounding.

Use `r73fast` for a new full run, `r73bp` for eager training, `r73packed`
for a paired timing run (fresh output directories). The preflight compares
packed inputs exactly, checks a suffix intervention on the MLX prefix kernel
and its derivatives, checks losses and gradients on 32×64 batches at depths
0/7/16, and checks Adam parameters and moments across 7/0/7/16/1 updates.
The old PyTorch oracle, split hashes and scoring remain in use.

On M3, ClimbMix first 320 updates, eager first, identical depth draws:

| Paired trial | Eager tok/s | Compiled tok/s | Eager 320 s | Compiled 320 s |
|---|---:|---:|---:|---:|
| Initial compilation and invariant reads | 43,888 | 55,001 | 15.18 | 18.29 |
| Combined projections | 39,587 | 59,797 | 16.53 | 13.63 |

Throughput measures the last 256 steps. Total update time includes graph
creation, excluding preflight, disk preparation and validation. Both arms
ended each trial at batch NLL 5.71650887. Single-run timing varies with
system load. These measurements preceded the final extraction of common
kernel and optimizer helpers.

### Full shard after refactoring

Same fresh initialization, 48,397 updates (99,117,056 targets), ClimbMix
shard 00000 on M3. Times are accumulated training seconds; throughput
includes compilation and excludes validation and preparation.

| Run | Seconds | Targets/s | Sampled peak RSS MiB | Validation BPB |
|---|---:|---:|---:|---:|
| r73bp | 2089.43 | 47.44k | 561.9 | 2.619833407 |
| r73fast | 1315.36 | 75.35k | 576.1 | 2.619833499 |

The compiled run used 37.0% less training time (1.59× throughput) with
14.2 MiB more sampled process RSS. The guarded preflight and both best
and final checkpoint replays passed. Best and final matched within each
run; the two runs have different weight hashes. The BPB difference of
9.14e-8 is small on this split; this single pair does not establish
bitwise equivalence or a speedup on other hardware.
