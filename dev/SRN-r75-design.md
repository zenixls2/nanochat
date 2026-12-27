# R75 alternative (not run): can the controller help predict the token?

For the implemented site-vector experiment see [R75](SRN-r75.md).

Design only. [R74](SRN-r74.md) retained an 80-state filter but broadcast
the same 16 likelihoods to each of five controllers. Test whether tying
those rows loses predictive information. Hold the two-refresh rule fixed;
changing transport depth or the transition at the same time would obscure
the emission comparison.

## Causal likelihood

Suppress batch indices. At step t, `x[t]` is BOS or `y[t-1]`. Compute the
positive vocabulary gate `g = exp(features(x) @ log(gate))` and stochastic
read product `P` using only `x[:t+1]`. For depth 0 use I, for 1 use P1,
otherwise use `P1 @ P2^(D-1)` (matrix power). Let `r[a,i]` be the predictive
prior on controller a and starting site i, initially pi. Give each pair
of controller and read endpoint j a vocabulary row `B[a,j,:]`.

```
Z[a,j]     = sum_v B[a,j,v] g[v]
E[a,j,v]   = B[a,j,v] g[v] / Z[a,j]
L[a,i,v]   = sum_j P[i,j] E[a,j,v]
p_t(v)     = sum_{a,i} r[a,i] L[a,i,v]
```

This marginalizes the joint mass `r[a,i] P[i,j] E[a,j,v]`. Summing over
v eliminates E, then summing over j eliminates P, leaving unit prior
mass. Normalize **before** transport: dividing a transported numerator by
a transported denominator would reweight endpoints by Z. The read endpoint
is temporary. Preserve R74's transition from the starting state:

```
u[a,:]     = P @ (B[a,:,y[t]] / Z[a,:])       # column per controller
c          = sum_{a,i} r[a,i] u[a,i]
f[a,i]     = r[a,i] u[a,i] / c
r_next[b,k]= sum_{a,i} f[a,i] T[a,i,k] S[k,a,b]
log p(y)   = sum_t (log c_t + log g_t[y[t]])
```

The observed gate cancels in f because it is common to all states. Count
it once in the score. Skip the terminal transition. Propagate gradients
through Z, the normalized filter and every reuse of P2. Compute all Z
with a flattened `(80,V)` table, gather only the observed columns, and
apply each read in reverse depth order to a `(16,5)` matrix. Restore
controller-major order `16*a+i` before filtering. No `(T,Batch,80,V)`
activation is needed. With tied rows the columns coincide and this reduces
to `nanochat/srn_backprop.py:loss`; gradients of the tied table equal the
sum of the five independent row gradients at equality.

## Controls and budgets

Count optimized scalars, including redundant logits. With vocabulary V,
gate width F and R74 shapes the common cost excluding emissions is
`80 + 5*16² + 16*5² + 16*4 + (4+16+16+F)*V` for pi, T, S, query,
key, value, acceptance and gate respectively. Verify against actual
parameter shapes for each small run. Fixed projections and optimizer
moments are separate. For V=1024 and F=66 this gives 106,272 shared
scalars; add the following emission costs:

| Arm | Emission logits before vocabulary softmax | Scalars | Example total |
|---|---|---:|---:|
| R74 | `h[j,v]` | 16V | 122,656 |
| Additive | `h[j,v]+d[a,v]`, `d[0,:]=0` fixed | 20V | 126,752 |
| Joint | `h[a,j,v]` | 80V | 188,192 |

Joint adds 64V scalars (64(V−1) additional row contrasts). Additive tests
whether controller-wide vocabulary preferences suffice without a separate
interaction per site. Initialize from the same fresh site logits with zero
offsets or copied rows; preserve the same asymmetric pi and transition
draws. Verify initial predictive parity. Copied rows train independently;
Adam on separate gradients need not follow Adam on their sum.

For an equal-count comparison use the same 80 rows but select the bank
by a fixed causal context, e.g. `x[t] mod 5`, shared across controllers.
Predeclare the partition, report bank occupancy and retain the same gate.
This compares controller conditioning to observable routing; sparse bank
updates and token-ID conventions confound attribution. A second, near-budget
option factors joint logits as `(80,R) @ (R,V)` costing `R*(80+V)`;
at V=1024, R=15 costs 16,560 versus 16,384 baseline. This imposes a rank
constraint and generally cannot reproduce the initial baseline exactly.
Report initial BPB and actual counts. Tiling tied parameters or padding
with unused weights provides no extra learned capacity.

## Required checks before scoring

* Extend guarded integrity coverage to each new training, export, inference,
  routing and scoring path before any run. Review data provenance, split
  isolation, MATH-500 exclusion and checkpoint identity. Follow the root
  one-worker guard for every run; stop on missing coverage or failure.
  Only learned-weight predictions qualify. Keep reference computations
  and negative controls inside integrity checks.
* Change `y[t:]` including the current target, rebuild shifted inputs and
  compare **all vocabulary probabilities** through t, plus features, gate,
  reads, bank selection, Z and pre-observation prior. The gathered score
  and posterior at t may change. Verify BOS overwrites the rolled final
  token, reset all state per sequence, and perturb neighboring examples.
  Match streaming predictions to batched teacher forcing. No future-derived
  routing, depth choice, backward-smoothed state or target-dependent masks.
* On tiny nonuniform weights enumerate endpoints, tokens and short state
  paths independently. Check unit mass, positive finite scales, likelihood,
  gradients and checkpoint replay at depths 0/1/2/7/16, including T=1,
  repeated tokens, tied parity and deliberately distinct controller rows.
  Verify changing learned rows changes predictions. Check that scoring
  consumes the exported joint weights without fallback to the tied model.

## Reading a pilot

Pair fresh seeds, batches, optimizer schedule, sampled depths, update
counts, sequence boundaries and validation bytes across arms. Use a fixed
endpoint and the same capped evaluator at D=16. Report total NLL divided
by `ln(2) * total scored bytes`, paired BPB differences, cold time, warm
targets/s and peak memory separately. For a 320-update replication use
steps 65–320 for warm throughput. Also compare at equal wall time if
claiming efficiency. More rows increase vocabulary normalization work.

R74's 320-update cap-trained 3.287522 BPB used **full refresh evaluation**;
its 2.62290414 BPB used capped evaluation after 48,397 updates. Neither
serves as the paired small-run control. A short run ends inside the
512-update warmup of the original schedule. Treat single-seed differences
as exploratory, reserve untouched data for confirmation, and distinguish
teacher-forced throughput from decoding speed. A joint win over tied alone
cannot separate extra parameters from controller information.
