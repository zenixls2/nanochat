# R80 — moving the mixture inside the network

Protocol before training. Keep R78 Mix and [R79's fused loss](SRN-r79.md)
as a from-scratch reference. Compare three interventions and their union:

* A: two rank-4 nonlinear residuals `d_i=tanh(h1 U_i) V_i` after the
  first causal block. Carry the two vectors separately into the output.
* E: branch 0 replaces the 48-position local read at block two with a
  12-position read. Both include older kernel memory. The common feedforward
  still uses the 48-position read. This is a residual correction only.
* C: propagate mass between layers. At layer one use `s_i=h1+d_i`,
  `a=softmax(h1 W)`, `e_i=sigmoid(s_i w)`, `r_i=a_i e_i/sum(a e)`.
  This is a posterior given an auxiliary acceptance event, computed only
  from shifted input. It is not a posterior conditioned on the target.
  Let `v_j=rms(h2+d_j+read_delta_j)` and `t` be the common output route
  logit. The two transition rows give `A_i0=sigmoid(t+s_i u_i)`,
  `A_i1=1-A_i0`. Output `sum_ij r_i A_ij softmax(g+v_j O_j E^T)`.
  Without C both rows are identical. Without A, use distinct acceptance
  vectors w_i so the observations still distinguish the states.

The four paths can be summed by destination since emissions there depend
on j and the common input alone. No pruning is needed. This preserves the
defined next-token law, not arbitrary path-specific continuous states.
Each observed prefix starts a new two-layer calculation. See
[bounds](SRN-r80-capacity.md) and [choice audit](SRN-r80-counterfactual.md).

Use the previous train split and 1024-step screen. Select the lowest BPB
internal variant for a full run; report even if worse than Mix. Keep the
original validation set for comparison and never select on CORE. Additional
seeds are short-run sensitivity checks, not confidence intervals for full
training. Preserve all existing checkpoints.

## Results

All training starts from scratch, with ClimbMix shard 0, train-only
1024 BPE, 32×64 tokens/update and the reused 262,007-byte validation
slice from shard 6542. The seed-75 internal screen starts at 3.957146 BPB.

| Arm | Parameters | 1,024-step BPB |
|---|---:|---:|
| A | 122,304 | 2.581307 |
| E | 121,804 | 2.570951 |
| C | 121,984 | 2.590275 |
| AEC | 122,508 | 2.580224 |

E won the prespecified screen. It retains distinct output projections and
12/48-position reads, **without** the learned interlayer posterior or
rank-4 residual. Neither auxiliary mechanism demonstrated an improvement
over E here. E and the reference both use the fused Metal training loss.

| Full run, 99,117,056 targets | BPB | Training s | Warm targets/s | Sampled RSS MiB |
|---|---:|---:|---:|---:|
| R79 Fast Mix | 2.130890 | 416.15 | 238,186 | 513.8 |
| R80 E | 2.127012 | 425.33 | 233,156 | 503.8 |

Historical local GPT d2 (122,922 parameters) reached 2.207066, original
R78 Mix 2.133079. The 0.003878 BPB E gain over Fast is small and from one
run. FP32 reduction order can change training trajectories. Final hashes:

* `fast.npz` `0efd0684465920557151c3e771e65bd2f6402065a41904f99270f4142f1384b7`
* `E-75-final.npz` `bb742dd237b0380b5d10e41a1616c28c7da6ac01ff932cc4575fd9acfa168c4e`

Additional 1,024-update pairs (GPT / E): 80 2.548117 / 2.655915;
81 2.542087 / 2.685182; 82 2.540859 / 2.674122. These vary the GPT
initialization and only E's token embedding and router, independently
resampling the latter rather than tying its initialization to the lag
matrix as in seed 75. The models retain different optimizers. These
measure early sensitivity, not full-run seed uncertainty.

### Rotation audit

For 1,221 questions × four rotations, Mix chose C throughout. XW, YZ,
GPT, Fast and E chose A throughout. All six scored 25% with zero ties
and zero consistent text tracking. All options were visible; 707 stems
were fully visible on every rotation and scored the same. This is a
diagnostic on one bundled task, not a rerun of all CORE or a measure of
general reasoning. See `scripts/srn_r80_rotate.py`.

Each job passed the guarded weight checks and its scoped checks, including
causality, explicit path summation vs fused gradients, checkpoint replay,
or counterfactual rendering and gold isolation as applicable. We did not
rule out semantic overlap with pretraining, or test arbitrary unknown
token futures.
