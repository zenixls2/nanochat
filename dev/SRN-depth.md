# R55: direct depth supervision and exit calibration

Adapt [Ouro's expected loss and entropy idea](https://arxiv.org/abs/2510.25741)
to categorical EM. Keep R54's ordered read, four heads, 96 sites and
inference equations. In particular the learned weights `C[i,d]` select
depth at entry. This experiment does not implement sequential halting.

**Shared weights.** For each training batch, impose d=0,1,2,3 separately
throughout each sequence. Let L_d be the mean token NLL with that filter.
Minimize `sum q_d L_d - beta H(q)`. Holding losses fixed gives
`q=softmax(-L/beta)` by the simplex Lagrange multiplier. Use beta=1 nat
and a running mean of losses (rate .05) to set the next batch's weights.
Start uniform. A common dropped log gate cancels across depths. Under
each imposed depth compute its own forward/backward messages. Combine
`sum q_d N_d` for every statistic *before* normalizing, including the
emission GIS exposures, key denominator and time edges. Clock counts
from imposed depths cannot train exits. Four E-steps per batch cost
more than R54. Moving averages and GIS give no monotonicity guarantee.

**Exit weights.** Freeze shared weights and replay the last 32 batches
of training inputs with the stage-one clock. At each position let `a_ti`
be the predictive site prior and `l_td` the log score at forced depth d
using this same prior, before consuming y_t. Estimate

    G_id = sum_t a_ti (l_td - l_t0) / sum_t a_ti
    C_i  = argmax_c c G_i + tau H(c) = softmax(G_i/tau)

with tau=.1 nat. G is a site-weighted aggregate of marginal predictive
improvements; this is a surrogate for the deployed mixture, not its EM
M-step. The fixed reference filter makes the calibration a single pass.
Training targets supply scores only. Inference uses C and the incoming
site distribution, with no targets, and sums all depths. Compare uniform,
stage-one, calibrated and individually forced full-sequence filters on
validation, without selecting among them. Preserve R54's separate
same-filter diagnostics. No residual or extra data in this experiment.

## Pilot results

```bash
MODEL=srn-mac bash runs/speedrun.sh --data "$WIKI" --output "$OUT" \
  --bpe --steps 1024 --emission both --loop depth
```

WikiText-2, same 2,097,152 sampled targets and 65,405 validation bytes
as R54. BPE trained on train only. R55 `Depth.pt` SHA256
`e4508acaddae7072c9db90581d6c6b72677eb7d620a4efec8f6a5d7678dfd34f`.
All 288,064 deployed weights have the R54 layout. The training-only
running loss is not saved; this checkpoint is for inference.

| weights, same R55 shared model | full sequence BPB |
|---|---:|
| Uniform | 2.975727 |
| Stage one | 2.975702 |
| Calibrated | 2.975366 |
| Always 0 | 2.983263 |
| Always 1 | 2.973366 |
| Always 2 | 2.973354 |
| Always 3 | 2.973354 |

Stage-one weights were .24730/.25089/.25090/.25090. Mean calibrated
predictive weights were .21127/.26280/.26296/.26297. With fixed
incoming priors, gains at steps 1/2/3 were +.013556, +.00001231,
−.00000036 BPB (row jackknife SE .000980, .00000938, .00000056).
The zero-read predictor itself regressed: the positive first-step
gain does not close the gap to R54's 2.758430. Swapping prefixes at
lag 32 increased BPB .003557 (paired SE .001412); the calibrated
mixture still scored 0/512 on paired two-hop flips. Depth dispersion
alone is insufficient evidence of reasoning or adaptive specialization.
Single seed, no CORE evaluation. SRN update time 69.22 s including
0.47 s of calibration vs 15.09 s for R54. MLX peak 101.50 MiB.
