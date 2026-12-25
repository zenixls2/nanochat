# R68: nest the new transition inside R59

Keep R59's 5 controllers, 16 sites, prefix memory, acceptance, trace,
residual loop, random forced training depths, initial law and readout.
For source (k,i), destination (l,j), define

    A0 = T[k,i,j] S[j,k,l]
    A1 = J[k,j] S[j,k,l]     (shared)
    A1 = J[k,j] R[i,l]       (write)
    A  = w[k,0] A0 + w[k,1] A1.

J reads the common controller independently of private i. In write mode
the same route writes previous private site i into l. This transfers
the communication pattern of R67, not its 256-state layout. Shared-only
is a redundant parameterization of T, a learning bias rather than an
expressivity gain. Write can break l independent of i given k,j.

Given the full edge posterior X, assign Xr=X wr Ar/A. Reduce X0 over l
for T and over i for S (use X for S in shared mode); reduce X1 over i,l
for J and k,j for R. Sum all destination and private axes for route
counts by k. Use R59's count EMA and .001 smoothing. Structural zero
must bypass route fitting, including pseudocounts. Then edge operator,
all observations, forward/backward recurrences, sufficient statistics,
updates and inference are identical by induction with identical inputs.

See [future closure](SRN-r68-future.md) and [shared T](SRN-r68-em.md);
the latter's alternative J[i,j] is not the write arm implemented here.
For missing tokens retain the whole observed prefix with gap markers,
enumerate in chunks, sum normalized full-vocabulary leaves with joint
path weights. Exponential time, no fixed-size closure claim.

## Frozen replay

R59 srn.pt SHA256 `12954aaac240b7fadc396db77e6ca87abd01853dbff14947d3fc637c43b5bd04`.
Same training-only BPE, shard digests and validation slice (262,007 bytes).
R68 structural base: 2.77077089047 BPB vs 2.77077089070 recorded; the
new scorer takes logs in FP64. Reference forward predictions matched
exactly on the fixture. On an initial bitwise check, five of 16,384
entries in a statistic differed by up to 3.73e-9. Repeated MLX indexed
reductions can vary with summation order. Check E at atol 2e-7, rtol
2e-5, then feed identical counts to both M-steps and require exact EMA
and weight equality at depths 0,1,8,16. Also check zero route inference,
edge mass, causal inputs, emission intervention and a masked token with
known right neighbor summed over all 1024 possibilities. A fresh baseline
must remain within .005 BPB of the historical 1024 and 48397 step scores.

| Inference intervention, other weights frozen | BPB |
|---|---:|
| original fixed depth 16 | 2.770771 |
| depth 1 | 2.917105 |
| replace prefix read by current token value | 2.804574 |
| constant acceptance | 3.153263 |
| remove identity proposal (alpha=1) | 2.836684 |
| identity inner operator | 2.997397 |
| replace both trace gates by ones | 5.437648 |

These are sensitivity tests, not retrained components or additive
attributions. In particular the trace rows include a common logit offset;
resetting both removes that offset as well as the variable trace. Do not
interpret the resulting gap as information provided by a parity feature.
Substituting the first 16 non-BOS inputs from a neighboring row changed
last-16 predictive TV by .028953, but loss by **−.001597 bits/token**
(changed minus original). No positive remote advantage on that probe.
