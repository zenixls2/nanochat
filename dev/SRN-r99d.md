# R99-D: what disappears before the last read?

Frozen R98, repeated ClimbMix 6542 validation (103,680 tokens, 262,007 bytes).
No training or gate fitting. The four transitions occur after the stem and
loops 1–3. Loop 4 only reads. Statistics below average over tokens *after*
computing each entropy in bits, in the learned 00,01,10,11 coding.

|incoming|I(A;B)|H(A,B)|mean largest probability|
|---|---:|---:|---:|
|stem|.020419|.121314|–|
|1|.037872|.214659|.94364|
|2|.050762|.163707|.95542|
|3|.055253|.098131|.97248|
|4|.007812|.044077|.98775|

The last update reduces MI on 77.70% of tokens. By I=H(A)+H(B)-H(A,B),
the two marginal entropies fall from .066951/.086433 to .015550/.036339.
This concentration caps MI. The most common final row-wise modal mapping
(67,560/103,680) sends 00 and 11 to 00, 01 to 11 and 10 to 01.
These are descriptive modes; the model propagates full probabilities.
For the frozen per-token transition, I(input;output)=.043478: little
conditional output noise, but .054654 bits of unresolved input entropy.

Separate the occupancy from the conditional kernel by replaying b_j T_k
at the same token. MI for (j,k)=(2,2),(2,3),(3,2),(3,3) is .05525,
.05557,.00698,.00781. The drop tracks the incoming belief even under
the previous kernel. This is an off-trajectory diagnostic.

Let d=b−product(b) and TV(d)=||d||₁/2. On the last update mean TV(d)
is .022851 and mean TV(dT) .022289. The ratio .9754 concerns a *fixed*
kernel and a counterfactual difference, not MI retention. The mean
absolute changes in the two output marginals are .01078 and .02168;
the checkerboard contrast can become a marginal contrast. Mean Dobrushin
coefficient ≈1 only describes the strongest surviving direction.

|Intervention in each chunk|ΔBPB × 10⁶|paired 95% interval|
|---|---:|---:|
|product b3 for current attention only (includes induced T change)|2.17|−1.85,5.87|
|product b3 as left operand of T only|2.31|−3.78,8.42|
|both|4.26|−3.92,11.72|
|product b4 before last read|−0.59|−1.68,0.57|
|identity for final T, retaining last read|75.70|39.55,111.37|

Base 2.13614571. Read intervention mean RMS difference of RMS-normalized
post-loop-3 vectors .00003416. No evidence here for a large useful vector
transfer. The entire transition helps slightly; protecting MI alone is
not justified. No implication of semantic reasoning or global independence.
45 adjacent blocks, 10k bootstrap draws, unadjusted exploratory intervals.
One checkpoint; no new test split. Guarded `scripts.srn_r99d` checks
digests, transition reconstruction, causal suffix, path controls,
Metal vs reference and normalized outputs. Sampled peak 675.3 MiB.
