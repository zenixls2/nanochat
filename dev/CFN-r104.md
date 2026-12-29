# CFN R104: joint acceptance protocol

The threshold is strictly below 2.103 BPB **and** at least one entire
R87 group correct from the 1024-way vocabulary, on one reloaded checkpoint.
For each group of four (original, renamed, irrelevant edit, destination swap),
each answer must be a unique argmax. No four-choice restriction, task
selector, decoding rules, retrieved label or graph traversal during inference.
R87 and ClimbMix validation are reused development sets, not blind tests.

## Capacity experiment

The target specifies quality, not capacity. Scale R103 from 120,384 to
539,344 parameters. Keep the seven-input local neural suffix and exact
binary causal filter. Use a 96-wide shared representation, a single local
block and three distinct phase field blocks, each with 16 complex channels,
an independent lag-1 projection and a 256-wide SwiGLU. For each layer let

    A_t = q_t / sqrt(1+sum_{i<=t} k_i²) * [cos(theta_t+offset_t),sin(theta_t+offset_t)]
    B_t = k_t * [cos(theta_t),sin(theta_t)]
    H_t = A_t (sum_{i<=t} B_i^T v_i).

At length 64 we evaluate `tril(A B^T)V` by GEMM and compare to explicit
prefix fields and all first derivatives. This fast training path has
quadratic sequence storage. It does not apply attention softmax to the
signed kernel. Shared weights across the two output vocabularies and
R103 Metal filter are retained. The loop in Python unrolls three different
parameter sets. No claim of parameter-matched improvement or of SU(2).

## Predeclared training and measurement

1. Fresh seed 104. 48,000 ClimbMix shard 0 updates, 32x64, Adam peak
   0.0028. Preserve the fixed end checkpoint, even if an earlier one
   scores better. Same BPE, held-out 6542 windows, resets, byte denominator
   and integrity/replay guards as R103.
2. Start from that endpoint. For 3072 updates use 16x64 replay tokens
   from the training shard and 16 independently generated graph prompts.
   Optimize mean text NLL plus 0.2 times graph answer NLL, both over all
   1024 tokens. The query boundary only masks the training loss. Learn
   from the R88 generator with a different seed from R87. Exclude overlaps
   by sorted labeled edges, source and hop count, ignoring wording.
   Training shares the grammar, so this measures supervised transfer to
   new instances. No R87 scores used to choose a step. Check suffix and
   current-target intervention before updates. Score **only** the final
   joint weights on both tasks. Report separate changed-wording results.
3. [NNFT diagnostic](CFN-r104-nnft.md): 1024 paired Gaussian perturbations
   scaled by each tensor's RMS at 0.002 and 0.004. On two fixed training
   prefixes with an identical final 16 inputs, use log odds IDs 65 vs 66.
   Estimate C11,C22,C12, K1122 and a 1000-resample interval. No test
   targets, hyperparameter fitting or selection from this diagnostic.

Review additions before joint training: score every graph again with the
input cropped to the query, group by hop and recheck the first passing
group one sequence at a time. Test ties, choice indices and out-of-choice
winners. Bootstrap the same draw indices at both noise scales. Under
linear response `C12(2ε) = 4 C12(ε)`; report a paired interval for the
residual. The contrast variance is `C11 + C22 - 2 C12`.
