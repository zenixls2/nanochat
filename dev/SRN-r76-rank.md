# R76: frozen hidden-state rank

The guarded runner supplies `scripts.srn_r76_rank.audit(data, val)` with
the `H22/r22` path and the original R75 validation tensor (1,620 × 64).
The caller is responsible for validating the split and token order. The
audit checks both checkpoint hashes and both copies of the BPE vocabulary.
It uses the first 32 rows in order, replacing each row with BOS (1015)
followed by its first 63 IDs. Both models see exactly these 2,048 inputs.

`gpt` captures the normalized input to the frozen R59 d2 language head.
At R75 depth 16, `raw` averages the 16 final site states, and `projected`
averages the individually RMS-normalized and output-projected states used
by the shared vocabulary gate. Each yields one 32-vector per position.
The separate `*_sites` rows reproduce the R75 convention of treating
each site as an observation (32,768 rows). Site identity can contribute
variance there. Neither R75 view measures the entire 80-state filter.

Before reporting metrics, the audit changes shifted suffixes starting at
zero-based positions 1, 16, 33 and 63. Every representation must be finite,
retain its prefix within 1e-5 absolute and relative tolerance, and respond
somewhere in the changed suffix.

Rank pairs give the exponential entropy of normalized eigenvalues of the
centered Gram matrix and the number of components covering 99% of variance.
For the three position-level views, `within_rank` repeats this calculation
after subtracting each shifted token's sample mean. `within_fraction` is
the residual sum of squares divided by total centered sum of squares.
Singletons contribute zero residual. This measures observed variation at
fixed input ID, including position and prefix effects. High residual rank
can coexist with very little residual variance. No prediction quality or
causal contribution to likelihood follows from rank alone.

Guarded execution and integrity coverage verification are pending.
