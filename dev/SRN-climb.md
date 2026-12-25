# Paired first-shard ClimbMix pilot

Run `python -m scripts.srn_climb DATA NEW` with the two checksummed
Parquet files named `climbmix_00000.parquet` and `climbmix_06542.parquet`
in DATA, and a fresh output directory NEW. Local guarded command:
`../.venv/bin/python memory_guard.py ../.venv/bin/python nano_research.py r59climb`
in H22/r22. Requires pyarrow, MLX, CPU PyTorch, rustbpe and tiktoken.

Pinned source `karpathy/climbmix-400b-shuffle` at
`915333b4f8b8684f39aeaafea600fea6f43fb703`. Reserve the first documents
covering 300,000 characters from shard 6542. Exclude matching stripped
documents from shard 0 by SHA-256. Fit the 1024-entry vocabulary only
on the first 8M eligible training characters (10K cap per document).
Round-trip the tokenization. Validation uses 103,680 whole tokens
(262,007 bytes). The first training shard yields 86,016 documents,
99,118,396 tokens. Use 48,397 consecutive batches of 32 × 64 tokens;
drop the final 1,340 tokens. Reset each row with BOS; sentences and
documents can cross row boundaries. This differs from upstream's
32K vocabulary and best-fit document packing.

No pretrained weights. D2 CPU GPT (122,922) and compact R58 MLX
(122,720 stored scalars) see identical batches. The latter samples a
single depth 0–16 per update. Score fixed 16 and stationary separately.
Measure validation before training, at 256, 1024, every 4096 steps and
the final step. Timings count the respective update paths, excluding
validation, tokenization and checkpoint I/O. There is one seed and
one training order. This is a learning curve for one matched budget,
not a fitted scaling law or full speedrun. The checks cover corpus
digests, split separation by exact document, target shifting, causal
predictions, dense likelihood, equilibrium, head intervention and
disjoint weights. They cannot rule out all near-duplicate text.
