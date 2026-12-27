# Unofficial compact SRN CORE

Guarded runner entry: `scripts.srn_r77_core.main(data, arm="cmfulrw")`,
where `data` is the `H22/r22` directory. Returns the mean centered score
and prints one JSON record per task. The default is the fresh R76
`r76full/cmfulrw-final.npz`. A compatible future compact arm requires a
reviewed `RUNS` entry with its directory and SHA-256, plus integrity
coverage for its training and inference paths. The filename is `<arm>-final.npz`.

Before every invocation review the relevant paths and extend the guarded
integrity suite to cover the runner, scorer, weights, training and data.
Use the one-worker `memory_guard.py` launcher from `H22/r22`; stop on
missing coverage or failure. This module has no standalone CLI. Its own
preflight verifies the bundle, tokenizer and checkpoint hashes, compares
full distributions and rolling scores with `predict`, checks mean NLL
against `objective`, intervenes on suffixes including the current target,
and checks that changing the query gold leaves MC prompts unchanged.

All 22 tasks use `srn_core.task` with its shuffle seed 1337 applied by
the caller, few-shot sampling, prompt boundaries, 2048-token crop and
reported empty-choice adjustment. Each prediction uses BOS 1015 plus
up to 63 preceding ordinary tokens. As in the pilot, the first retained
slot after cropping serves as BOS. Beyond the first 64 targets the window
slides one token at a time and the filter restarts. Right padding cannot
enter an earlier prediction. Depth 16 uses the training encoder and
target likelihood transport; the pre-update state scores the entire
1024-token vocabulary. MC and schema minimize mean continuation NLL;
LM requires every greedy token to match. Each task contributes equally
after random-baseline centering. No caps, shards or MATH-500.

XW uses the vector softmax directly. Registered checkpoints are pinned
in `RUNS`. XW scored 0.008320 over 91,037 items, including 17/48,706
exact completions (16 operators, one LAMBADA). Five MC boundaries
were adjusted: one ARC Easy and four PIQA. A score of zero corresponds
to the average centered baseline. This evaluation does not measure
the official nanochat training recipe.

YZ scored 0.014502 on the same 22 tasks. Across the 13 choice/schema
tasks it improved nine counts and tied four. WinoGrande (597 to
641 of 1,267) alone contributed 0.00316 to the 0.00618 aggregate
gap. Exact completions fell to 11/48,706 (six operators, four CS
algorithms, one LAMBADA). Both scored 2,448/10,000 on language
identification, contributing 0.00769 to each mean. Results are near
baseline, single-seed and unpaired at item level. Changes to FFN width,
memory scales and latent filtering are confounded.
