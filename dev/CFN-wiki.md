# R122 on WikiText-103 raw

## W2: full pass

`scripts/cfn_wiki_finish.py` verifies the W1 prefix and continues at offset
98,304,000. W1 saved weights only. Restart Adam with 512 warmup steps and
stretch the remaining R122 schedule to end at suffix step 68,014. Save
weights and moments after suffix step 34,000. Reread skipped tokens only
for stream alignment and hashing. The final 1,464 targets use masked NLL;
padding changes left loss and gradients equal within tolerance.
Total 116,014 updates, 237,596,088 targets. Suffix times including streaming:
409.18 + 417.25 seconds. Peak sampled RSS 548 MiB. Stream SHA256
`e01e2b06893d784438da122d11a68dc6044c95680ddb4aa076ce1422f232e477`.
Final weights `3d0e77f96dc04a01d40bd863fd09c3455768e7d3c2ae8721d9e905741ca083ec`.

Separate frozen audit: Wiki BPB 1.992868161, FP64 max TV 2.91e-6 (first
256 positions, zero argmax changes). France 0/9. France, Italy and Japan
all yielded ` a film .` followed by heading markers after `The capital of
{country} is`. Offline probabilities of ` Paris` (` P`, `ar`, `is`):
3.143e-6, 1.562e-6 and 5.358e-6 respectively. No reliable recall.
Fresh guarded integrity checks passed for both stages and audit.

## W1: prefix

Source: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1).
`scripts/cfn_wiki.py` expects the two train shards as `wt103raw0.parquet`
and `wt103raw1.parquet`, and validation as `wt103rawval.parquet`.
Verify all pins. Concatenate text in 256-row batches, reuse the frozen
ClimbMix tokenizer, take the first 98,304,000 targets (all from shard 0).
Train from scratch with R122's 122,144 learned FP32 parameters and schedule.
R123 was a diagnostic. No question training, retrieval or answer constraints.

48,000 updates in 543.879 training seconds; sampled worker peak 496.9 MiB.
Final SHA256 `d609b46d7f19ee3c9035fe9a30e9049bc389ac632765b7bcde25caf82659c484`.
The official validation split yielded 504,448 tokens in full 64-token rows
(1,144,167 bytes). R122 ClimbMix 2.621626455 BPB, Wiki 2.022877965.
This comparison uses Wiki validation throughout.

Both checkpoints missed all three original France prompts and six follow-up
variants (24 tokens, greedy, unrestricted, verified by causal replay).
For `capital of France is`, Wiki generated
` a film , and the same time , and the same time , and the same`.
For `What is the capital of France?` it generated
` , and the 18th century , and the 18th century`.

After decoding, count case-insensitive substrings within 1,536,000 training
windows: France 6810, Paris 5423, both 197, both and capital 0,
`capital of France` 2, `capital of France is Paris` 0. These counts miss
paraphrases and cross-window spans and can include partial words. No inference
about capacity in isolation. Training, audit and follow-up each passed a fresh
integrity gate. Local logs: `H22/r22/r122{wiki,wikiaudit,wikivariants}.log`.

`scripts/cfn_wiki_coverage.py` reproduced the training prefix SHA and
counted 237,596,088 BPE tokens across both train shards (41.3744% used).
Only one aligned 64-token window had all three whole words France, capital,
Paris, starting at 144,450,688 outside the training budget. It conveys the
relation by apposition. This misses paraphrases and cross-window evidence.
Frozen prefix probabilities of ` Paris` after `The capital of {country} is`
for France/Italy/Japan were 7.164/6.947/5.997 × 10⁻⁶ (Wiki);
0.987/0.725/1.047 × 10⁻⁶ (ClimbMix). Each factor checked by cropped scan.
This is offline likelihood, not free generation. Two independent integrity
gates passed; see `H22/r22/r122coverage.log` and `r122triple.log`.
