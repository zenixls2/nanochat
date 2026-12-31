# R122 on WikiText-103 raw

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
