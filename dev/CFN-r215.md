# R215: lossless R212 storage and queued greedy decoding

The source is the fixed 785,104-parameter R212full endpoint, SHA-256
`ffbeb12adbcc19a6bac8695e19e5849bfe62f243c9bfa6bc911576211a4b6ea8`.
No fitting or quantization. CFNL1 stores the sign and 23 mantissa bits
literally and zlib-compresses the eight exponent bits per group. A SHA-256
checksum covers the layout and payload. The loader needs no source NPZ.

| Group | Raw FP32 bytes | Payload bytes | Saved |
|---|---:|---:|---:|
| FFN: glu, down | 1,769,472 | 1,496,442 | 273,030 |
| Field: src, read, clock | 295,104 | 251,217 | 43,887 |
| Lag: lag, near | 149,376 | 127,479 | 21,897 |
| Remaining tensors | 926,464 | 788,013 | 138,451 |

Adding 685 bytes for metadata and integrity gives 2,663,836 bytes
versus 3,146,526 for NPZ. CFNL1 SHA-256:
`47b25b15da32d99acab5da54fcf3352e0b9f62578763a3ca68fdb0f0385bff65`.
The original tensor names and layouts are available via `decode`.
`load` assembles the split projections once for inference:

```python
from nanochat.cfn_lossless import load, greedy
from scripts.srn_bpe import restore
from pathlib import Path

data = Path("../H22/r22")  # from nanochat/
w = load(data / "r215/r212.cfnl")
tok = restore(data / "r104full/bpe.json")
ids = [1015] + tok.encode("The sky is")
print(tok.decode(greedy(w, ids, 24)[len(ids):]))
```

Guarded `r215` checked corruption rejection, raw and assembled weights,
causal cuts, weight intervention, and every FP32 probability bit on
103,680 validation positions × 1,024 tokens. BPB 1.855840296524446.
All seven prefixes gave identical 24-token greedy completions.

M3 MLX, batch one, padded 64 positions, four warmups and 60 alternating
paired rounds cycling the seven prompts. Median throughput including
first token and final synchronization: 1,336.87 → 2,171.75 tokens/s,
60/60 faster. Queuing dependent GPU updates avoids 23 host round trips;
it returns a complete continuation, without per-token streaming.
Median warm load through MLX evaluation: NPZ 1.24 ms, CFNL1 3.39 ms.
Keep the decoded weights resident. Both paths use the same FP32 network
and full recomputation; no reduction in arithmetic, resident parameter
bytes or training time is claimed. Sampled worker peak 424.7 MiB includes
both models and verification.
