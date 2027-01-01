## Findings

**Batch 32 lowered final perplexity by 1.83% on Mist.** It finished 3.47%
above Colab's 8.5213, outside the 1% target. Both checkpoints passed reload.

![Mist validation at matched token counts](figures/tokens.svg)

| Epoch | Batch 16 | Batch 32 | Reduction |
| --- | ---: | ---: | ---: |
| 1 | 10.5603 | 10.0786 | 4.56% |
| 2 | 9.6113 | 9.2261 | 4.01% |
| 3 | 8.9812 | 8.81665 | 1.83% |

- Batch 32 trailed at 0.2 epochs and led from 0.4 onward. At 1.014B
  estimated tokens it reached 8.9744, just below batch 16's final 8.9812.
  That first observed crossing is close enough to warrant replication.
- Both runs used 824,823 blocks per epoch. The trainer estimates tokens
  from full updates, slightly overcounting the last partial batch.
- Updates fell from 154,656 to 77,328. Training took 224 seconds less
  (1.5%) and estimated whole-GPU energy fell 1.1%. Setup is excluded.
  Other GPU activity and run order could explain small efficiency differences.
- Fixed 200-step warmup covers twice as many tokens at batch 32. This
  comparison measures the combined recipe, including fewer optimizer updates.
- Colab recorded 404 validation blocks versus 400 here. Precision and hardware
  also differed. The Colab weights were lost, so this comparison cannot
  establish how much of that result came from batching.

## Checkpoint verification

Reloaded the final checkpoints at steps 154,656 and 77,328 in CPU FP32.
Both had tied input and output weights. On the same 400 validation blocks,
perplexities were 8.9614 and 8.8054 respectively. Both were within 0.25%
of the BF16 results and preserved the ranking.

SHA-256 of the concatenated validation input IDs (int64, little-endian)
for both CPU evaluations was
`fed6bb1058c9d6b1be4fd3857c8a82e4e372125e533de71b9ed0ba201728f4e2`.

## Next experiment

Repeat both cases with two additional initialization seeds, keeping data
seed 101 fixed. Reverse run order on the next pair. Report paired differences
before adopting batch 32 as the default.

## New Year's Eve on Mist

Training began at 8:02 p.m. CST on December 31. Batch 16 finished shortly
after midnight, and batch 32 finished around 4:27 a.m. on January 1.
The two runs used about 1.14 kWh of whole-GPU energy during training.

[Three loops for Orion](sky/README.md) pairs a short story with sky maps
and training snapshots from the overnight watch. The maps use Dallas as
the observing location.
