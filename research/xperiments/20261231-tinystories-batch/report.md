# Effective batch size in a three-epoch middle loop

2026-12-31 · [Research index](../../README.md)

[Definition](
../../../alien_ink/xdeck/xperiments/20261231-tinystories-batch/xperiment.py)

## Research question

Does doubling the effective batch improve final perplexity on Mist?

## Hypothesis

Batch 32 will outperform batch 16 and approach the Colab result.

## Method

Train A(BC)x3D on 1.9M stories for three epochs with seed 101. Accumulate four or
eight microbatches of four blocks per update. Keep 200 warmup steps and cosine
decay to the end of training.

## Success criteria

Batch 32 beats batch 16 and finishes within 1% of 8.521. Verify both checkpoints by
reloading and evaluating them.

## Architecture

`ABCBCBCD`

## Experimental controls

| Case | Train examples | Seed | Epochs | Optimizer | Learning rate | Schedule | Block size | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch-16 | 1,900,000 | 101 | 3 | adamw_torch | 0.0006 | cosine | 512 | bf16 |
| batch-32 | 1,900,000 | 101 | 3 | adamw_torch | 0.0006 | cosine | 512 | bf16 |

## Results

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [batch-16](../20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b16-mist-ny2027](../20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b16-mist-ny2027/result.json) | completed | 731,088 | 1,266,941,952 | 2.195135 | 8.981214 | 8.981214 |
| [batch-32](../20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b32-mist-ny2027](../20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b32-mist-ny2027/result.json) | completed | 731,088 | 1,266,941,952 | 2.176642 | 8.81665 | 8.81665 |

## Referenced runs

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [middle-loop-colab](../20261231-tinystories-middle-loop-colab/report.md) · [pre-tinystories-middle-loop-3ep-mist](../20261231-tinystories-middle-loop-colab/runs/pre-tinystories-middle-loop-3ep-mist/result.json) | completed | 731,088 | 1,266,941,952 | 2.142565 | 8.521267 | 8.521267 |

## Training efficiency and whole-GPU estimates

| Case and evidence | Status | tokens_per_sec | train_runtime_sec | gpu_mean_power_w | gpu_peak_memory_mib | gpu_energy_kwh |
| --- | --- | --- | --- | --- | --- | --- |
| [batch-16](../20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b16-mist-ny2027](../20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b16-mist-ny2027/result.json) | completed | 84,545.646461 | 14,985.3009 | 137.75221 | 1,274 | 0.573405 |
| [batch-32](../20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b32-mist-ny2027](../20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b32-mist-ny2027/result.json) | completed | 85,829.627902 | 14,761.126 | 138.317839 | 1,276 | 0.567146 |

![Validation perplexity by step](figures/validation-comparison.svg)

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

## Reproduction

- [Cases](../../../alien_ink/xdeck/xperiments/20261231-tinystories-batch/cases.py)
- [pre_tinystories_middle_loop_3ep_mist](
  ../../../alien_ink/zdeck/pre_tinystories_middle_loop_3ep_mist.py)

```sh
python bin/xdeck.py run 20261231-tinystories-batch --dry-run
```

## Related work

- [20261231-tinystories-middle-loop-colab](
  ../20261231-tinystories-middle-loop-colab/report.md)

## Artifacts

### batch-16

- [gpu.csv](runs/pre-tinystories-middle-loop-b16-mist-ny2027/gpu.csv)
- [run_config.json](
  runs/pre-tinystories-middle-loop-b16-mist-ny2027/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-middle-loop-b16-mist-ny2027/run_summary.json)
- [validation.csv](runs/pre-tinystories-middle-loop-b16-mist-ny2027/validation.csv)

### batch-32

- [gpu.csv](runs/pre-tinystories-middle-loop-b32-mist-ny2027/gpu.csv)
- [run_config.json](
  runs/pre-tinystories-middle-loop-b32-mist-ny2027/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-middle-loop-b32-mist-ny2027/run_summary.json)
- [validation.csv](runs/pre-tinystories-middle-loop-b32-mist-ny2027/validation.csv)
