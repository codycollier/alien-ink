# Three epochs of middle-loop training on Colab

2026-12-31 · [Research index](../../README.md)

[Definition](
../../../alien_ink/xdeck/xperiments/20261231-tinystories-middle-loop-colab/xperiment.py)

## Research question

How much does validation perplexity improve in the third epoch?

## Method

Train on 1.9 million TinyStories examples for three epochs on a Colab T4 with FP16
and 32 blocks per update. Compare epoch boundaries and use the five-epoch Mist run
as context.

## Architecture

`ABCBCBCD`

## Experimental controls

| Case | Train examples | Seed | Epochs | Optimizer | Learning rate | Schedule | Block size | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| middle-loop-colab | 1,900,000 | — | 3 | — | — | — | 512 | fp16 |

## Results

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [middle-loop-colab](../20261231-tinystories-middle-loop-colab/report.md) · [pre-tinystories-middle-loop-3ep-mist](../20261231-tinystories-middle-loop-colab/runs/pre-tinystories-middle-loop-3ep-mist/result.json) | completed | 731,088 | 1,266,941,952 | 2.142565 | 8.521267 | 8.521267 |

## Referenced runs

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [middle-loop](../20261229-tinystories-middle-loop/report.md) · [pre-tinystories-middle-loop-mist-20261229-220641-670215](../20261229-tinystories-middle-loop/runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/result.json) | completed | 731,088 | 2,111,569,920 | 2.175179 | 8.803765 | 8.803765 |

## Training efficiency and whole-GPU estimates

| Case and evidence | Status | tokens_per_sec | train_runtime_sec | gpu_mean_power_w | gpu_peak_memory_mib | gpu_energy_kwh |
| --- | --- | --- | --- | --- | --- | --- |
| [middle-loop-colab](../20261231-tinystories-middle-loop-colab/report.md) · [pre-tinystories-middle-loop-3ep-mist](../20261231-tinystories-middle-loop-colab/runs/pre-tinystories-middle-loop-3ep-mist/result.json) | completed | 54,260.8 | 23,349.11 | — | — | — |

![Validation perplexity by step](figures/validation-comparison.svg)

## Colab findings

The third epoch reduced validation perplexity by 4.3%. The best observed
value was 8.521 at steps 77,325 and 77,328. The last 5,155-step interval
improved perplexity by only 0.21%. Gains slowed toward the end of the schedule.

| Epoch | Step | Logged train loss | Validation loss | Perplexity |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 25,776 | 2.2735 | 2.2846 | 9.822 |
| 2 | 51,552 | 2.1808 | 2.1862 | 8.901 |
| 3 | 77,328 | 2.1318 | 2.1426 | 8.521 |

- Validation loss tracked training loss closely. The final gap was 0.011.
  There was no sustained rise in validation loss.
- The earlier five-epoch RTX 3070 run reached 8.804. This run used 40% fewer
  tokens and finished 3.2% lower in perplexity. Effective batch size doubled
  from 16 to 32 blocks, and the hardware and schedule differed. A single
  comparison cannot establish which change led to the improvement.
- Model and data used the pre_tinystories_middle_loop_3ep_mist manifest,
  731,088 parameters, 1.9M training stories and 404 validation blocks.
- High-RAM T4, FP16, 6h 29m 9s training, 54,261 tokens/s. The balance fell
  from 200 to 184.70 compute units across all attempts by teardown.
- [Validation](validation.csv) and [summary](summary.txt) come from the CLI
  log. Epoch boundaries include extra evaluations with repeated train loss.
  The overall mean training loss was 2.2983.
- W&B was disabled. The trainer warned about a missing lm_head.weight on
  checkpoint reload. The model uses tied embeddings. Reload could not be
  verified because archive creation failed before automatic VM teardown.
  No weights were recovered.

## Evidence

The run configuration and summary JSON files are partial reconstructions
from the CLI [summary](summary.txt), the original [validation log](validation.csv),
the recorded observations above and the [training manifest](
../../../alien_ink/zdeck/pre_tinystories_middle_loop_3ep_mist.py).
The archived validation curve keeps the step, validation loss and perplexity
columns under xdeck names. The original CSV also includes training loss.

## Related work

- [20261229-tinystories-middle-loop](../20261229-tinystories-middle-loop/report.md)

## Artifacts

### middle-loop-colab

- [run_config.json](runs/pre-tinystories-middle-loop-3ep-mist/run_config.json)
- [run_summary.json](runs/pre-tinystories-middle-loop-3ep-mist/run_summary.json)
- [validation.csv](runs/pre-tinystories-middle-loop-3ep-mist/validation.csv)
