# Extended whole-stack looping

2026-12-26 · [Research index](../../README.md)

[Definition](
../../../alien_ink/xdeck/xperiments/20261226-tinystories-looped-extended/xperiment.py)

## Research question

How well does a shared four-block stack perform over five epochs?

## Hypothesis

Retrospective reconstruction. Longer training could make a small recurrent model
competitive.

## Method

Train on 1.9 million TinyStories examples for five epochs with the indicated block
sequence. Each letter denotes one set of weights.

## Success criteria

Retrospective. Establish a five-epoch reference for matched comparisons.

## Architecture

`ABCDABCD`

## Experimental controls

| Case | Train examples | Seed | Epochs | Optimizer | Learning rate | Schedule | Block size | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4x2 | 1,900,000 | 101 | 5 | adamw_torch | 0.0006 | cosine | 512 | bf16 |

## Results

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [4x2](../20261226-tinystories-looped-extended/report.md) · [pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936](../20261226-tinystories-looped-extended/runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/result.json) | completed | 731,088 | 2,111,569,920 | 2.181203 | 8.856954 | 8.856954 |

## Training efficiency and whole-GPU estimates

| Case and evidence | Status | tokens_per_sec | train_runtime_sec | gpu_mean_power_w | gpu_peak_memory_mib | gpu_energy_kwh |
| --- | --- | --- | --- | --- | --- | --- |
| [4x2](../20261226-tinystories-looped-extended/report.md) · [pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936](../20261226-tinystories-looped-extended/runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/result.json) | completed | 81,022.92944 | 26,061.387 | — | — | — |

![Validation perplexity by step](figures/validation-comparison.svg)

# Analysis

## Findings

The shared stack reached 8.857 perplexity. A single run cannot isolate the effect
of training duration.

## Limitations

One seed per architecture. The tokenizer was hashed retrospectively.

## Next experiments

Compare with eight independent blocks.

## Reproduction

- [Cases](
  ../../../alien_ink/xdeck/xperiments/20261226-tinystories-looped-extended/cases.py)
- [pre_tinystories_looped_731k_1ep_mist](
  ../../../alien_ink/zdeck/pre_tinystories_looped_731k_1ep_mist.py)

```sh
python bin/xdeck.py run 20261226-tinystories-looped-extended --dry-run
```

## Artifacts

### 4x2

- [run_config.json](
  runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/run_summary.json)
- [validation.csv](
  runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/validation.csv)
