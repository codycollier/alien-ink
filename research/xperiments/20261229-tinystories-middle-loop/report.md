# Specializing the outer layers of a looped transformer

2026-12-29 · [Research index](../../README.md)

[Definition](
../../../alien_ink/xdeck/xperiments/20261229-tinystories-middle-loop/xperiment.py)

## Research question

Can independent outer layers improve a shared stack?

## Hypothesis

Retrospective reconstruction. Repeating only the middle blocks could let the outer
blocks specialize.

## Method

Train on 1.9 million TinyStories examples for five epochs with the indicated block
sequence. Each letter denotes one set of weights.

## Success criteria

Retrospective. Beat 8.857 and test whether perplexity comes within 1% of 7.685.

## Architecture

`ABCBCBCD`

## Experimental controls

| Case | Train examples | Seed | Epochs | Optimizer | Learning rate | Schedule | Block size | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| middle-loop | 1,900,000 | 101 | 5 | adamw_torch | 0.0006 | cosine | 512 | bf16 |

## Results

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [middle-loop](../20261229-tinystories-middle-loop/report.md) · [pre-tinystories-middle-loop-mist-20261229-220641-670215](../20261229-tinystories-middle-loop/runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/result.json) | completed | 731,088 | 2,111,569,920 | 2.175179 | 8.803765 | 8.803765 |

## Referenced runs

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [4x2](../20261226-tinystories-looped-extended/report.md) · [pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936](../20261226-tinystories-looped-extended/runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/result.json) | completed | 731,088 | 2,111,569,920 | 2.181203 | 8.856954 | 8.856954 |
| [8x1](../20261227-tinystories-standard-baseline/report.md) · [pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001](../20261227-tinystories-standard-baseline/runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/result.json) | completed | 982,800 | 2,111,569,920 | 2.039273 | 7.685019 | 7.685019 |
| [2x1](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940](../20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/result.json) | completed | 605,232 | 2,111,569,920 | 2.368032 | 10.676363 | 10.676363 |
| [4x1](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516](../20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/result.json) | completed | 731,088 | 2,111,569,920 | 2.19936 | 9.019238 | 9.019238 |
| [2x4](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516](../20261228-tinystories-recurrence/runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/result.json) | completed | 605,232 | 2,111,569,920 | 2.329449 | 10.272277 | 10.272277 |

## Training efficiency and whole-GPU estimates

| Case and evidence | Status | tokens_per_sec | train_runtime_sec | gpu_mean_power_w | gpu_peak_memory_mib | gpu_energy_kwh |
| --- | --- | --- | --- | --- | --- | --- |
| [middle-loop](../20261229-tinystories-middle-loop/report.md) · [pre-tinystories-middle-loop-mist-20261229-220641-670215](../20261229-tinystories-middle-loop/runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/result.json) | completed | 84,836.607593 | 24,889.8439 | 136.816376 | 1,241 | 0.945927 |

![Validation perplexity by step](figures/validation-comparison.svg)

# Analysis

## Findings

Middle looping reached 8.804, a small improvement over 8.857 at the same parameter
count and effective depth. It remained well outside 1% of the independent baseline.

## Limitations

One seed per architecture. The tokenizer was hashed retrospectively.

## Next experiments

Repeat across seeds before attributing the small gain to specialization. Test
pass-specific normalization.

## Reproduction

- [Cases](
  ../../../alien_ink/xdeck/xperiments/20261229-tinystories-middle-loop/cases.py)
- [pre_tinystories_looped_731k_1ep_mist](
  ../../../alien_ink/zdeck/pre_tinystories_looped_731k_1ep_mist.py)

```sh
python bin/xdeck.py run 20261229-tinystories-middle-loop --dry-run
```

## Related work

- [20261226-tinystories-looped-extended](
  ../20261226-tinystories-looped-extended/report.md)
- [20261227-tinystories-standard-baseline](
  ../20261227-tinystories-standard-baseline/report.md)
- [20261228-tinystories-recurrence](../20261228-tinystories-recurrence/report.md)

## Artifacts

### middle-loop

- [gpu.csv](runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/gpu.csv)
- [run_config.json](
  runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/run_summary.json)
- [validation.csv](
  runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/validation.csv)
