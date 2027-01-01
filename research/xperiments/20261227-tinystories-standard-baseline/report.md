# Eight independent blocks

2026-12-27 · [Research index](../../README.md)

[Definition](
../../../alien_ink/xdeck/xperiments/20261227-tinystories-standard-baseline/xperiment.py)

## Research question

What is the cost of tying layers at effective depth eight?

## Hypothesis

Retrospective reconstruction. Independent layers could use additional capacity to
reduce loss.

## Method

Train on 1.9 million TinyStories examples for five epochs with the indicated block
sequence. Each letter denotes one set of weights.

## Success criteria

Retrospective. Beat the shared four-block stack at the same token budget.

## Architecture

`ABCDEFGH`

## Experimental controls

| Case | Train examples | Seed | Epochs | Optimizer | Learning rate | Schedule | Block size | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8x1 | 1,900,000 | 101 | 5 | adamw_torch | 0.0006 | cosine | 512 | bf16 |

## Results

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [8x1](../20261227-tinystories-standard-baseline/report.md) · [pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001](../20261227-tinystories-standard-baseline/runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/result.json) | completed | 982,800 | 2,111,569,920 | 2.039273 | 7.685019 | 7.685019 |

## Referenced runs

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [4x2](../20261226-tinystories-looped-extended/report.md) · [pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936](../20261226-tinystories-looped-extended/runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/result.json) | completed | 731,088 | 2,111,569,920 | 2.181203 | 8.856954 | 8.856954 |

## Training efficiency and whole-GPU estimates

| Case and evidence | Status | tokens_per_sec | train_runtime_sec | gpu_mean_power_w | gpu_peak_memory_mib | gpu_energy_kwh |
| --- | --- | --- | --- | --- | --- | --- |
| [8x1](../20261227-tinystories-standard-baseline/report.md) · [pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001](../20261227-tinystories-standard-baseline/runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/result.json) | completed | 79,984.68345 | 26,399.6784 | 131.039019 | 1,430 | 0.960941 |

![Validation perplexity by step](figures/validation-comparison.svg)

# Analysis

## Findings

Eight independent blocks reached 7.685 versus 8.857 with sharing. Parameter count
also rose by 251,712, so capacity and sharing are confounded.

## Limitations

One seed per architecture. The tokenizer was hashed retrospectively.

## Next experiments

Compare at equal parameter counts.

## Reproduction

- [Cases](
  ../../../alien_ink/xdeck/xperiments/20261227-tinystories-standard-baseline/cases.py)
- [pre_tinystories_1m_1ep_mist](
  ../../../alien_ink/zdeck/pre_tinystories_1m_1ep_mist.py)

```sh
python bin/xdeck.py run 20261227-tinystories-standard-baseline --dry-run
```

## Related work

- [20261226-tinystories-looped-extended](
  ../20261226-tinystories-looped-extended/report.md)

## Artifacts

### 8x1

- [gpu.csv](
  runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/gpu.csv)
- [run_config.json](
  runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/run_summary.json)
- [validation.csv](
  runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/validation.csv)
