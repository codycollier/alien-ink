# Recurrence at fixed parameter counts

2026-12-28 · [Research index](../../README.md)

[Definition](
../../../alien_ink/xdeck/xperiments/20261228-tinystories-recurrence/xperiment.py)

## Research question

Does extra depth help when the number of distinct blocks stays fixed?

## Hypothesis

Retrospective reconstruction. Repeated passes could improve both two- and
four-block models.

## Method

Train on 1.9 million TinyStories examples for five epochs with the indicated block
sequence. Each letter denotes one set of weights. Run the 2×1 control separately
with `--case 2x1`.

## Success criteria

Retrospective. Reduce perplexity against each corresponding single-pass control.

## Architecture

`ABCD · ABABABAB · AB`

## Experimental controls

| Case | Train examples | Seed | Epochs | Optimizer | Learning rate | Schedule | Block size | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2x1 | 1,900,000 | 101 | 5 | adamw_torch | 0.0006 | cosine | 512 | bf16 |
| 4x1 | 1,900,000 | 101 | 5 | adamw_torch | 0.0006 | cosine | 512 | bf16 |
| 2x4 | 1,900,000 | 101 | 5 | adamw_torch | 0.0006 | cosine | 512 | bf16 |

## Results

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [2x1](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940](../20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/result.json) | completed | 605,232 | 2,111,569,920 | 2.368032 | 10.676363 | 10.676363 |
| [4x1](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516](../20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/result.json) | completed | 731,088 | 2,111,569,920 | 2.19936 | 9.019238 | 9.019238 |
| [2x4](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516](../20261228-tinystories-recurrence/runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/result.json) | completed | 605,232 | 2,111,569,920 | 2.329449 | 10.272277 | 10.272277 |

## Referenced runs

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [4x2](../20261226-tinystories-looped-extended/report.md) · [pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936](../20261226-tinystories-looped-extended/runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/result.json) | completed | 731,088 | 2,111,569,920 | 2.181203 | 8.856954 | 8.856954 |
| [8x1](../20261227-tinystories-standard-baseline/report.md) · [pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001](../20261227-tinystories-standard-baseline/runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/result.json) | completed | 982,800 | 2,111,569,920 | 2.039273 | 7.685019 | 7.685019 |

## Training efficiency and whole-GPU estimates

| Case and evidence | Status | tokens_per_sec | train_runtime_sec | gpu_mean_power_w | gpu_peak_memory_mib | gpu_energy_kwh |
| --- | --- | --- | --- | --- | --- | --- |
| [2x1](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940](../20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/result.json) | completed | 211,548.651057 | 9,981.4861 | 126.297708 | 1,070 | 0.350177 |
| [4x1](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516](../20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/result.json) | completed | 138,156.591094 | 15,283.8884 | 130.475831 | 1,729 | 0.553938 |
| [2x4](../20261228-tinystories-recurrence/report.md) · [pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516](../20261228-tinystories-recurrence/runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/result.json) | completed | 86,609.301994 | 24,380.4057 | 135.90197 | 1,399 | 0.920374 |

![Validation perplexity by step](figures/validation-comparison.svg)

# Analysis

## Findings

Repeating two blocks lowered perplexity from 10.676 to 10.272. Repeating four
lowered it from 9.019 to 8.857. Both gains required additional compute.

## Limitations

One seed per architecture. The tokenizer was hashed retrospectively.

## Next experiments

Test whether keeping the first and last blocks independent improves sharing.

## Reproduction

- [Cases](
  ../../../alien_ink/xdeck/xperiments/20261228-tinystories-recurrence/cases.py)
- [pre_tinystories_1m_1ep_mist](
  ../../../alien_ink/zdeck/pre_tinystories_1m_1ep_mist.py)

```sh
python bin/xdeck.py run 20261228-tinystories-recurrence --dry-run
python bin/xdeck.py run 20261228-tinystories-recurrence --case 2x1 --dry-run
```

## Related work

- [20261226-tinystories-looped-extended](
  ../20261226-tinystories-looped-extended/report.md)
- [20261227-tinystories-standard-baseline](
  ../20261227-tinystories-standard-baseline/report.md)

## Artifacts

### 2x1

- [gpu.csv](
  runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/gpu.csv)
- [run_config.json](
  runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/run_summary.json)
- [validation.csv](
  runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/validation.csv)

### 4x1

- [gpu.csv](
  runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/gpu.csv)
- [run_config.json](
  runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/run_summary.json)
- [validation.csv](
  runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/validation.csv)

### 2x4

- [gpu.csv](
  runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/gpu.csv)
- [run_config.json](
  runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/run_config.json)
- [run_summary.json](
  runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/run_summary.json)
- [validation.csv](
  runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/validation.csv)
