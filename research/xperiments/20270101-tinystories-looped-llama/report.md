# Eight passes through four shared Llama blocks on Mist

2027-01-01 · [Research index](../../README.md)

[Definition](
../../../alien_ink/xdeck/xperiments/20270101-tinystories-looped-llama/xperiment.py)

## Research question

Does deeper recurrence earn its extra training time at 1.48M parameters?

## Hypothesis

Eight passes lower held-out perplexity at fixed tokens versus four.

## Method

Run eight passes overnight. Run one and four separately as controls. Hold seed 101,
tokenizer, 1.9M training stories, three epochs, batch 32 and cosine decay fixed.
Compare validation perplexity at epoch boundaries and time to first evaluation
below 8.81665. Start the clock at training and include validation time. Record peak
CUDA memory reserved by PyTorch during training and validation. Reload the final
and best numbered checkpoints on the same validation blocks, once if they coincide.
The prior GPT-Neo run provides context only because both architecture and capacity
changed.

## Success criteria

Finish three epochs without nonfinite loss or OOM, stay below 7 GiB reserved, and
reproduce both validation losses within 1e-5 after reload. Target below 8.81665.
Claim a recurrence gain only if eight passes beat both controls at epoch three.
Report time cost separately.

## Architecture

`(ABCD)x8`

## Referenced runs

| Case and evidence | Status | trainable_params | tokens_trained | final_eval_loss | final_perplexity | best_perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| [batch-16](../20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b16-mist-ny2027](../20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b16-mist-ny2027/result.json) | completed | 731,088 | 1,266,941,952 | 2.195135 | 8.981214 | 8.981214 |
| [batch-32](../20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b32-mist-ny2027](../20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b32-mist-ny2027/result.json) | completed | 731,088 | 1,266,941,952 | 2.176642 | 8.81665 | 8.81665 |

![Validation perplexity by step](figures/validation-comparison.svg)

## Reproduction

- [Cases](
  ../../../alien_ink/xdeck/xperiments/20270101-tinystories-looped-llama/cases.py)
- [pre_tinystories_looped_llama_3ep_mist](
  ../../../alien_ink/zdeck/pre_tinystories_looped_llama_3ep_mist.py)

```sh
python bin/xdeck.py run 20270101-tinystories-looped-llama --dry-run
python bin/xdeck.py run 20270101-tinystories-looped-llama --case passes-1 --dry-run
python bin/xdeck.py run 20270101-tinystories-looped-llama --case passes-4 --dry-run
```

## Related work

- [20261231-tinystories-batch](../20261231-tinystories-batch/report.md)
