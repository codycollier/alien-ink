# TinyStories · 2.112B tokens · Pareto comparison on Mist

- Protocol `tinystories-bpe6144-seq512-v1`
- min `final_perplexity`
- [Definition](../../alien_ink/xdeck/leaderboards/tinystories-pareto.py)

Minimize trainable_params, final_perplexity, train_runtime_sec. A run is Pareto
optimal when no other run matches or improves every measure and improves at least
one.

| Rank | Case and evidence | trainable_params | final_perplexity | tokens_per_sec | train_runtime_sec | gpu_energy_kwh | Pareto optimal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [8x1](../xperiments/20261227-tinystories-standard-baseline/report.md) · [pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001](../xperiments/20261227-tinystories-standard-baseline/runs/pre-tinystories-gpt-neo-8x1-extended-mist-20261227-220030-000001/result.json) | 982,800 | 7.685019 | 79,984.68345 | 26,399.6784 | 0.960941 | yes |
| 2 | [middle-loop](../xperiments/20261229-tinystories-middle-loop/report.md) · [pre-tinystories-middle-loop-mist-20261229-220641-670215](../xperiments/20261229-tinystories-middle-loop/runs/pre-tinystories-middle-loop-mist-20261229-220641-670215/result.json) | 731,088 | 8.803765 | 84,836.607593 | 24,889.8439 | 0.945927 | yes |
| 3 | [4x2](../xperiments/20261226-tinystories-looped-extended/report.md) · [pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936](../xperiments/20261226-tinystories-looped-extended/runs/pre-tinystories-looped-4x2-extended-mist-20261226-212852-748936/result.json) | 731,088 | 8.856954 | 81,022.92944 | 26,061.387 | — | no |
| 4 | [4x1](../xperiments/20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516](../xperiments/20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-4x1-extended-mist-20261228-182913-826516/result.json) | 731,088 | 9.019238 | 138,156.591094 | 15,283.8884 | 0.553938 | yes |
| 5 | [2x4](../xperiments/20261228-tinystories-recurrence/report.md) · [pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516](../xperiments/20261228-tinystories-recurrence/runs/pre-tinystories-looped-gpt-neo-2x4-extended-mist-20261228-182913-826516/result.json) | 605,232 | 10.272277 | 86,609.301994 | 24,380.4057 | 0.920374 | yes |
| 6 | [2x1](../xperiments/20261228-tinystories-recurrence/report.md) · [pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940](../xperiments/20261228-tinystories-recurrence/runs/pre-tinystories-gpt-neo-2x1-extended-mist-20261229-053923-996940/result.json) | 605,232 | 10.676363 | 211,548.651057 | 9,981.4861 | 0.350177 | yes |

## Exclusions

| Run | Reason |
| --- | --- |
| [batch-16](../xperiments/20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b16-mist-ny2027](../xperiments/20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b16-mist-ny2027/result.json) | incompatible tokens_trained |
| [batch-32](../xperiments/20261231-tinystories-batch/report.md) · [pre-tinystories-middle-loop-b32-mist-ny2027](../xperiments/20261231-tinystories-batch/runs/pre-tinystories-middle-loop-b32-mist-ny2027/result.json) | incompatible tokens_trained |
| [middle-loop-colab](../xperiments/20261231-tinystories-middle-loop-colab/report.md) · [pre-tinystories-middle-loop-3ep-mist](../xperiments/20261231-tinystories-middle-loop-colab/runs/pre-tinystories-middle-loop-3ep-mist/result.json) | incompatible eval_source |
