# Quick Reference

## xdeck - single model training operations

```text
> ./bin/xdeck.py list
> ./bin/xdeck.py list --series tinystories-recurrence
> ./bin/xdeck.py list --tag recurrence
> ./bin/xdeck.py show 20261228-tinystories-recurrence
> ./bin/xdeck.py new my-xperiment
> ./bin/xdeck.py run 20261228-tinystories-recurrence --dry-run
> ./bin/xdeck.py run 20261228-tinystories-recurrence --case 2x1 --foreground
> ./bin/xdeck.py run 20261228-tinystories-recurrence --capture
> ./bin/xdeck.py capture <slug> --case <case> --run-dir <dir> --validation <csv>
> ./bin/xdeck.py report 20261228-tinystories-recurrence
> ./bin/xdeck.py leaderboard tinystories-2b-perplexity
> ./bin/xdeck.py build
> ./bin/xdeck.py check
```

## zdeck - research experiments

```text
> ./bin/zdeck.py list
> ./bin/zdeck.py list --stage pre
> ./bin/zdeck.py list --stage sft
> ./bin/zdeck.py list --family gpt-neo
> ./bin/zdeck.py show pre_tinystories_1m_1ep_mist
> ./bin/zdeck.py check
> ./bin/zdeck.py check pre_tinystories_1m_1ep_mist
> ./bin/zdeck.py run pre_tinystories_1m_1ep_mist --dry-run
> ./bin/zdeck.py run pre_tinystories_1m_1ep_mist
```

## colab - remote GPU/TPU runs

```text
# verify auth (triggers oauth2 browser flow on first run)
> colab sessions
> colab whoami

# quick CLI + GPU smoke test (~15s)
> colab new -s smoke --gpu T4
> echo "import torch; print(torch.cuda.get_device_name(0))" | colab exec -s smoke
> colab stop -s smoke

# dry-run and short end-to-end zdeck run on Colab
> ./bin/zdeck.py run pre_tinystories_1m_5k_mist --colab --colab-accelerator T4 --no-wandb --dry-run
> ./bin/zdeck.py run pre_tinystories_1m_5k_mist --colab --colab-accelerator T4 --no-wandb
> ./bin/zdeck.py run pre_tinystories_1m_1ep_mist --colab --colab-accelerator L4
```

## Upcoming experiments

```text
# colab A100 — 3-epoch middle-loop TinyStories (push manifest to main first)
> ./bin/zdeck.py run pre_tinystories_middle_loop_3ep_mist --colab --colab-accelerator A100 --dry-run
> ./bin/zdeck.py run pre_tinystories_middle_loop_3ep_mist --colab --colab-accelerator A100

# local mist — 3-epoch middle-loop TinyStories
> ./bin/zdeck.py run pre_tinystories_middle_loop_3ep_mist --dry-run
> ./bin/zdeck.py run pre_tinystories_middle_loop_3ep_mist
```
