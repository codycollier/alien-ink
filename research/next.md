# Tonight on Mist · 2027-01-01

Run once from the repository root in tmux. The default trains from scratch
on 1.9M TinyStories for three epochs, with four blocks shared across eight
passes. W&B is enabled. Leave the one- and four-pass controls for later.

```sh
slug=20270101-tinystories-looped-llama
.venv/bin/python bin/xdeck.py run "$slug" --capture &&
  .venv/bin/python bin/xdeck.py build &&
  .venv/bin/python bin/xdeck.py check
```

The launcher prints the worker log path under `output/logs/`. If interrupted,
check that log and existing runs before relaunching. A new launch starts over.

## Afterward

Review the [report](xperiments/20270101-tinystories-looped-llama/report.md).
Check final and best checkpoint reloads, peak CUDA reservation below 7 GiB,
and time to perplexity below 8.81665. That prior GPT-Neo score is context.
Compare against both controls before attributing gains to recurrence.
