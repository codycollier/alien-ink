# Quick Reference

## xdeck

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

## zdeck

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
