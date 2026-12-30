# Xdeck

- [Research index](INDEX.md)
- [TinyStories series](series/tinystories-recurrence.md)
- [2.112B-token leaderboard](leaderboards/tinystories-2b-perplexity.md)

A zdeck manifest defines a training run. An xperiment records a question, the cases
investigated, evidence from individual executions and what we learned. Definitions
are trusted Python files. The archive commands use the standard library and work
offline from a checkout. Training requires the usual Alien Ink environment.

- The [research library](../alien_ink/research/) defines the types and implements
  capture, ranking and reporting.
- The [xdeck](../alien_ink/xdeck/) holds executable definitions, alongside the
  [zdeck](../alien_ink/zdeck/) training manifests.
- This directory holds the evidence and published findings.

## Workflow

Run these commands from the repository root with Python 3.11 or later.

```sh
python bin/xdeck.py new tinystories-loop-normalization
python bin/xdeck.py list --tag recurrence
python bin/xdeck.py list --series tinystories-recurrence
slug=20261229-tinystories-middle-loop
python bin/xdeck.py show "$slug"
python bin/xdeck.py run "$slug" --dry-run
python bin/xdeck.py report "$slug"
python bin/xdeck.py leaderboard tinystories-2b-perplexity
python bin/xdeck.py build
python bin/xdeck.py check
```

The `new` command creates two directories with the same dated slug.

- Edit `alien_ink/xdeck/xperiments/<slug>/xperiment.py` to describe the experiment.
- Write findings in `research/xperiments/<slug>/analysis.md`. Captured runs,
  figures and the report live alongside it.

### Experiment definitions

- Define one frozen `XPERIMENT` with the directory slug, an ISO date, lowercase
  tags, optional series, research intent, runner and manifest names.
- Use `references` for other xperiment slugs and `run_refs` for specific run names.
- Preserve original hypotheses.
- Write series notes above the generated listing marker.
- Build refreshes reports, figures, series listings, leaderboards and the index.
- Check validates the archive and compares generated files without writing.

## Execution recipes

- For five-epoch TinyStories experiments, set `executor="tinystories"` and specify
  one base manifest in `manifests`.
- Put a tuple named `CASES` in [cases.py](
  ../alien_ink/xdeck/xperiments/20261228-tinystories-recurrence/cases.py) beside
  the definition.
- Each case specifies the architecture and an optional naming override.
- The executor applies the subset, training schedule and validation settings.
- Default cases run in definition order.
- Select a single case by name, including controls marked `default=False`.

```sh
slug=20261228-tinystories-recurrence
python bin/xdeck.py run "$slug" --dry-run
python bin/xdeck.py run "$slug" --case 2x4 --dry-run --no-wandb
python bin/xdeck.py run "$slug" --case 2x1 --dry-run
```

- Single-case recipes launch in the background.
- Multi-case recipes wait for each worker and keep separate logs.
- Use `--foreground` for interactive training.
- The older extended TinyStories script names remain compatibility entrypoints.

For custom execution, leave `executor` empty and set `runner` to a
repository-relative Python path such as
`alien_ink/xdeck/xperiments/<slug>/runner.py`. Arguments after the slug pass
through to the script.

## Recording runs

The extended TinyStories launchers accept `--capture` for the current xperiment or
`--capture SLUG` for a specific destination. For example,
`python bin/xdeck.py run "$slug" --capture` starts training and captures the
completed run.

- Each recurrence worker captures independently.
- Capture errors print a retry command in the worker log.
- For external GPU traces, use manual capture **instead** so the first record
  includes the trace.

```sh
python bin/xdeck.py capture "$slug" --case middle-loop \
  --run-dir "output/train/$run_name" --validation "output/logs/$stem.csv" \
  --gpu "output/logs/$stem.gpu.csv" --timezone America/Chicago
```

- Use the actual run directory and log stem.
- GPU and validation files are optional.
- Supply `--status interrupted` or `--status failed` if only a configuration
  survived.
- Add selected text with `--samples path.txt`.
- Repeated executions need unique run names.
- You can repeat an identical capture. Capture rejects changes to evidence for
  the same run.

### Storage and privacy

- Keep input files inside the checkout and avoid symlinks.
- Capture retains sanitized configuration, summary, validation, interval-specific
  GPU samples and selected text up to 1 MiB each.
- Larger files stay local with size, source path and SHA-256 of the processed
  content.
- An xperiment over 5 MiB triggers a warning.
- Review evidence for private content before committing.
- Leave logs, checkpoints, datasets, tokenizer binaries and W&B directories in
  working storage.

## Comparison rules

- Add one `LEADERBOARD` per Python file in
  [the leaderboard archive](../alien_ink/xdeck/leaderboards/).
- The slug matches the filename stem.
- A board selects an evaluation protocol from
  [the comparison module](../alien_ink/research/leaderboard.py), exact filters,
  optional strict parameter ceiling and optional curated `run_refs`.
- Ranking uses unrounded values, then run names.
- The Pareto board minimizes parameters, final perplexity and runtime.
- A dash indicates missing data.

### TinyStories evaluation

- TinyStories v1 uses the pinned validation split, a 10,000-row shuffle buffer with
  seed 101 and the first 1,000 shuffled examples.
- The 6,144-token BPE tokenizer packs across documents at length 512.
- Perplexity is the exponential of evaluation loss.
- All initial boards require 2,111,569,920 estimated tokens.
- Shorter runs remain in local storage for separate budgets.

### Provenance and GPU measurements

- The December 2026 research descriptions are retrospective.
- Original Git state and command arguments were unavailable.
- The tokenizer digest comes from the local tokenizer at import.
- The runner hook records Git state before training and worker arguments.
- GPU traces use local nvidia-smi timestamps, memory in MiB, watts, utilization and
  temperature.
- The estimated interval begins at configuration creation and spans training
  runtime.
- Energy is sampled mean power times runtime for the whole GPU, including unrelated
  work.
- The 4×2 run has no trace.
