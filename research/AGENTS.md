# Research archive instructions

Research definitions live in `alien_ink/xdeck/`; captured evidence, generated
reports and human analysis live here. Keep `README.md` as the reader-facing
research index. It is generated from the canonical xperiment and leaderboard
definitions; do not hand-edit entries or invent results.

## Updating the archive

- Add or update xperiment definitions under
  `alien_ink/xdeck/xperiments/<slug>/xperiment.py`. Keep the dated slug, ISO
  date, lowercase tags, optional series, research intent, runner and manifest
  names explicit. Preserve original hypotheses; use `references` for related
  xperiment slugs and `run_refs` for specific executions.
- Add one `LEADERBOARD` per Python file under
  `alien_ink/xdeck/leaderboards/`. Its slug matches the filename. Use the
  comparison protocols and exact filters, parameter ceilings and curated
  `run_refs` to define its policy. Ranking uses unrounded values, then run
  names. The Pareto board minimizes parameters, final perplexity and runtime;
  a dash means data is missing.
- Write interpretation in `xperiments/<slug>/analysis.md`. Keep captured
  runs, figures and generated reports beside it. Write series context above
  the generated listing marker in `series/<name>.md`.
- From the repository root, run `python bin/xdeck.py build` to refresh
  reports, figures, series listings, leaderboards and this README. Run
  `python bin/xdeck.py check` to validate the archive and confirm generated
  files are current without writing. Never edit generated entries by hand.

## Runs and evidence

- For five-epoch TinyStories experiments, set `executor="tinystories"`, name
  one base manifest, and define `CASES` in a neighboring `cases.py`. Cases
  specify architecture and optional naming override; default cases run in
  definition order. A single case runs in the background; multi-case recipes
  wait for each worker and keep separate logs. Use `--foreground` for
  interactive training. Custom execution leaves `executor` empty and points
  `runner` to a repository-relative Python script; arguments after the slug
  pass through. Older extended TinyStories script names remain compatibility
  entrypoints.
- Use `python bin/xdeck.py run <slug> --dry-run` to inspect a recipe. The
  extended TinyStories launchers accept `--capture` for the current experiment
  or `--capture <slug>` for a destination. For external GPU traces, manually
  capture the completed run so the first record includes the trace. Use actual
  run and log names; GPU and validation files are optional. Set status to
  `interrupted` or `failed` when only a configuration survived. Add selected
  text with `--samples`. Give repeated executions unique run names. Identical
  captures are idempotent; conflicting evidence for one run is rejected.
- Keep inputs inside the checkout and avoid symlinks. Capture retains
  sanitized configuration, summaries, validation, interval-specific GPU
  samples and selected text up to 1 MiB each. Larger files stay local with
  size, source path and SHA-256 of processed content. An experiment over 5 MiB
  warns. Review evidence for private content before committing. Keep logs,
  checkpoints, datasets, tokenizer binaries and W&B directories in working
  storage.

## Interpretation and provenance

- TinyStories v1 uses the pinned validation split, a 10,000-row shuffle buffer
  with seed 101 and the first 1,000 shuffled examples. Its 6,144-token BPE
  tokenizer packs across documents at length 512. Perplexity is the
  exponential of evaluation loss. Initial boards require 2,111,569,920
  estimated tokens; shorter runs remain local for separate budgets.
- The December 2026 research descriptions are retrospective; original Git
  state and command arguments were unavailable. The tokenizer digest comes
  from the local tokenizer at import. The runner hook records Git state before
  training and worker arguments.
- GPU traces use local nvidia-smi timestamps, memory in MiB, watts, utilization
  and temperature. The estimated interval starts at configuration creation
  and spans training runtime. Energy is sampled mean power times runtime for
  the whole GPU, including unrelated work. The 4×2 run has no trace.
