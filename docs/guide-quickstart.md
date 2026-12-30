# Quickstart

The daily commands: setup, running zdeck programs, completions, and evals.

Alien Ink does local GPU training on Mist (RTX 3070, ~8 GB) in two stages:
from-scratch pretraining (`pre`) of **GPT-2**, **GPT-NeoX**, **Pythia**,
**Llama/SmolLM2**, and **Gemma** architectures, and supervised fine-tuning
(`sft`) of pretrained checkpoints, including [Inkling LoRA](guide-inkling-mist.md). Corpora: WikiText-103, English Wikipedia,
C4, and geo-us-states — as a stream, a materialized subset, or a complete
materialized split.

## Setup

```bash
./bin/setup.sh
source .venv/bin/activate
cp -n .env.example .env   # set HF_TOKEN and WANDB_API_KEY
```

## Zdeck

Each program is a fully explicit `Manifest` (every data / model / hardware /
wandb / schedule field spelled out, including `stage`) plus a thin `main`.
Filenames mirror `run_name` (underscores vs hyphens), including the host
token — e.g. `pre_gemma_c4_5k_mist.py` ↔ `pre-gemma-c4-5k-mist`. W&B identity
is set on the manifest (no package defaults). Swap or retune `hardware` when
moving GPUs; clone a zdeck program when preserving an ablation over time.

Use `bin/zdeck.py` for one manifest and [`bin/xdeck.py`](../research/README.md)
for research experiments. Run commands from the checkout root in the project environment.

```bash
deck=pre_tinystories_1m_1ep_mist
python bin/zdeck.py list
python bin/zdeck.py list --stage pre --family gpt-neo
python bin/zdeck.py list --stage sft --family pythia
python bin/zdeck.py show "$deck"
python bin/zdeck.py check "$deck"
python bin/zdeck.py check
python bin/zdeck.py run "$deck" --dry-run
```

Unfiltered listing works without training dependencies. Family filters match the
architecture for pretraining and the checkpoint name or its hyphen-delimited
prefix for fine-tuning. Use a short name, module or trusted Python file for
`show`, `check` and `run`. With no names, `check` validates every manifest,
reports all failures and exits nonzero if any fail. Validation checks configured
local data paths. A dry run previews the launch even when those files are missing.

To train, choose one of the following commands. The default launches a detached
worker and prints its PID and timestamped log under `output/train/`. Foreground
training uses the current terminal. Both modes accept `--no-wandb` for a one-run
override. The manifest determines the stage and output directory.

```bash
python bin/zdeck.py run "$deck"
python bin/zdeck.py run "$deck" --foreground --no-wandb
```

Representative programs (see `alien_ink/zdeck/` for the full deck):

```bash
python alien_ink/zdeck/pre_gpt-2_wikitext_5k_mist.py        # GPT-2, 5k steps, WikiText stream
python -m alien_ink.zdeck.pre_gemma_c4_50k_mist             # Gemma (Mist-sized), 50k steps, C4 stream
python alien_ink/zdeck/pre_pythia-160m_wikitext_4ep_mist.py # Pythia-160M, 4 epochs, WikiText complete
python alien_ink/zdeck/pre_smollm2-135m_wikitext_4ep_mist.py # SmolLM2-135M, 4 epochs, WikiText complete
python alien_ink/zdeck/pre_gpt-neox_curriculum_geo_mist.py  # GPT-NeoX, curriculum: C4 then geo-us-states
python alien_ink/zdeck/sft_pythia-160m_geo_mist.py          # SFT pythia-160m on geo-us-states
./bin/mist-train-baseline-perf.sh gpt-2                    # comparable 0.25-epoch perf baselines
./bin/mist-train-baseline-perf.sh gpt-neox
./bin/mist-train-baseline-perf.sh pythia                   # Pythia-160M
```

The Mist shell launchers default to the Gemma performance baseline and the
Pythia-410M geography sentence fine-tune. Use `--zdeck` to select a manifest
by short name, module, or file path. Add `--dry-run` to preview the target and
log path without starting training.

```bash
./bin/mist-train-pretrain-general.sh --zdeck pre_gpt-2_wikitext_5k_mist --dry-run
./bin/mist-train-finetune-general.sh --dry-run
```

Checkpoints land under `output/train/<run_name>/`. Discovery prefers a final
save, then the highest numbered checkpoint with matching configuration and
weights. Sharded saves need every file listed in the weight index.

## Completions and evals

Interactive completions against a checkpoint:

```bash
./bin/mist-chat-with-model.py pre_gpt-2_wikitext_5k_mist
```

Score a checkpoint against an external eval JSON (prompt/completion pairs):

```bash
./bin/mist-eval-model-general.py sft_pythia-160m_geo_mist --evals /path/to/eval.json
```

## Manifest composition

```python
from alien_ink.zdeck.pre_gemma_c4_5k_mist import MANIFEST

# One-off tweaks via composition; for lasting ablations, copy a zdeck module
MANIFEST.with_schedule(learning_rate=3e-4).variant(run_name="pre-wt-lr3e-4-mist").train()
MANIFEST.with_hardware(per_device_train_batch_size=2, gradient_accumulation_steps=16).train()
```

See the [pretraining reference](reference-pretraining.md) for data flow and
manifests, [model families](reference-model-families.md) for architectures,
[datasets](reference-datasets.md) for corpora, and
[completions and evals](reference-completions-and-eval.md) for generation and
scoring details.

## Run artifacts

Training writes `run_config.json` and `run_summary.json` under the run's output
folder. In new run configs, `model_size` contains measured parameter counts;
`model` contains the pretrained-model configuration for SFT, while `arch`
contains the architecture configuration for pretraining. Older pretraining
configs stored parameter counts under `model`. Historical files are unchanged;
readers supporting both layouts should check `model_size` first.
