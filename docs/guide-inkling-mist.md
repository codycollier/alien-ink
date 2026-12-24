# Inkling 2 Mini Base LoRA on Mist

This experimental recipe targets one BF16-capable RTX 3070 with 8 GiB VRAM
and 94 GiB system RAM. Training and evaluation run locally. The first run
downloads the pinned [Mini Base checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a)
into the Hugging Face cache. Allow at least 20 GiB of disk space for the
weights and additional space for dependencies. Frozen BF16 weights alone
take about 49 GiB of RAM. Leave headroom for dequantization and CUDA.

## Verify one step

Run from the repository root. The optional extra installs native Inkling
support and PEFT. Other manifests retain full-parameter training.

```bash
uv sync --extra inkling --extra test
INKLING_MIST_SMOKE=1 .venv/bin/python -m pytest -qs tests/test_inkling.py::test_mist_optimizer_and_greedy_eval
```

The test uses one synthetic example in `tests/fixtures/inkling-geo.json`.
It checks an optimizer update, releases the training model, reloads the
adapter, compares logits, and runs a two-token greedy evaluation. It
writes to `output/train/inkling-mist-smoke/`. A correct answer is not
expected after a single step. Once cached, set `HF_HUB_OFFLINE=1` to
work offline.

On Mist, the fixture took 13.42 seconds for one forward, backward and
optimizer update with 69,632 trainable parameters. Peak PyTorch CUDA
allocation was 5.65 GiB and peak process RSS was 63.58 GiB, including
checkpoint loading. The timer excludes loading, evaluation and saving.
These measurements cover one short example. A full epoch or longer
sequences may use more memory.

## Train and evaluate the geo dataset

Provide `/tmp/population-basic/geo-us-states.json` as a JSON array of
objects with `slug`, `prompt`, and `completion` strings. The manifest
uses the same examples for training and evaluation to measure memorization.
Keep examples within 128 tokens. Prompt labels are masked.

```bash
recipe=sft_inkling-2-mini-base_geo_fact_memorize_mist
.venv/bin/python "alien_ink/zdeck/$recipe.py"
.venv/bin/python bin/mist-eval-model-general.py "$recipe" \
    --evals /tmp/population-basic/geo-us-states.json
```

For background training, activate the environment and run the following
command. W&B is disabled.

```bash
./bin/mist-train-finetune-general.sh --zdeck sft_inkling-2-mini-base_geo_fact_memorize_mist
```

The run starts fresh and trains one epoch with one example per update.

Transformers dequantizes the published experts on CPU. Accelerate streams
the first 23 blocks during the native three-pass forward. The final block,
embeddings, normalization and output head stay on CUDA. Only rank-8 LoRA
parameters on the final query and value projections receive gradients.
The vision encoder remains frozen on CPU. Eager attention, disabled KV
caching and repeated host transfers make generation particularly slow.

Find the final adapter and tokenizer under
`output/train/sft-inkling-2-mini-base-geo-fact-memorize-mist/`.
Keep `adapter_config.json` with `adapter_model.safetensors`. It records
the exact base revision and PEFT settings. `inkling.json` records step
duration, peak process RSS, peak CUDA allocations and reservations in
bytes, and trainable parameter count. The usual `run_config.json` and
`run_summary.json` accompany them. Checkpoints omit frozen weights and
optimizer state. Evaluation uses the final adapter. The standard dense
FLOP estimate does not account for sparse experts or recurrent passes.
