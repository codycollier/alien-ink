# Tiny MoE on Mist

These Mixtral models start from random weights. Both use the
[TinyStories setup](guide-tinystories-mist.md), six 128-wide layers,
four attention heads, full attention with RoPE, tied embeddings and
256-wide SiLU experts. Each token selects two experts per layer.

| Zdeck | Total parameters | Active per token |
|---|---:|---:|
| pre_tinystories_moe_4x_5k_mist | 3,543,680 | 2,364,032 |
| pre_tinystories_moe_8x_5k_mist | 5,906,048 | 2,367,104 |

The active count includes shared weights and selected experts. The larger
router adds 3,072 active weights. FLOP estimates use active non-embedding
weights. All experts occupy GPU memory and sparse dispatch adds overhead.

## Run on Mist

Prepare the shared tokenizer once if missing. From the repository root run

```sh
.venv/bin/python bin/prepare-tinystories-tokenizer.py
bin/adhoc/xperiment-tinystories-moe-mist.py --smoke
bin/adhoc/xperiment-tinystories-moe-routing-mist.py --smoke
```

Smoke mode runs ten optimizer steps per model, evaluates on 32 stories
and reloads the checkpoint on CPU. Check for finite losses and peak
allocated memory below 7 GiB on the 8 GB RTX 3070. CPU runs leave
`peak_gib` blank. GPU memory has yet to be measured.

Remove `--smoke` for 5,000 steps (4 examples × 4 accumulation steps ×
512 tokens × 5,000 updates = 40,960,000 tokens per model). Use
`--dry-run` to list runs or `--wandb` to enable tracking. Runs execute
sequentially in the foreground with timestamped checkpoints under
`output/train/` and a comparison CSV under `output/logs/`.

The first runner compares GPT-Neo 3M with both top-2 decks. The routing
runner compares top-1 and top-2 for each expert count. Top-1 uses less
compute and Mixtral normalizes its one selected weight to one, so the
balancing loss is particularly important for router gradients.

Training includes the router penalty (coefficient 0.001). Compare models
using validation cross-entropy and perplexity. Utilization is the fraction
of layer/expert pairs selected at least once during validation. Imbalance
averages each layer's busiest expert share divided by its uniform share.
One means perfectly balanced. A high utilization can coexist with skewed
routing, so inspect both measures.
