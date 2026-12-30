from alien_ink.research import Leaderboard

LEADERBOARD = Leaderboard(
    slug="tinystories-energy",
    title="TinyStories · 2.112B tokens · Mist whole-GPU energy per billion tokens",
    protocol="tinystories-bpe6144-seq512-v1",
    metric="gpu_kwh_per_billion_tokens",
    direction="min",
    columns=(
        "trainable_params",
        "final_perplexity",
        "tokens_per_sec",
        "train_runtime_sec",
        "gpu_energy_kwh",
        "gpu_kwh_per_billion_tokens",
    ),
    filters={
        "tokens_trained": 2111569920,
        "status": "completed",
        "hardware": "mist-rtx-3070",
        "gpu_name": "NVIDIA GeForce RTX 3070",
        "gpu_count": 1,
        "precision": "bf16",
    },
    under_params=None,
    run_refs=(),
    pareto=(),
)
