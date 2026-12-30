from alien_ink.research import Leaderboard

LEADERBOARD = Leaderboard(
    slug="tinystories-throughput",
    title="TinyStories · 2.112B tokens · Mist throughput",
    protocol="tinystories-bpe6144-seq512-v1",
    metric="tokens_per_sec",
    direction="max",
    columns=(
        "trainable_params",
        "final_perplexity",
        "tokens_per_sec",
        "train_runtime_sec",
        "gpu_energy_kwh",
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
