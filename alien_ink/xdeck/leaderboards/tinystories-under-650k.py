from alien_ink.research import Leaderboard

LEADERBOARD = Leaderboard(
    slug="tinystories-under-650k",
    title="TinyStories · 2.112B tokens · Under 650K parameters",
    protocol="tinystories-bpe6144-seq512-v1",
    metric="final_perplexity",
    direction="min",
    columns=(
        "trainable_params",
        "final_perplexity",
        "tokens_per_sec",
        "train_runtime_sec",
        "gpu_energy_kwh",
    ),
    filters={"tokens_trained": 2111569920, "status": "completed"},
    under_params=650000,
    run_refs=(),
    pareto=(),
)
