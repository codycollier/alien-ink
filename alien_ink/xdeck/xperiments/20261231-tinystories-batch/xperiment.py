from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="20261231-tinystories-batch",
    title="Effective batch size in a three-epoch middle loop",
    date="2026-12-31",
    series="tinystories-recurrence",
    tags=("tinystories", "pretraining", "gpt-neo", "recurrence", "mist"),
    description="Does doubling the effective batch improve final perplexity on Mist?",
    hypothesis="Batch 32 will outperform batch 16 and approach the Colab result.",
    method=(
        "Train A(BC)x3D on 1.9M stories for three epochs with seed 101. "
        "Accumulate four or eight microbatches of four blocks per update. "
        "Keep 200 warmup steps and cosine decay to the end of training."
    ),
    success_criteria=(
        "Batch 32 beats batch 16 and finishes within 1% of 8.521. "
        "Verify both checkpoints by reloading and evaluating them."
    ),
    executor="tinystories",
    manifests=("pre_tinystories_middle_loop_3ep_mist",),
    references=("20261231-tinystories-middle-loop-colab",),
    architecture="ABCBCBCD",
)
