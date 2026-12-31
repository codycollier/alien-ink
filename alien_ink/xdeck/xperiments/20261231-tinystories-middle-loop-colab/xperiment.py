from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="20261231-tinystories-middle-loop-colab",
    title="Three epochs of middle-loop training on Colab",
    date="2026-12-31",
    series="tinystories-recurrence",
    tags=("tinystories", "pretraining", "gpt-neo", "recurrence", "colab"),
    description="How much does validation perplexity improve in the third epoch?",
    method=(
        "Train on 1.9 million TinyStories examples for three epochs on a Colab "
        "T4 with FP16 and 32 blocks per update. Compare epoch boundaries and "
        "use the five-epoch Mist run as context."
    ),
    manifests=("pre_tinystories_middle_loop_3ep_mist",),
    references=("20261229-tinystories-middle-loop",),
    architecture="ABCBCBCD",
)
