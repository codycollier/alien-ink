from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="20261229-tinystories-middle-loop",
    title="Specializing the outer layers of a looped transformer",
    date="2026-12-29",
    series="tinystories-recurrence",
    tags=(
        "tinystories",
        "pretraining",
        "gpt-neo",
        "recurrence",
        "parameter-sharing",
        "architecture",
        "mist",
    ),
    description="Can independent outer layers improve a shared stack?",
    hypothesis="Retrospective reconstruction. Repeating only the middle blocks could let the outer blocks specialize.",
    method="Train on 1.9 million TinyStories examples for five epochs with the indicated block sequence. Each letter denotes one set of weights.",
    success_criteria="Retrospective. Beat 8.857 and test whether perplexity comes within 1% of 7.685.",
    executor="tinystories",
    manifests=("pre_tinystories_looped_731k_1ep_mist",),
    references=(
        "20261226-tinystories-looped-extended",
        "20261227-tinystories-standard-baseline",
        "20261228-tinystories-recurrence",
    ),
    architecture="ABCBCBCD",
    run_refs=(),
)
