from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="20261226-tinystories-looped-extended",
    title="Extended whole-stack looping",
    date="2026-12-26",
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
    description="How well does a shared four-block stack perform over five epochs?",
    hypothesis="Retrospective reconstruction. Longer training could make a small recurrent model competitive.",
    method="Train on 1.9 million TinyStories examples for five epochs with the indicated block sequence. Each letter denotes one set of weights.",
    success_criteria="Retrospective. Establish a five-epoch reference for matched comparisons.",
    executor="tinystories",
    manifests=("pre_tinystories_looped_731k_1ep_mist",),
    references=(),
    architecture="ABCDABCD",
    run_refs=(),
)
