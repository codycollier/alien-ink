from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="20261227-tinystories-standard-baseline",
    title="Eight independent blocks",
    date="2026-12-27",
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
    description="What is the cost of tying layers at effective depth eight?",
    hypothesis="Retrospective reconstruction. Independent layers could use additional capacity to reduce loss.",
    method="Train on 1.9 million TinyStories examples for five epochs with the indicated block sequence. Each letter denotes one set of weights.",
    success_criteria="Retrospective. Beat the shared four-block stack at the same token budget.",
    executor="tinystories",
    manifests=("pre_tinystories_1m_1ep_mist",),
    references=("20261226-tinystories-looped-extended",),
    architecture="ABCDEFGH",
    run_refs=(),
)
