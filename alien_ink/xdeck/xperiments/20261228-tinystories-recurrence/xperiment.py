from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="20261228-tinystories-recurrence",
    title="Recurrence at fixed parameter counts",
    date="2026-12-28",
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
    description="Does extra depth help when the number of distinct blocks stays fixed?",
    hypothesis="Retrospective reconstruction. Repeated passes could improve both two- and four-block models.",
    method="Train on 1.9 million TinyStories examples for five epochs with the indicated block sequence. Each letter denotes one set of weights. Run the 2×1 control separately with `--case 2x1`.",
    success_criteria="Retrospective. Reduce perplexity against each corresponding single-pass control.",
    executor="tinystories",
    manifests=("pre_tinystories_1m_1ep_mist",),
    references=("20261226-tinystories-looped-extended", "20261227-tinystories-standard-baseline"),
    architecture="ABCD · ABABABAB · AB",
    run_refs=(),
)
