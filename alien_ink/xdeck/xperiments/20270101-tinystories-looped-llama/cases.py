from alien_ink.research import Case

CASES = tuple(
    Case(
        name=f"passes-{passes}",
        family="looped-llama",
        n_layer=4,
        n_loops=passes,
        epochs=3,
        verify_checkpoints=True,
        default=passes == 8,
    )
    for passes in (8, 1, 4)
)
