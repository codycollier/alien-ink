from alien_ink.research import Case

CASES = tuple(
    Case(
        name=f"batch-{batch}",
        family="looped-gpt-neo",
        n_layer=4,
        n_loops=3,
        loop_edge_layers=1,
        epochs=3,
        gradient_accumulation_steps=batch // 4,
        run_prefix=f"tinystories-middle-loop-b{batch}-mist",
    )
    for batch in (16, 32)
)
