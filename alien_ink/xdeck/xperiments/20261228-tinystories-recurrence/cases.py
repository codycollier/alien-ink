from alien_ink.research import Case

CASES = (
    Case(name="4x1", family="gpt-neo", n_layer=4, n_loops=1),
    Case(name="2x4", family="looped-gpt-neo", n_layer=2, n_loops=4),
    Case(name="2x1", family="gpt-neo", n_layer=2, n_loops=1, default=False),
)
