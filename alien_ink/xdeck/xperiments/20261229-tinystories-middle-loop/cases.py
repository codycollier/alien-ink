from alien_ink.research import Case

CASES = (
    Case(
        name="middle-loop",
        family="looped-gpt-neo",
        n_layer=4,
        n_loops=3,
        loop_edge_layers=1,
        title="GPT-Neo A(BC)x3D",
        run_prefix="tinystories-middle-loop-mist",
    ),
)
