#!/usr/bin/env -S uv run --no-sync python
"""Train GPT-Neo A(BC)x3D on TinyStories for five epochs on Mist."""

from tinystories_extended import launch


def manifest(stamp, samples=1_900_000, wandb=True):
    from alien_ink.zdeck.pre_tinystories_looped_731k_1ep_mist import MANIFEST

    name = f"pre-tinystories-middle-loop-mist-{stamp}"
    run = (
        MANIFEST.variant(run_name=name, title="TinyStories GPT-Neo A(BC)x3D (5 epochs)")
        .with_model(n_loops=3, loop_edge_layers=1)
        .with_data(mode="subset", max_train_samples=samples)
        .with_schedule(num_train_epochs=5.0)
        .with_trainer_knobs(eval_perplexity=True)
        .with_wandb(name=name, enabled=wandb)
    )
    run.validate()
    return run


if __name__ == "__main__":
    launch(manifest, "tinystories-middle-loop-mist", __doc__)
