#!/usr/bin/env -S uv run --no-sync python
"""Train standard GPT-Neo 8x1 on TinyStories for five epochs on Mist."""

from tinystories_extended import launch


def manifest(stamp, samples=1_900_000, wandb=True):
    from alien_ink.zdeck.pre_tinystories_1m_1ep_mist import MANIFEST

    name = f"pre-tinystories-gpt-neo-8x1-extended-mist-{stamp}"
    run = (
        MANIFEST.variant(run_name=name, title="TinyStories standard GPT-Neo 8x1 (5 epochs)")
        .with_data(mode="subset", max_train_samples=samples)
        .with_schedule(num_train_epochs=5.0)
        .with_trainer_knobs(eval_perplexity=True)
        .with_wandb(name=name, enabled=wandb)
    )
    run.validate()
    return run


if __name__ == "__main__":
    launch(manifest, "tinystories-gpt-neo-extended-mist", __doc__)
