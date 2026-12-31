#!/usr/bin/env python
"""Pretrain middle-loop GPT-Neo 731K (ABCBCBCD) on TinyStories for 3 epochs."""

from __future__ import annotations

from alien_ink.zdeck.pre_tinystories_looped_731k_1ep_mist import MANIFEST as BASE

MANIFEST = (
    BASE.variant(
        run_name="pre-tinystories-middle-loop-3ep-mist",
        title="TinyStories GPT-Neo A(BC)x3D (3 epochs)",
    )
    .with_model(
        family="looped-gpt-neo",
        n_layer=4,
        n_loops=3,
        loop_edge_layers=1,
    )
    .with_data(mode="subset", max_train_samples=1_900_000)
    .with_schedule(num_train_epochs=3.0)
    .with_trainer_knobs(eval_perplexity=True)
    .with_wandb(name="pre-tinystories-middle-loop-3ep-mist", enabled=True)
)


def main() -> None:
    MANIFEST.train()


if __name__ == "__main__":
    main()
