#!/usr/bin/env -S uv run --no-sync python
"""Train looped GPT-Neo 4x2 on TinyStories for five epochs on Mist."""

from tinystories_extended import execute, recipe

experiment, manifest = recipe("20261226-tinystories-looped-extended")


if __name__ == "__main__":
    execute(experiment)
