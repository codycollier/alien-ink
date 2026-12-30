#!/usr/bin/env -S uv run --no-sync python
"""Train standard GPT-Neo 8x1 on TinyStories for five epochs on Mist."""

from tinystories_extended import execute, recipe

experiment, manifest = recipe("20261227-tinystories-standard-baseline")


if __name__ == "__main__":
    execute(experiment)
