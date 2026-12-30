#!/usr/bin/env -S uv run --no-sync python
"""Train GPT-Neo A(BC)x3D on TinyStories for five epochs on Mist."""

from tinystories_extended import execute, recipe

experiment, manifest = recipe("20261229-tinystories-middle-loop")


if __name__ == "__main__":
    execute(experiment)
