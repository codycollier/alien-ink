#!/usr/bin/env -S uv run --no-sync python
"""Train TinyStories 4x1 then 2x4 on Mist, with an optional 2x1 control."""

import subprocess

from tinystories_extended import ROOT, execute, recipe

experiment, manifest = recipe("20261228-tinystories-recurrence")


def main():
    execute(experiment, root=ROOT, run_worker=subprocess.run)


if __name__ == "__main__":
    main()
