#!/usr/bin/env -S uv run --no-sync python
from moe_experiment import main

if __name__ == "__main__":
    main(routing=True)
