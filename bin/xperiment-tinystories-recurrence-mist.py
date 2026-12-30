#!/usr/bin/env -S uv run --no-sync python
"""Train TinyStories 4x1 then 2x4 on Mist, with an optional 2x1 control."""

import argparse
from datetime import datetime
from functools import partial
from pathlib import Path
import subprocess
import sys

from tinystories_extended import ROOT, launch

DEFAULT_CASES = ("4x1", "2x4")
CASES = {
    "4x1": ("gpt-neo", 4, 1),
    "2x4": ("looped-gpt-neo", 2, 4),
    "2x1": ("gpt-neo", 2, 1),
}


def manifest(case, stamp, samples, wandb):
    from alien_ink.zdeck.pre_tinystories_1m_1ep_mist import MANIFEST

    family, layers, loops = CASES[case]
    name = f"pre-tinystories-{family}-{case}-extended-mist-{stamp}"
    run = (
        MANIFEST.variant(run_name=name, title=f"TinyStories {family} {case} (5 epochs)")
        .with_model(family=family, n_layer=layers, n_loops=loops)
        .with_data(mode="subset", max_train_samples=samples)
        .with_schedule(num_train_epochs=5.0)
        .with_trainer_knobs(eval_perplexity=True)
        .with_wandb(name=name, enabled=wandb)
    )
    run.validate()
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="Only run this architecture")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--train-samples", type=int, default=1_900_000)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_samples < 1:
        parser.error("--train-samples must be positive")
    stamp = args.worker or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for case in ([args.case] if args.case else DEFAULT_CASES):
        prefix = f"tinystories-{CASES[case][0]}-{case}-extended-mist"
        flags = ["--train-samples", str(args.train_samples)]
        if args.no_wandb:
            flags.append("--no-wandb")
        if args.dry_run or args.worker:
            mode = "--dry-run" if args.dry_run else "--foreground"
            launch(partial(manifest, case), prefix, __doc__, [mode, "--stamp", stamp, *flags])
            continue
        log = ROOT / "output/logs" / f"{prefix}-{stamp}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(datetime.now(), case, log, flush=True)
        with log.open("x") as stream:
            subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", stamp,
                 "--case", case, *flags],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
            )
        print(datetime.now(), "Completed", log.with_suffix(".csv"), flush=True)


if __name__ == "__main__":
    main()
